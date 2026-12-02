"""The pinned host ring and the shard-ordered reader behind a streaming FP8 weight load, plus the dequant entry point
the device pipeline and the host fallback share. Verifies:

- ``shard_data_offsets`` returns the offset a tensor's bytes actually start at, and refuses a truncated or garbage
  header with the path.
- ``read_order`` walks each shard front to back by data offset, totally and deterministically, keeping every plan
  once, and puts a key its shard lacks last in that file.
- A ``PinnedSlot`` reuses one grow-only buffer and stages bytes identical to its source.
- A ``PinnedRing`` hands slots out in turn and never while a consumer's event is still pending.
- ``AsyncPinnedPrefetcher`` preserves the plan order at 1 and 4 threads and depths 1 and 4, and re-raises a reader's
  error as its own type.
- ``dequantize_fp8_weight`` is bit-identical to ``dequantize_fp8_tensor`` on CPU for every scale layout it serves.
"""

from __future__ import annotations

import hashlib
import json
import struct
import threading
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from halo.model_loading.lazy_safetensors.fp8_streaming import (
    READ_THREADS,
    STAGE_SLOTS,
    AsyncPinnedPrefetcher,
    PinnedRing,
    PinnedSlot,
    StagedRead,
    dequantize_fp8_tensor,
    dequantize_fp8_weight,
    read_order,
    shard_data_offsets,
    staging_slots,
    staging_threads,
)
from halo.model_loading.lazy_safetensors.materialization import WeightAction, WeightPlan

_SHARD_ONE = "model-00001-of-00002.safetensors"
_SHARD_TWO = "model-00002-of-00002.safetensors"
_SHARDS = (_SHARD_ONE, _SHARD_TWO)


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class _FakeEvent:
    """A consumer's CUDA event as the ring sees it: ``query()`` reports whether its stream has passed it."""

    def __init__(self, passed: bool = False) -> None:
        self.passed = passed
        self.waits = 0

    def query(self) -> bool:
        return self.passed

    def synchronize(self) -> None:
        self.waits += 1
        self.passed = True


# --------------------------------------------------------------------------------- shard_data_offsets and read_order


def _int_tensor(count: int, base: int) -> torch.Tensor:
    return torch.arange(base, base + count, dtype=torch.int32)


def _two_shard_checkpoint(model_path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """A two-shard checkpoint whose tensors hold disjoint integer ranges, so a tensor's own byte run locates it in the
    file and its position can be found without parsing the header under test. The second shard's keys sort before the
    first one's, so an order by key name alone is not an order by shard."""
    shard_of = {
        "model.t.weight": _SHARD_ONE,
        "model.z.weight": _SHARD_ONE,
        "model.a.weight": _SHARD_TWO,
        "model.b.weight": _SHARD_TWO,
    }
    tensors = {
        "model.t.weight": _int_tensor(64, 1000),
        "model.z.weight": _int_tensor(256, 2000),
        "model.a.weight": _int_tensor(128, 3000),
        "model.b.weight": _int_tensor(96, 4000),
    }
    for shard in _SHARDS:
        save_file({key: tensor for key, tensor in tensors.items() if shard_of[key] == shard}, str(model_path / shard))
    return tensors, shard_of


def _plans_of(tensors: dict[str, torch.Tensor], shard_of: dict[str, str]) -> list[WeightPlan]:
    return [WeightPlan(WeightAction.REPLICATE, shard_of[key], key, key) for key in tensors]


def _shard_positions(model_path: Path, tensors: dict[str, torch.Tensor], shard_of: dict[str, str]) -> dict[str, int]:
    """Where each tensor's bytes start, found by searching the shard's own bytes rather than by reading its header."""
    raw = {shard: (model_path / shard).read_bytes() for shard in _SHARDS}
    return {key: raw[shard_of[key]].find(tensor.numpy().tobytes()) for key, tensor in tensors.items()}


def test_shard_data_offsets_lands_on_the_bytes_of_every_tensor(tmp_path):
    tensors, shard_of = _two_shard_checkpoint(tmp_path)
    offsets = shard_data_offsets(str(tmp_path), _SHARDS)
    assert sorted(offsets) == sorted(tensors)
    raw = {shard: (tmp_path / shard).read_bytes() for shard in _SHARDS}
    for key, tensor in tensors.items():
        shard_bytes = raw[shard_of[key]]
        start = offsets[key]
        assert shard_bytes[start : start + tensor.nbytes] == tensor.numpy().tobytes(), f"{key} at {start}"
        assert start == shard_bytes.find(tensor.numpy().tobytes()), f"{key} offset {start}"


def test_shard_data_offsets_is_reread_so_a_rewritten_shard_cannot_go_stale(tmp_path):
    _two_shard_checkpoint(tmp_path)
    before = shard_data_offsets(str(tmp_path), [_SHARD_ONE])
    save_file({"model.z.weight": _int_tensor(512, 7000)}, str(tmp_path / _SHARD_ONE))
    after = shard_data_offsets(str(tmp_path), [_SHARD_ONE])
    assert set(after) == {"model.z.weight"}
    assert after["model.z.weight"] != before["model.z.weight"]


def _write_raw(path: Path, payload: bytes) -> None:
    path.write_bytes(payload)


_SHARD_DTYPES = {torch.int32: "I32", torch.uint8: "U8", torch.bfloat16: "BF16", torch.float8_e4m3fn: "F8_E4M3"}


def _write_shard(path: Path, entries: list[tuple[str, torch.Tensor]]) -> None:
    """Write a safetensors shard from ``(key, tensor)`` entries, holding the order given: the reference writer sorts
    its keys, so only a header built here can tell an offset order from an alphabetical one."""
    header: dict[str, object] = {}
    blob = b""
    for key, tensor in entries:
        raw = tensor.numpy().tobytes()
        header[key] = {
            "dtype": _SHARD_DTYPES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [len(blob), len(blob) + len(raw)],
        }
        blob += raw
    payload = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(payload)) + payload + blob)


def test_shard_data_offsets_refuses_a_header_it_cannot_read(tmp_path):
    too_short = tmp_path / "half-length.safetensors"
    _write_raw(too_short, b"\x01\x02\x03")
    truncated = tmp_path / "truncated.safetensors"
    _write_raw(truncated, struct.pack("<Q", 4096) + b'{"model.a":')
    unreadable = tmp_path / "garbage.safetensors"
    _write_raw(unreadable, struct.pack("<Q", 6) + b"{oops?")
    not_a_map = tmp_path / "list.safetensors"
    _write_raw(not_a_map, struct.pack("<Q", 5) + b"[1,2]")

    for name, reason in (
        (too_short, "3 bytes"),
        (truncated, "truncated or its header length is garbage"),
        (unreadable, "not JSON"),
        (not_a_map, "not a key map"),
    ):
        with pytest.raises(RuntimeError) as failure:
            shard_data_offsets(str(tmp_path), [name.name])
        assert str(name) in str(failure.value)
        assert reason in str(failure.value)


def test_shard_data_offsets_refuses_a_shard_it_cannot_open(tmp_path):
    with pytest.raises(RuntimeError) as failure:
        shard_data_offsets(str(tmp_path), ["absent.safetensors"])
    assert str(tmp_path / "absent.safetensors") in str(failure.value)


def test_read_order_walks_every_shard_front_to_back(tmp_path):
    tensors, shard_of = _two_shard_checkpoint(tmp_path)
    positions = _shard_positions(tmp_path, tensors, shard_of)
    plan_of = {plan.disk_key: plan for plan in _plans_of(tensors, shard_of)}
    given = [plan_of[key] for key in ("model.a.weight", "model.t.weight", "model.b.weight", "model.z.weight")]

    ordered = read_order(given, str(tmp_path))
    expected = sorted(given, key=lambda plan: (_SHARDS.index(plan.shard_file), positions[plan.disk_key]))
    assert [plan.disk_key for plan in ordered] == [plan.disk_key for plan in expected]
    assert [plan.disk_key for plan in ordered] != [plan.disk_key for plan in given]
    assert [plan.disk_key for plan in ordered] != sorted(plan.disk_key for plan in given)
    # Every plan exactly once, and the order is total: no two keys share a shard and an offset.
    assert sorted(plan.disk_key for plan in ordered) == sorted(plan.disk_key for plan in given)
    keys = [(_SHARDS.index(plan.shard_file), positions[plan.disk_key]) for plan in ordered]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)
    assert read_order(given, str(tmp_path)) == ordered


def test_read_order_sorts_by_data_offset_not_by_key_name(tmp_path):
    _write_shard(
        tmp_path / _SHARD_ONE,
        [("model.z.weight", _int_tensor(8, 10)), ("model.a.weight", _int_tensor(8, 20))],
    )
    plans = [WeightPlan(WeightAction.REPLICATE, _SHARD_ONE, key, key) for key in ("model.a.weight", "model.z.weight")]
    assert [plan.disk_key for plan in read_order(plans, str(tmp_path))] == ["model.z.weight", "model.a.weight"]


def test_read_order_puts_a_key_its_shard_lacks_last_in_that_file(tmp_path):
    tensors, shard_of = _two_shard_checkpoint(tmp_path)
    ghost = WeightPlan(WeightAction.REPLICATE, _SHARD_ONE, "model.ghost.weight", "model.ghost.weight")
    ordered = read_order([ghost, *_plans_of(tensors, shard_of)], str(tmp_path))
    ghost_at = [plan.disk_key for plan in ordered].index("model.ghost.weight")
    assert all(plan.shard_file == _SHARD_ONE for plan in ordered[:ghost_at])
    assert all(plan.shard_file == _SHARD_TWO for plan in ordered[ghost_at + 1 :])
    assert ghost_at > 0


# ---------------------------------------------------------------------------------------------------- PinnedSlot


def test_pinned_slot_reuses_its_buffer_and_grows_only_for_a_bigger_tensor():
    slot = PinnedSlot(0)
    first = slot.stage(torch.arange(64, dtype=torch.float32))
    assert slot.nbytes == 256
    second = slot.stage(torch.arange(32, dtype=torch.float32))
    assert second.data_ptr() == first.data_ptr(), "a stage that fits must reuse the buffer, not allocate"
    assert slot.nbytes == 256
    third = slot.stage(torch.arange(128, dtype=torch.float32))
    assert slot.nbytes == 512
    assert torch.equal(third, torch.arange(128, dtype=torch.float32))
    assert torch.equal(second, torch.arange(32, dtype=torch.float32))


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_pinned_slot_stages_bytes_identical_to_its_source(dtype):
    torch.manual_seed(0)
    source = (torch.randn(64, 32) * 4).to(dtype)
    staged = PinnedSlot(1).stage(source)
    assert staged.dtype == dtype
    assert tuple(staged.shape) == (64, 32)
    assert _digest(staged) == _digest(source)


def test_pinned_slot_stages_a_scale_at_the_next_aligned_offset():
    slot = PinnedSlot(2)
    weight = torch.full((64,), 0.5, dtype=torch.float8_e4m3fn)
    scale = torch.tensor([0.5, 0.25], dtype=torch.float32)
    staged_weight = slot.stage(weight)
    staged_scale = slot.stage(scale, offset=256)
    assert _digest(staged_weight) == _digest(weight)
    assert _digest(staged_scale) == _digest(scale)
    assert slot.nbytes == 256 + scale.nbytes
    with pytest.raises(ValueError, match="not a multiple of 256 bytes"):
        slot.stage(scale, offset=64)


# ---------------------------------------------------------------------------------------------------- PinnedRing


def test_pinned_ring_hands_its_slots_out_in_turn():
    ring = PinnedRing(slots=3)
    order = []
    for _ in range(3):
        slot = ring.acquire(32)
        order.append(slot.index)
        slot.release()
    assert order == [0, 1, 2]


def test_pinned_ring_never_hands_out_a_slot_whose_event_is_pending():
    ring = PinnedRing(slots=2)
    first, second = ring.acquire(64), ring.acquire(64)
    assert (first.index, second.index) == (0, 1)
    pending = _FakeEvent()
    first.release(pending)
    second.release(_FakeEvent(passed=True))

    # Slot 1's event has passed, so it comes back round without a wait.
    assert ring.acquire(64) is second
    assert pending.waits == 0
    # Only slot 0 is left and its buffer is still being read: the ring waits on the event rather than rewriting it.
    assert ring.acquire(64) is first
    assert pending.waits == 1


def test_pinned_ring_blocks_until_the_consumer_hands_every_slot_back():
    ring = PinnedRing(slots=1)
    held = ring.acquire(64)
    taken: list[PinnedSlot] = []
    handed_back = threading.Event()

    def consumer() -> None:
        taken.append(ring.acquire(64))
        handed_back.set()

    worker = threading.Thread(target=consumer)
    worker.start()
    assert not handed_back.wait(0.2), "a one-slot ring handed its buffer out while the reader still held it"
    held.release()
    worker.join(timeout=10)
    assert handed_back.is_set()
    assert taken == [held]


def test_pinned_ring_capacity_bytes_follows_the_slots_that_grow():
    ring = PinnedRing(slots=2)
    assert ring.capacity_bytes() == 0
    first = ring.acquire(256)
    first.stage(torch.zeros(64, dtype=torch.float32))
    assert ring.capacity_bytes() == 256
    second = ring.acquire(32)
    second.stage(torch.zeros(8, dtype=torch.float32))
    assert ring.capacity_bytes() == 256 + 32
    second.stage(torch.zeros(128, dtype=torch.float32))
    assert ring.capacity_bytes() == 256 + 512
    ring.close()
    assert ring.capacity_bytes() == 0


# ----------------------------------------------------------------------------------------------- staging knobs


def test_staging_knobs_read_their_environment_and_never_go_below_one(monkeypatch):
    for name in ("HALO_STREAMING_FP8_STAGE_SLOTS", "HALO_STREAMING_FP8_READ_THREADS"):
        monkeypatch.delenv(name, raising=False)
    assert (staging_slots(), staging_threads()) == (STAGE_SLOTS, READ_THREADS)
    monkeypatch.setenv("HALO_STREAMING_FP8_STAGE_SLOTS", "7")
    monkeypatch.setenv("HALO_STREAMING_FP8_READ_THREADS", "2")
    assert (staging_slots(), staging_threads()) == (7, 2)
    monkeypatch.setenv("HALO_STREAMING_FP8_STAGE_SLOTS", "0")
    monkeypatch.setenv("HALO_STREAMING_FP8_READ_THREADS", "-3")
    assert (staging_slots(), staging_threads()) == (1, 1)


# ------------------------------------------------------------------------------------------ AsyncPinnedPrefetcher


def _plan(index: int) -> WeightPlan:
    key = f"model.layers.{index}.weight"
    return WeightPlan(WeightAction.REPLICATE, _SHARD_ONE, key, key)


def _plan_bytes(plan: WeightPlan) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic per-plan bytes, so a staged copy compares against a fresh read of the same plan."""
    generator = torch.Generator().manual_seed(int(plan.model_key.split(".")[2]))
    weight = (torch.randn(64, 32, generator=generator) * 4).to(torch.float8_e4m3fn)
    return weight, torch.rand(2, generator=generator)


def _fetch_pair(plan: WeightPlan) -> StagedRead:
    """The plan's bytes handed to the prefetcher, which copies them into the slot it acquires."""
    return StagedRead.copied(*_plan_bytes(plan))


@pytest.mark.parametrize(("threads", "depth"), [(1, 1), (1, 4), (4, 1), (4, 4)])
def test_async_prefetcher_hands_the_plans_over_in_the_order_given(threads, depth):
    plans = [_plan(index) for index in (5, 0, 3, 1, 4, 2)]
    digests = set()
    with AsyncPinnedPrefetcher(_fetch_pair, threads=threads, depth=depth) as prefetcher:
        prefetcher.start(plans)
        for plan in plans:
            staged = prefetcher.next()
            assert staged.plan is plan
            weight, scale = _plan_bytes(plan)
            assert staged.weight.dtype == weight.dtype
            assert tuple(staged.weight.shape) == tuple(weight.shape)
            assert _digest(staged.weight) == _digest(weight)
            assert staged.scale is not None
            assert _digest(staged.scale) == _digest(scale)
            assert staged.slot is not None
            digests.add(_digest(staged.weight))
            staged.release()
            staged.release()
    assert len(digests) == len(plans), "every plan must stage distinct bytes, or a reordering would go unseen"


def test_async_prefetcher_reraises_a_reader_error_as_its_own_type():
    def refusing(plan: WeightPlan) -> StagedRead:
        raise ValueError(f"reader refused {plan.model_key}")

    with AsyncPinnedPrefetcher(refusing) as prefetcher:
        prefetcher.start([_plan(0)])
        with pytest.raises(ValueError, match="reader refused model.layers.0.weight"):
            prefetcher.next()


# ----------------------------------------------------------------------------------------------- dequant entry


@pytest.mark.parametrize("layout", ["per_tensor", "per_expert", "block_2d"])
def test_dequantize_fp8_weight_matches_dequantize_fp8_tensor_on_cpu_bit_for_bit(layout):
    generator = torch.Generator().manual_seed(3)
    block_size = None
    if layout == "per_tensor":
        weight = (torch.randn(64, 128, generator=generator) * 4).to(torch.float8_e4m3fn)
        scale = torch.tensor([0.017], dtype=torch.float32)
    elif layout == "per_expert":
        weight = (torch.randn(8, 32, 16, generator=generator) * 4).to(torch.float8_e4m3fn)
        scale = torch.rand(8, generator=generator) / 100
    else:
        weight = (torch.randn(256, 128, generator=generator) * 4).to(torch.float8_e4m3fn)
        scale = torch.rand(2, 1, generator=generator) / 100
        block_size = (128, 128)

    got = dequantize_fp8_weight(weight, scale, block_size=block_size, name="proj.weight")
    reference = dequantize_fp8_tensor(weight, scale, block_size=block_size, name="proj.weight")
    assert got.dtype == torch.bfloat16
    assert got.shape == weight.shape
    assert torch.equal(got.view(torch.int16), reference.view(torch.int16))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
