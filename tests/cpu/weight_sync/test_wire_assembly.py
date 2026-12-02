#!/usr/bin/env python
"""A push assembles an expert layer once, into the bytes its broadcast reads: the interleave is the destination, the pack
sends that buffer where it lies instead of concatenating it again, and the gather zeroes only the span another rank
owns."""

from __future__ import annotations

import pytest
import torch

import halo.models.moe.expert_layout as expert_layout_module
import halo.runtime.collectives as collectives_module
from halo.models.moe.expert_layout import (
    ExpertLayout,
    ExpertLayoutKind,
    interleave_gate_up,
    interleave_into,
    to_hub_expert_tensors,
)
from halo.weight_sync.pack_plan import wire_window
from halo.weight_sync.staging import ArenaChunkStager, PackedChunkStager
from halo.weight_sync.transport.packed_broadcast import pack_tensors_into_arena

E, H, M = 3, 4, 5
_GPT_OSS = ExpertLayout(ExpertLayoutKind.INTERLEAVED_GLU)
# Every member of one layer's wire buffer fits in one buffer, as the 1536 MiB geometry does for gpt-oss's 1519.3 MiB.
_ONE_BUFFER = 1 << 30


def _bank(*shape) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(11), dtype=torch.bfloat16)


def _experts() -> dict[str, torch.Tensor]:
    """One GPT-OSS expert bank as the gather holds it: the de-interleaved gate/up halves and the down projection."""
    return {
        "gate_proj_gmm": _bank(E, H, M),
        "up_proj_gmm": _bank(E, H, M),
        "down_proj": _bank(E, M, H),
        "gate_proj_gmm_bias": _bank(E, M),
        "up_proj_gmm_bias": _bank(E, M),
        "down_proj_bias": _bank(E, M),
    }


def _hub_reference(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The hub tensors the push used to hand over, interleaved one by one and concatenated per chunk."""
    return {
        "experts.gate_up_proj": interleave_gate_up(tensors["gate_proj_gmm"], tensors["up_proj_gmm"]),
        "experts.down_proj": tensors["down_proj"],
        "experts.gate_up_proj_bias": interleave_gate_up(tensors["gate_proj_gmm_bias"], tensors["up_proj_gmm_bias"]),
        "experts.down_proj_bias": tensors["down_proj_bias"],
    }


class _Arenas:
    """Hands out an arena per pack and records the size each pack asked for."""

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def __call__(self, needed: int) -> torch.Tensor:
        self.sizes.append(needed)
        return torch.empty(needed, dtype=torch.uint8)


def _wire_bytes(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([tensor.reshape(-1).view(torch.uint8) for tensor in tensors])


def test_the_assembled_layer_carries_the_hub_members_their_shapes_and_their_bytes():
    tensors = _experts()

    assembled = to_hub_expert_tensors(_GPT_OSS, tensors, device="cpu", assemble=True)

    assert list(assembled) == list(_hub_reference(tensors)), "the wire order of the layer moved"
    for name, tensor in _hub_reference(tensors).items():
        assert assembled[name].dtype is tensor.dtype and assembled[name].shape == tensor.shape, name
        assert torch.equal(assembled[name], tensor), f"{name} is not the bytes the engine was told"


def test_the_assembled_layer_is_one_buffer_holding_its_members_back_to_back():
    members = to_hub_expert_tensors(_GPT_OSS, _experts(), device="cpu", assemble=True)

    storage = next(iter(members.values())).untyped_storage().data_ptr()
    assert all(tensor.untyped_storage().data_ptr() == storage for tensor in members.values()), (
        "the assembly allocated beside the one buffer"
    )
    starts = [tensor.data_ptr() for tensor in members.values()]
    assert starts == sorted(starts), "the members do not lie in wire order"
    window = wire_window(list(members.values()))
    assert window is not None and window.numel() == sum(tensor.nbytes for tensor in members.values())
    assert torch.equal(window, _wire_bytes(list(members.values())))


def test_the_pack_sends_the_assembled_layer_where_it_lies_and_asks_for_no_arena():
    members = to_hub_expert_tensors(_GPT_OSS, _experts(), device="cpu", assemble=True)
    arenas = _Arenas()

    wire = pack_tensors_into_arena(list(members.values()), arenas, buffer_size_bytes=_ONE_BUFFER)

    assert arenas.sizes == [], "the pack allocated an arena for a buffer its producer had already written"
    assert len(wire) == 1, "one layer is one wire buffer"
    assert wire[0].data_ptr() == next(iter(members.values())).data_ptr()
    assert torch.equal(wire[0], _wire_bytes(list(members.values())))


def test_a_chunk_whose_members_do_not_lie_back_to_back_is_still_concatenated():
    """The fast path changes where the bytes come from, never which bytes: a gap in the chunk packs as before."""
    members = list(to_hub_expert_tensors(_GPT_OSS, _experts(), device="cpu", assemble=True).values())
    detached = torch.full((M,), 0.5, dtype=torch.bfloat16)
    arenas = _Arenas()

    wire = pack_tensors_into_arena([*members, detached], arenas, buffer_size_bytes=_ONE_BUFFER)

    assert arenas.sizes == [sum(tensor.nbytes for tensor in [*members, detached])]
    assert wire[0].untyped_storage().data_ptr() != detached.untyped_storage().data_ptr()
    assert torch.equal(wire[0], _wire_bytes([*members, detached]))


def test_the_redundant_interleave_and_concatenation_are_gone_from_the_path(monkeypatch):
    """The push fails if either the interleave allocation or the chunk concatenation comes back."""

    def refuse(*args, **kwargs):
        raise AssertionError("the push interleaved or concatenated the experts a second time")

    members = to_hub_expert_tensors(_GPT_OSS, _experts(), device="cpu", assemble=True)
    expected = _wire_bytes(list(members.values()))
    monkeypatch.setattr(expert_layout_module, "interleave_gate_up", refuse)
    monkeypatch.setattr(torch, "cat", refuse)
    stager = PackedChunkStager()

    staged = stager.stage(list(members.items()))

    assert len(staged.wire) == 1
    assert torch.equal(staged.wire[0], expected)
    assert stager._arenas == [None, None], "the stager allocated a pack arena for a pre-assembled layer"
    stager.release()


def test_a_stager_sends_the_assembled_layer_from_the_buffer_the_gather_wrote():
    members = to_hub_expert_tensors(_GPT_OSS, _experts(), device="cpu", assemble=True)
    stager = PackedChunkStager()

    staged = stager.stage(list(members.items()))

    assert staged.wire[0].untyped_storage().data_ptr() == next(iter(members.values())).untyped_storage().data_ptr()
    assert stager.staged_bytes == sum(tensor.nbytes for tensor in members.values())
    stager.release()


def test_the_other_engine_stages_the_assembled_layer_to_the_same_bytes():
    """SGLang stages typed members into one arena of its own; the bytes it sends are the ones the engine was told."""
    members = to_hub_expert_tensors(_GPT_OSS, _experts(), device="cpu", assemble=True)
    stager = ArenaChunkStager()

    staged = stager.stage(list(members.items()))

    assert torch.equal(_wire_bytes(staged.wire), _wire_bytes(list(members.values())))
    stager.release()


def test_a_layout_that_transforms_its_members_one_by_one_refuses_to_be_assembled():
    """No silent fallback: the layouts that cannot write into a destination say so instead of packing twice."""
    fused = ExpertLayout(ExpertLayoutKind.FUSED)
    assert not fused.assembles_in_wire_order

    with pytest.raises(ValueError, match="cannot be assembled into one wire buffer"):
        to_hub_expert_tensors(
            fused, {"gate_proj": _bank(E, M, H), "down_proj": _bank(E, H, M)}, device="cpu", assemble=True
        )


def test_writing_a_pair_into_a_destination_is_one_pass_over_the_bytes_it_is_given():
    gate, up = _bank(E, H, M), _bank(E, H, M)
    dest = torch.empty(E, H, 2 * M, dtype=torch.bfloat16)
    storage = dest.untyped_storage().data_ptr()

    written = interleave_into(dest, gate, up)

    assert written is dest, "the assembly allocated a second buffer"
    assert dest.untyped_storage().data_ptr() == storage
    assert torch.equal(dest, interleave_gate_up(gate, up))


# --- the gather's windows -----------------------------------------------------------------------------------------


def _gather_contributions(monkeypatch, source: torch.Tensor, *, begin: int, total: int, window_bytes: int):
    """The window buffers one rank's gather reduces, in the order it reduces them."""
    monkeypatch.setattr(collectives_module, "_GATHER_WINDOW_BYTES", window_bytes)
    reduced: list[torch.Tensor] = []
    scratch = torch.empty(min(total, window_bytes), dtype=torch.uint8)
    monkeypatch.setattr(collectives_module.dist, "reduce", lambda tensor, **kwargs: reduced.append(tensor.clone()))

    steps = list(
        collectives_module._gather_windows(
            source,
            begin,
            begin + source.numel(),
            total,
            dst=0,
            group=None,
            window_of=lambda start, stop: scratch[: stop - start],
        )
    )

    assert [start for start, _ in steps] == list(range(0, total, window_bytes))
    return reduced


@pytest.mark.parametrize("window_bytes", [8, 16, 64])
def test_the_gather_zeroes_only_the_span_another_rank_owns_and_still_sums_to_the_whole(monkeypatch, window_bytes):
    """Two ranks' windows, summed as the reduce sums them, are the two sources end to end, bit for bit."""
    left = torch.arange(24, dtype=torch.uint8)
    right = 100 + torch.arange(24, dtype=torch.uint8)
    total = left.numel() + right.numel()
    half = left.numel()

    windows = [
        _gather_contributions(monkeypatch, left, begin=0, total=total, window_bytes=window_bytes),
        _gather_contributions(monkeypatch, right, begin=half, total=total, window_bytes=window_bytes),
    ]

    summed = [torch.stack(pair).sum(dim=0, dtype=torch.uint8) for pair in zip(*windows, strict=True)]
    assert torch.equal(torch.cat(summed), torch.cat([left, right]))


def test_a_rank_whose_span_misses_a_window_sends_only_zeros(monkeypatch):
    source = torch.arange(16, dtype=torch.uint8)

    [early, late] = _gather_contributions(monkeypatch, source, begin=0, total=32, window_bytes=16)
    [other_early, other_late] = _gather_contributions(monkeypatch, source, begin=16, total=32, window_bytes=16)

    assert torch.equal(early, source) and torch.equal(late, torch.zeros(16, dtype=torch.uint8))
    assert torch.equal(other_early, torch.zeros(16, dtype=torch.uint8)) and torch.equal(other_late, source)


def test_a_window_this_rank_straddles_keeps_its_zeros_beside_its_span(monkeypatch):
    source = torch.arange(12, dtype=torch.uint8)

    [window] = _gather_contributions(monkeypatch, source, begin=4, total=16, window_bytes=16)

    assert torch.equal(window[:4], torch.zeros(4, dtype=torch.uint8))
    assert torch.equal(window[4:16], source)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
