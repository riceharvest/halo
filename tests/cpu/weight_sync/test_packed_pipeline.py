#!/usr/bin/env python
"""Double-buffered packed staging, zero-copy single-tensor packing, cross-chunk stream alternation,
deferred per-stream event sync, and skip of redundant per-chunk snapshot syncs."""

from __future__ import annotations

import contextlib
import time

import pytest
import torch

import halo.weight_sync.clients.vllm as vllm_module
import halo.weight_sync.transport.packed_broadcast as packed_module
from halo.weight_sync.clients.server_calls import AsyncCall, wait_for_calls
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.staging import PackedChunkStager
from halo.weight_sync.transport.packed_broadcast import (
    PACKED_NUM_BUFFERS,
    broadcast_packed,
    pack_tensors,
    pack_tensors_into_arena,
)
from tests.common.weight_sync import Wire, offline_client, push


class _FakeStream:
    def __init__(self, name: str):
        self.name = name
        self.waited_streams: list = []
        self.waited_events: list = []

    def wait_stream(self, other) -> None:
        self.waited_streams.append(other)

    def wait_event(self, event) -> None:
        self.waited_events.append(event)


class _FakeEvent:
    def __init__(self):
        self.recorded_on = None

    def record(self, stream) -> None:
        self.recorded_on = stream

    def query(self) -> bool:
        return True


class _FakeCommunicator:
    def __init__(self, device: torch.device | None = None):
        self.device = torch.device("cpu") if device is None else device
        self.aborted = False
        self.broadcasts: list[tuple[str, torch.Tensor]] = []

    def broadcast(self, tensor: torch.Tensor) -> None:
        self.broadcasts.append((torch.cuda.current_stream().name, tensor.clone()))

    def abort(self) -> None:
        self.aborted = True


class _StreamStack:
    def __init__(self):
        self.active = [_FakeStream("caller")]

    def current(self, device=None):
        return self.active[-1]

    @contextlib.contextmanager
    def enter(self, stream):
        self.active.append(stream)
        try:
            yield
        finally:
            self.active.pop()


def test_pack_tensors_and_arena_pack_have_exact_byte_parity_across_dtypes_and_splits():
    tensors = [
        torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        torch.linspace(-3.5, 3.5, 9, dtype=torch.float32).reshape(3, 3).t(),  # non-contiguous
        torch.arange(16, dtype=torch.uint8),
        torch.arange(8, dtype=torch.float16),
        torch.tensor([10, -20, 30, 40], dtype=torch.int32),
    ]
    # Small budget forces multiple wire buffers, including single-tensor and multi-tensor groups.
    budget = 48
    reference = pack_tensors(tensors, buffer_size_bytes=budget)
    arena_holder: list[torch.Tensor] = []

    def alloc(needed: int) -> torch.Tensor:
        buf = torch.empty(needed, dtype=torch.uint8)
        arena_holder.append(buf)
        return buf

    packed = pack_tensors_into_arena(tensors, alloc, buffer_size_bytes=budget)

    assert len(packed) == len(reference) > 1
    for got, want in zip(packed, reference, strict=True):
        assert got.dtype == torch.uint8 and got.is_contiguous()
        assert torch.equal(got, want)
    flat_expected = torch.cat([t.contiguous().view(torch.uint8).view(-1) for t in tensors])
    assert torch.equal(torch.cat(packed), flat_expected)


def test_single_tensor_pack_is_zero_copy():
    tensor = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    [buf] = pack_tensors([tensor])
    assert buf.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()

    allocated = []
    [arena_buf] = pack_tensors_into_arena([tensor], lambda n: allocated.append(n) or torch.empty(n, dtype=torch.uint8))
    assert allocated == [], "single-tensor group must not allocate from the pack arena"
    assert arena_buf.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()


def test_packed_chunk_stager_double_buffers_arenas_and_waits_only_for_reused_slot():
    stager = PackedChunkStager()
    chunks = [
        [
            (f"a{i}", torch.full((32,), float(i + 1), dtype=torch.bfloat16)),
            (f"b{i}", torch.full((32,), float(i + 10), dtype=torch.bfloat16)),
        ]
        for i in range(4)
    ]

    staged = [stager.stage(chunk) for chunk in chunks]
    ptrs = [s.wire[0].untyped_storage().data_ptr() for s in staged]

    assert ptrs[0] != ptrs[1], "consecutive chunks must alternate between the two pack arenas"
    assert ptrs[2] == ptrs[0], "chunk 2 must reuse arena slot 0 without reallocating"
    assert ptrs[3] == ptrs[1], "chunk 3 must reuse arena slot 1 without reallocating"
    assert stager.staged_bytes == 2 * 128

    # Exact byte content of the last staged chunk (slot 1) is preserved.
    expected_last = torch.cat([t.contiguous().view(torch.uint8).view(-1) for _, t in chunks[-1]])
    assert torch.equal(staged[-1].wire[0], expected_last)

    stager.release()
    assert stager.staged_bytes == 0


def test_packed_chunk_stager_slot_reader_ordering_enables_pack_broadcast_overlap(monkeypatch):
    """Chunk 1 (slot 1) must NOT wait on chunk 0's reader event; chunk 2 (reusing slot 0) MUST wait on it."""
    stager = PackedChunkStager()
    pack_stream = _FakeStream("pack")
    caller_stream = _FakeStream("caller")
    stager._stream = pack_stream
    stack = _StreamStack()
    stack.active = [caller_stream]

    # Simulate CUDA device check for stream wait verification on CPU tensors.
    monkeypatch.setattr(torch.cuda, "current_stream", stack.current)
    monkeypatch.setattr(torch.cuda, "stream", stack.enter)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    # Track slot_readers transitions directly through PackedChunkStager's double-buffer state.
    c0 = [("a0", torch.ones(8)), ("b0", torch.ones(8))]
    c1 = [("a1", torch.full((8,), 2.0)), ("b1", torch.full((8,), 2.0))]
    c2 = [("a2", torch.full((8,), 3.0)), ("b2", torch.full((8,), 3.0))]

    s0 = stager.stage(c0)
    e0 = _FakeEvent()
    s0.add_reader(e0)

    s1 = stager.stage(c1)
    assert stager._slot_readers[0] == [e0], "slot 0 must retain chunk 0's reader event while chunk 1 packs into slot 1"
    assert stager._slot_readers[1] == []
    e1 = _FakeEvent()
    s1.add_reader(e1)

    _s2 = stager.stage(c2)
    assert stager._slot_readers[0] == [], "reusing slot 0 must consume chunk 0's reader events"
    assert stager._slot_readers[1] == [e1], "slot 1 must retain chunk 1's reader event for chunk 3"


def test_broadcast_packed_alternates_streams_across_chunks_and_syncs_lazily(monkeypatch):
    stack = _StreamStack()
    streams = [_FakeStream(f"s{i}") for i in range(PACKED_NUM_BUFFERS)]
    comm = _FakeCommunicator()
    synced_events: list[_FakeEvent] = []
    reader_events: list[_FakeEvent] = []

    monkeypatch.setattr(torch.cuda, "stream", stack.enter)
    monkeypatch.setattr(torch.cuda, "current_stream", stack.current)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(
        packed_module,
        "bounded_event_sync",
        lambda event, timeout_s, what, abort: synced_events.append(event),
    )

    stream_events: list[_FakeEvent | None] = [None] * PACKED_NUM_BUFFERS
    cursor = 0
    for idx in range(4):
        buf = torch.full((8,), idx, dtype=torch.uint8)
        cursor = broadcast_packed(
            [buf],
            comm,
            streams,
            ready=None,
            stream_offset=cursor,
            stream_events=stream_events,
            on_reader=reader_events.append,
        )

    assert [name for name, _ in comm.broadcasts] == ["s0", "s1", "s0", "s1"], (
        "1-buffer chunks must alternate across PACKED_NUM_BUFFERS streams instead of always using stream 0"
    )
    assert len(reader_events) == 4
    # Chunks 0 and 1 hit idle streams (0 syncs); chunk 2 syncs chunk 0's event; chunk 3 syncs chunk 1's event.
    assert synced_events == [reader_events[0], reader_events[1]]
    assert stream_events == [reader_events[2], reader_events[3]]


def test_vllm_client_release_send_buffers_settles_pending_packed_events(monkeypatch):
    client = offline_client(VLLMWeightSyncClient)
    comm = _FakeCommunicator()
    client._transport = comm
    client._packed_streams = [_FakeStream(f"s{i}") for i in range(PACKED_NUM_BUFFERS)]
    e0, e1 = _FakeEvent(), _FakeEvent()
    client._packed_stream_events = [e0, e1]
    client._packed_stream_cursor = 1

    settled: list[_FakeEvent] = []
    monkeypatch.setattr(
        vllm_module,
        "bounded_event_sync",
        lambda event, timeout_s, what, abort: settled.append(event),
    )

    client.release_send_buffers()

    assert settled == [e0, e1], "end of sync must settle all pending packed broadcast events"
    assert client._packed_stream_events == [None, None]
    assert client._packed_stream_cursor == 0


def test_flush_chunk_skips_redundant_snapshot_sync_after_update_is_open(monkeypatch):
    monkeypatch.setattr("halo.weight_sync.clients.base.WEIGHT_SYNC_CHUNK_BYTES", 2048)
    wire = Wire()
    client = offline_client(VLLMWeightSyncClient)
    wire.attach(client)

    sync_calls = 0
    original = client.complete_snapshots

    def counting_sync():
        nonlocal sync_calls
        sync_calls += 1
        original()

    client.complete_snapshots = counting_sync

    # 6 tensors x 1024 B = 3 chunks (2 flushed during push + 1 tail on finish).
    push(client, [(f"w{i}", torch.zeros(256, dtype=torch.float32)) for i in range(6)])

    assert len(wire.chunks) == 3, f"expected 3 chunks, got {len(wire.chunks)}"
    # 1 sync before opening the update (chunk 0) + 1 sync in _close_update (tail) = 2, NOT 3.
    assert sync_calls == 2, f"expected 2 snapshot syncs (open + close), got {sync_calls}"


def test_wait_for_calls_wakes_immediately_on_completion():
    calls = [AsyncCall(lambda: "ok", name="fast-a"), AsyncCall(lambda: "ok", name="fast-b")]
    started = time.monotonic()
    wait_for_calls(calls, timeout=5.0)
    elapsed = time.monotonic() - started
    assert elapsed < 0.05, f"wait_for_calls took {elapsed:.3f}s for trivial calls"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
