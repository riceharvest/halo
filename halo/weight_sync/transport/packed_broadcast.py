"""Pack weights into ~1.5 GiB buffers and broadcast each as one NCCL op, alternating CUDA streams (the wire format is
vendored from vLLM v0.18.0, Apache-2.0), and the send-buffer bookkeeping the staging shares: the caching allocator
reuses a block only for the stream that allocated it and knows another stream's reads only once recorded."""

from collections.abc import Callable, Sequence

import torch

from halo.env import env_positive_int
from halo.weight_sync.pack_plan import PackPlanBook, build_pack_plan, signature_of
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S, bounded_event_sync, bounded_stream_sync
from halo.weight_sync.transport.pynccl import PyNcclCommunicator

# One number for the packed wire and the chunk cut into it: a chunk is packed into buffers of this size, and the engine
# is told the same size once, at /init_weight_transfer_engine, so a chunk above it would carry a buffer it never
# declared. The two are also what cuts a fused-GLU expert layer in two: at a gigabyte, the 1012.5 MiB
# ``gate_up_proj`` of a 2880-wide expert stack closed a chunk on its own and its 505.8 MiB ``down_proj`` rode a chunk
# 51% empty, 48 chunks for one model's experts where 24 hold the same bytes. 1.5 GiB holds one such layer whole.
PACKED_BUFFER_BYTES = env_positive_int("HALO_WEIGHT_SYNC_CHUNK_MB", 1536) << 20
PACKED_NUM_BUFFERS = 2


def allocate_send_buffer(
    nbytes: int,
    device: torch.device | None,
    *,
    pool_stream: torch.cuda.Stream,
    send_stream: torch.cuda.Stream,
) -> torch.Tensor:
    """A ``uint8`` send buffer drawn from ``pool_stream``'s pool and held for ``send_stream``, which must already wait
    on ``pool_stream``. Drawn from the caller's stream, it returns to the pool the next client and the training step
    use instead of stranding one per reconnect."""
    with torch.cuda.stream(pool_stream):
        buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)
    buffer.record_stream(send_stream)
    return buffer


def hold_for_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    """Keep a CUDA ``tensor`` from reuse until ``stream``'s queued reads retire, as the caller drops a chunk's
    snapshots on the engine's reply, possibly before the send stream read them."""
    if tensor.is_cuda:
        tensor.record_stream(stream)


def pack_tensors(tensors: Sequence[torch.Tensor], buffer_size_bytes: int = PACKED_BUFFER_BYTES) -> list[torch.Tensor]:
    """``tensors`` concatenated as bytes on the current stream, into buffers that each close once past
    ``buffer_size_bytes``. ``buffer_size_bytes`` and :data:`PACKED_NUM_BUFFERS` are wire parameters the consumer
    unpacks with. A single-tensor group is already contiguous ``uint8`` and is returned zero-copy."""
    plan = build_pack_plan(signature_of(tensors), buffer_size_bytes)
    buffers: list[torch.Tensor] = []
    for group in plan.groups:
        flat = [member.contiguous().view(torch.uint8).view(-1) for member in tensors[group.first : group.end]]
        buffers.append(flat[0] if group.members == 1 else torch.cat(flat, dim=0))
    return buffers


def pack_tensors_into_arena(
    tensors: Sequence[torch.Tensor],
    arena_allocator: Callable[[int], torch.Tensor],
    *,
    buffer_size_bytes: int = PACKED_BUFFER_BYTES,
    plans: PackPlanBook | None = None,
) -> list[torch.Tensor]:
    """Pack ``tensors`` identically to :func:`pack_tensors`, writing multi-tensor groups into a reusable ``uint8``
    arena supplied by ``arena_allocator(needed_bytes)`` to avoid per-chunk allocations. Single-tensor groups and
    groups their producer already wrote in wire order are returned where they lie, and such a chunk asks for no arena
    at all. ``plans`` caches the layout of a chunk already packed before, so a repeated chunk costs a dict lookup."""
    signature = signature_of(tensors)
    plan = build_pack_plan(signature, buffer_size_bytes) if plans is None else plans.plan(signature, buffer_size_bytes)
    arena = arena_allocator(plan.arena_bytes) if plan.needs_arena(tensors) else None
    return plan.copy_into(tensors, arena)


def broadcast_packed(
    buffers: Sequence[torch.Tensor],
    group: PyNcclCommunicator,
    streams: list[torch.cuda.Stream],
    *,
    ready: torch.cuda.Event | None,
    stream_offset: int = 0,
    stream_events: list[torch.cuda.Event | None] | None = None,
    on_reader: Callable[[torch.cuda.Event], None] | None = None,
) -> int:
    """Broadcast each of ``buffers`` as one NCCL op, alternating across ``streams`` starting at ``stream_offset``,
    once ``ready`` (recorded by the packing) has passed. The buffers are only read, so any number of communicators may
    send the same ones. When ``stream_events`` is provided, each stream syncs only its own previous broadcast event
    instead of polling an idle stream; returns the next ``stream_offset``."""
    if len(streams) != PACKED_NUM_BUFFERS:
        raise ValueError(f"streams must match PACKED_NUM_BUFFERS ({PACKED_NUM_BUFFERS}), got {len(streams)}")
    if stream_events is not None and len(stream_events) != PACKED_NUM_BUFFERS:
        raise ValueError(
            f"stream_events must match PACKED_NUM_BUFFERS ({PACKED_NUM_BUFFERS}), got {len(stream_events)}"
        )
    for index, buffer in enumerate(buffers):
        slot = (stream_offset + index) % PACKED_NUM_BUFFERS
        stream = streams[slot]
        # A server death mid-sync raises here instead of hanging the broadcast.
        if stream_events is not None:
            previous = stream_events[slot]
            if previous is not None:
                bounded_event_sync(
                    previous, timeout_s=CHUNK_SYNC_TIMEOUT_S, what="packed weight broadcast", abort=group.abort
                )
                stream_events[slot] = None
        else:
            bounded_stream_sync(
                stream, timeout_s=CHUNK_SYNC_TIMEOUT_S, what="packed weight broadcast", abort=group.abort
            )
        with torch.cuda.stream(stream):
            if ready is not None:
                stream.wait_event(ready)
            hold_for_stream(buffer, stream)
            group.broadcast(buffer)
            if stream_events is not None or on_reader is not None:
                done = torch.cuda.Event()
                done.record(stream)
                if stream_events is not None:
                    stream_events[slot] = done
                if on_reader is not None:
                    on_reader(done)
    return (stream_offset + len(buffers)) % PACKED_NUM_BUFFERS
