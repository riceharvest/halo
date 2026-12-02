"""Streaming FP8 -> BF16/FP32 dequantization for the lazy safetensors loader, and the pinned host ring that feeds it:
a shard-offset read order, a grow-only staging buffer per slot, and a bounded multi-threaded reader."""

from __future__ import annotations

import json
import math
import os
import struct
import threading
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch

from halo.env import env_flag, env_int, env_str, parse_flag
from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX

if TYPE_CHECKING:
    from halo.model_loading.lazy_safetensors.materialization import WeightPlan

FP8_SCALE_SUFFIX = SCALE_SUFFIX
FP8_SIDECAR_SUFFIXES = (FP8_SCALE_SUFFIX, "_activation_scale", ".activation_scale")
FP8_SIDECAR_IGNORE_PATTERNS = (r"_scale_inv$", r"_activation_scale$", r"\.activation_scale$")

STAGE_SLOTS = 4
READ_THREADS = 4

# A PCIe DMA copy starts on a 256-byte boundary, a multiple of every dtype's size.
_DMA_BYTES = 256
# A safetensors shard opens with its header length as a little-endian u64.
_HEADER_LENGTH_BYTES = 8
# Sorts a key the shard header lacks after every key it holds.
_UNKNOWN_OFFSET = 1 << 62


def _align_up(nbytes: int) -> int:
    """``nbytes`` rounded up to the boundary a DMA copy starts on."""
    return -(-nbytes // _DMA_BYTES) * _DMA_BYTES


def _require_positive(value: int, what: str) -> int:
    """``value`` when it is at least 1, else a raise: a zero slot, worker or depth count stalls the load."""
    if value < 1:
        raise ValueError(f"{what} must be at least 1, got {value}.")
    return value


def _allocate_host_buffer(nbytes: int) -> torch.Tensor:
    """A host ``uint8`` buffer for one staging slot, page-locked where a device can DMA from it. A CPU-only torch build
    has no page-locked allocator and asking for one raises, so it takes a plain buffer and the stage stays a memcpy."""
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=torch.cuda.is_available())


def is_fp8_sidecar_key(key: str) -> bool:
    """Whether ``key`` is an FP8 quantization sidecar (weight scale or static activation scale)."""
    return key.endswith(FP8_SIDECAR_SUFFIXES)


def is_fp8_tensor(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is a 1-byte floating-point (FP8) tensor."""
    return tensor.is_floating_point() and tensor.element_size() == 1


def streaming_fp8_env_override() -> bool | None:
    """Explicit ``HALO_STREAMING_FP8_LOAD`` boolean override, or ``None`` when unset."""
    raw = env_str("HALO_STREAMING_FP8_LOAD")
    if raw is None or not raw.strip():
        return None
    return parse_flag(raw)


def streaming_fp8_enabled(*, default: bool = True) -> bool:
    """Whether streaming FP8 dequantization is enabled (controlled by ``HALO_STREAMING_FP8_LOAD``)."""
    return env_flag("HALO_STREAMING_FP8_LOAD", default=default)


def async_h2d_enabled() -> bool:
    """Whether CUDA pinned-memory async H2D prefetching is enabled for streaming weight loads."""
    return env_flag("HALO_STREAMING_FP8_ASYNC_H2D", default=True)


def staging_slots() -> int:
    """Staging slots in the pinned host ring (``HALO_STREAMING_FP8_STAGE_SLOTS``, at least 1)."""
    return max(1, env_int("HALO_STREAMING_FP8_STAGE_SLOTS", STAGE_SLOTS))


def staging_threads() -> int:
    """Reader threads feeding the pinned ring (``HALO_STREAMING_FP8_READ_THREADS``, at least 1)."""
    return max(1, env_int("HALO_STREAMING_FP8_READ_THREADS", READ_THREADS))


def extract_fp8_quant_config(config: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return the FP8 ``quantization_config`` dict from a raw ``config.json`` (root or ``text_config``), or ``None``."""
    if not isinstance(config, dict):
        return None
    for container in (config, config.get("text_config")):
        if not isinstance(container, dict):
            continue
        quant = container.get("quantization_config")
        if isinstance(quant, dict) and quant.get("quant_method") == "fp8" and quant.get("fmt", "e4m3") == "e4m3":
            return quant
    return None


def parse_fp8_block_size(quant_config: dict[str, Any] | None) -> tuple[int, int] | None:
    """Parse ``weight_block_size: [rows, cols]`` from an FP8 ``quantization_config``, or ``None`` for static FP8."""
    if not isinstance(quant_config, dict):
        return None
    block = quant_config.get("weight_block_size")
    if block is None:
        return None
    if len(block) != 2:
        raise ValueError(f"Unsupported FP8 weight_block_size={block!r}; expected a 2-element [rows, cols] grid.")
    block_rows, block_cols = int(block[0]), int(block[1])
    if block_rows <= 0 or block_cols <= 0:
        raise ValueError(f"Invalid FP8 weight_block_size={block!r}; block dimensions must be positive.")
    return block_rows, block_cols


def _dequantize_block_2d(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_shape: tuple[int, int],
    name: str,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    rows, cols = weight.shape
    block_rows, block_cols = block_shape
    grid_rows = math.ceil(rows / block_rows)
    grid_cols = math.ceil(cols / block_cols)
    if tuple(scale_inv.shape) != (grid_rows, grid_cols):
        raise ValueError(
            f"{name}: FP8 scale grid {tuple(scale_inv.shape)} does not match "
            f"ceil({rows}/{block_rows}) x ceil({cols}/{block_cols}) = {(grid_rows, grid_cols)}"
        )
    if rows % block_rows == 0 and cols % block_cols == 0:
        # Exact divisible fast path: broadcast without allocating an expanded [rows, cols] scale buffer.
        # IEEE-754 elementwise fp32 multiply + cast is bit-identical to repeat_interleave.
        dequant = (
            weight.float().view(grid_rows, block_rows, grid_cols, block_cols) * scale_inv.float()[:, None, :, None]
        )
        return dequant.reshape(rows, cols).to(out_dtype)
    scales = scale_inv.float().repeat_interleave(block_rows, dim=0)[:rows]
    scales = scales.repeat_interleave(block_cols, dim=1)[:, :cols]
    return (weight.float() * scales).to(out_dtype)


def _dequantize_block_3d(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_shape: tuple[int, int],
    name: str,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    experts, rows, cols = weight.shape
    block_rows, block_cols = block_shape
    grid_rows = math.ceil(rows / block_rows)
    grid_cols = math.ceil(cols / block_cols)
    if tuple(scale_inv.shape) != (experts, grid_rows, grid_cols):
        raise ValueError(
            f"{name}: 3-D FP8 scale grid {tuple(scale_inv.shape)} does not match "
            f"({experts}, ceil({rows}/{block_rows}), ceil({cols}/{block_cols})) = {(experts, grid_rows, grid_cols)}"
        )
    if rows % block_rows == 0 and cols % block_cols == 0:
        dequant = (
            weight.float().view(experts, grid_rows, block_rows, grid_cols, block_cols)
            * scale_inv.float()[:, :, None, :, None]
        )
        return dequant.reshape(experts, rows, cols).to(out_dtype)
    scales = scale_inv.float().repeat_interleave(block_rows, dim=1)[:, :rows, :]
    scales = scales.repeat_interleave(block_cols, dim=2)[:, :, :cols]
    return (weight.float() * scales).to(out_dtype)


def _infer_block_size(rows: int, cols: int, grid_rows: int, grid_cols: int) -> tuple[int, int] | None:
    """Infer exact block size when ``weight_block_size`` was not passed explicitly and dims divide evenly."""
    if grid_rows <= 0 or grid_cols <= 0:
        return None
    if rows % grid_rows == 0 and cols % grid_cols == 0:
        return rows // grid_rows, cols // grid_cols
    return None


def dequantize_fp8_tensor(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: tuple[int, int] | None = None,
    name: str = "",
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize an FP8-E4M3 weight tensor with its ``_scale_inv`` tensor in fp32, rounding once to ``out_dtype``.

    Produces output bit-identical to :mod:`halo.checkpoint.tools.fp8_dequant` for:
    - per-tensor scalar scale (any weight rank),
    - per-expert 1-D scale on a 3-D fused expert bank ``[E, ...]``,
    - 2-D block-scaled weights ``[R, C]`` with ``[ceil(R/br), ceil(C/bc)]`` scales,
    - 3-D block-scaled expert banks ``[E, R, C]`` with ``[E, ceil(R/br), ceil(C/bc)]`` scales.
    """
    if scale_inv.numel() == 1:
        return (weight.float() * scale_inv.squeeze().float()).to(out_dtype)

    if weight.dim() == 3:
        squeezed = scale_inv.squeeze()
        if squeezed.dim() == 1 and squeezed.shape[0] == weight.shape[0]:
            return (weight.float() * squeezed.float().view(-1, 1, 1)).to(out_dtype)
        if scale_inv.dim() == 3 and scale_inv.shape[0] == weight.shape[0]:
            resolved_block = block_size or _infer_block_size(
                weight.shape[1], weight.shape[2], scale_inv.shape[1], scale_inv.shape[2]
            )
            if resolved_block is not None:
                return _dequantize_block_3d(weight, scale_inv, resolved_block, name, out_dtype)

    if weight.dim() == 2 and scale_inv.dim() == 2:
        resolved_block = block_size or _infer_block_size(
            weight.shape[0], weight.shape[1], scale_inv.shape[0], scale_inv.shape[1]
        )
        if resolved_block is not None:
            return _dequantize_block_2d(weight, scale_inv, resolved_block, name, out_dtype)

    raise ValueError(
        f"Unsupported FP8 scale layout for {name or '<tensor>'}: "
        f"weight={tuple(weight.shape)}, scale={tuple(scale_inv.shape)}, block_size={block_size}"
    )


def dequantize_fp8_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_size: tuple[int, int] | None = None,
    name: str = "",
    out_dtype: torch.dtype = torch.bfloat16,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """:func:`dequantize_fp8_tensor` on ``stream`` when ``weight`` is on CUDA, and with no stream on a CPU device, so
    one call serves the device pipeline and the host fallback with the same numbers."""
    if stream is not None and not weight.is_cuda:
        raise ValueError(
            f"{name or '<tensor>'}: dequantize stream {stream} needs a CUDA weight, and this one is on {weight.device}."
        )
    context = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with context:
        return dequantize_fp8_tensor(weight, scale, block_size=block_size, name=name, out_dtype=out_dtype)


def slice_scale_for_expert_shard(
    scale_slice: Any,
    scale_key: str,
    *,
    shard_dim: int,
    shard_start: int,
    shard_end: int,
    shard_total: int,
) -> torch.Tensor:
    """Read an FP8 ``_scale_inv`` slice matching an ``EXPERT_SHARD`` weight read.

    A scalar scale (1 element) applies to the whole expert bank and is read whole; a per-expert scale whose
    ``shard_dim`` spans the global expert count is sliced to ``[shard_start:shard_end]``.
    """
    shape = tuple(scale_slice.get_shape())
    if math.prod(shape) == 1:
        return scale_slice[...]
    if shard_dim < len(shape) and (not shard_total or shape[shard_dim] == shard_total):
        idx = [slice(None)] * len(shape)
        idx[shard_dim] = slice(shard_start, shard_end)
        return scale_slice[tuple(idx)]
    raise RuntimeError(
        f"Lazy load: FP8 scale key {scale_key!r} has shape {shape}, which is neither a scalar nor "
        f"aligned with shard_dim={shard_dim} (expected {shard_total} experts)."
    )


def shard_data_offsets(model_path: str, shard_files: Sequence[str]) -> dict[str, int]:
    """Map every checkpoint key to the absolute byte offset of its bytes, from each shard's header alone.

    A shard opens with its header length as a little-endian u64, then that many bytes of JSON whose ``data_offsets``
    are relative to the end of the header. Only the header is read, never a tensor's bytes, and nothing is cached
    across calls, so a rewritten checkpoint cannot go stale.
    """
    offsets: dict[str, int] = {}
    for shard_file in shard_files:
        path = os.path.join(model_path, shard_file)
        try:
            with open(path, "rb") as handle:
                lead = handle.read(_HEADER_LENGTH_BYTES)
                if len(lead) != _HEADER_LENGTH_BYTES:
                    raise RuntimeError(
                        f"{path}: a safetensors shard opens with a {_HEADER_LENGTH_BYTES}-byte header length, "
                        f"and this file holds {len(lead)} bytes."
                    )
                (header_bytes,) = struct.unpack("<Q", lead)
                available = os.fstat(handle.fileno()).st_size - _HEADER_LENGTH_BYTES
                if header_bytes > available:
                    raise RuntimeError(
                        f"{path}: the safetensors header declares {header_bytes} bytes of JSON and the file holds "
                        f"{available} after its length, so the shard is truncated or its header length is garbage."
                    )
                header = handle.read(header_bytes)
        except OSError as error:
            raise RuntimeError(f"{path}: cannot read the safetensors header ({error}).") from error
        try:
            entries = json.loads(header)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"{path}: the safetensors header is not JSON ({error}).") from error
        if not isinstance(entries, dict):
            raise RuntimeError(f"{path}: the safetensors header holds {type(entries).__name__}, not a key map.")
        data_start = _HEADER_LENGTH_BYTES + header_bytes
        for key, entry in entries.items():
            if key == "__metadata__":
                continue
            if not isinstance(entry, dict) or "data_offsets" not in entry:
                raise RuntimeError(
                    f"{path}: safetensors key {key!r} carries no data_offsets, so its place in the shard is unknown."
                )
            if key in offsets:
                raise RuntimeError(f"{path}: safetensors key {key!r} is in more than one shard of the checkpoint.")
            offsets[key] = data_start + int(entry["data_offsets"][0])
    return offsets


def read_order(plans: Sequence[WeightPlan], model_path: str) -> list[WeightPlan]:
    """``plans`` in the order a sequential reader wants them: each shard file front to back, by the file's rank among
    the sorted shard names and then by its ``disk_key``'s byte offset, with ``model_key`` breaking the tie. A key the
    shard's header lacks sorts last within its file. The order is total and deterministic, which is what keeps the
    shard reads sequential."""
    files = sorted({plan.shard_file for plan in plans})
    rank = {shard_file: index for index, shard_file in enumerate(files)}
    offsets = shard_data_offsets(model_path, files)
    return sorted(
        plans,
        key=lambda plan: (rank[plan.shard_file], offsets.get(plan.disk_key, _UNKNOWN_OFFSET), plan.model_key),
    )


class PinnedSlot:
    """One grow-only host buffer that every tensor staged in it reuses, so the pinned footprint is the ring's slot
    count and not the checkpoint's size. A slot claimed by a reader, or released with an event still to pass, is out
    of circulation: rewriting a buffer another thread or stream is reading is what a stale slot would do."""

    def __init__(self, index: int) -> None:
        self.index = index
        self._state = threading.Condition()
        self._buffer: torch.Tensor | None = None
        self._event: torch.cuda.Event | None = None
        self._claimed = False

    @property
    def nbytes(self) -> int:
        """Bytes this slot's buffer holds; a stage grows it and nothing shrinks it."""
        with self._state:
            return self._capacity()

    def stage(self, source: torch.Tensor, *, offset: int = 0) -> torch.Tensor:
        """Copy ``source`` into this slot and return the host region holding it, with ``source``'s dtype and shape.

        ``offset`` is where the copy starts and must be a multiple of 256 bytes, the boundary a DMA copy starts on;
        offset 0, a whole tensor on its own, always is, and a page-locked buffer is page aligned, so its offset 0 is
        too. A second tensor sharing the slot starts at :func:`_align_up` of the first one's size."""
        if offset % _DMA_BYTES:
            raise ValueError(
                f"PinnedSlot {self.index}: staging offset {offset} is not a multiple of {_DMA_BYTES} bytes, so the "
                f"copy would start on an odd DMA boundary."
            )
        end = offset + source.nbytes
        with self._state:
            if self._buffer is None or self._buffer.numel() < end:
                self._buffer = _allocate_host_buffer(end)
            buffer = self._buffer
        staged = buffer[offset:end].view(source.dtype).view(source.shape)
        staged.copy_(source)
        return staged

    def release(self, event: torch.cuda.Event | None = None) -> None:
        """Hand the slot back. ``event`` is the consumer's, recorded on the stream that reads this buffer, and the slot
        stays out of circulation until that event has passed."""
        with self._state:
            self._claimed = False
            self._event = event
            self._state.notify_all()

    def reusable(self) -> bool:
        """Whether nothing staged here is still in use: no reader holds it and any pending event has passed."""
        with self._state:
            return self._is_free()

    def _capacity(self) -> int:
        return 0 if self._buffer is None else self._buffer.numel()

    def _is_free(self) -> bool:
        return not self._claimed and (self._event is None or self._event.query())

    def _reserve(self, nbytes: int) -> bool:
        """Claim the slot for a staging of ``nbytes`` when it is free and already that large, so a reader needing a
        grow waits for a slot nobody is reading instead of reallocating one that is warm."""
        with self._state:
            if not self._is_free() or self._capacity() < nbytes:
                return False
            self._claimed = True
            self._event = None
            return True

    def _await_consumer(self) -> None:
        """Claim the slot once its reader has released it, blocking on that release and then on its event."""
        event = None
        while True:
            with self._state:
                if not self._claimed:
                    event, self._event = self._event, None
                    self._claimed = True
                    break
                self._state.wait()
        if event is not None:
            event.synchronize()

    def _drop(self) -> None:
        with self._state:
            self._buffer = None
            self._event = None
            self._claimed = False
            self._state.notify_all()


class PinnedRing:
    """A fixed number of :class:`PinnedSlot` buffers, handed out in turn. Readers acquire, the consumer releases, and
    the lock makes the two threads' view of a slot one view: a slot whose event has not passed is never handed out."""

    def __init__(self, slots: int | None = None) -> None:
        self.slots = _require_positive(staging_slots() if slots is None else slots, "PinnedRing slot count")
        self._ring = [PinnedSlot(index) for index in range(self.slots)]
        self._lock = threading.Lock()
        self._cursor = 0

    def acquire(self, nbytes: int) -> PinnedSlot:
        """A slot for ``nbytes``: the next free one in turn, preferring one already that large. Blocks only when every
        slot is still in use, and then on the slot at the cursor."""
        with self._lock:
            ordered = [self._ring[(self._cursor + step) % self.slots] for step in range(self.slots)]
            for minimum in (nbytes, 0) if nbytes else (0,):
                for slot in ordered:
                    if slot._reserve(minimum):
                        self._cursor = (slot.index + 1) % self.slots
                        return slot
            slot = ordered[0]
            slot._await_consumer()
            self._cursor = (slot.index + 1) % self.slots
            return slot

    def capacity_bytes(self) -> int:
        """Pinned host bytes the ring holds, summed over its slots."""
        return sum(slot.nbytes for slot in self._ring)

    def close(self) -> None:
        """Drop every buffer and hand the slots back, ending the ring's claim on pinned host memory. The consumer must
        be done with what it staged."""
        for slot in self._ring:
            slot._drop()


class StagedWeight:
    """One plan's weight and scale staged in a ring slot. :meth:`release` returns the slot once the stream that read it
    has passed ``event``; it is idempotent, so a caller may release on both a success path and a cleanup path."""

    def __init__(
        self, plan: WeightPlan, weight: torch.Tensor, scale: torch.Tensor | None, slot: PinnedSlot | None
    ) -> None:
        self.plan = plan
        self.weight = weight
        self.scale = scale
        self.slot = slot

    def release(self, event: torch.cuda.Event | None = None) -> None:
        """Hand the slot back, to be rewritten once ``event`` (recorded on the reading stream) has passed."""
        slot, self.slot = self.slot, None
        if slot is not None:
            slot.release(event)


class AsyncPinnedPrefetcher:
    """Streams ``plans`` off the caller's reader into a pinned ring, ``depth`` of them in flight, and hands them to the
    consumer in the order the plans were given. A worker stages a whole result into one slot — the weight, then the
    scale at the next aligned offset — so the pinned footprint is the ring's capacity, not the checkpoint's."""

    def __init__(
        self,
        fetch: Callable[[WeightPlan], tuple[torch.Tensor, torch.Tensor | None]],
        *,
        ring: PinnedRing | None = None,
        threads: int | None = None,
        depth: int | None = None,
    ) -> None:
        self._fetch = fetch
        self._owns_ring = ring is None
        self._ring = PinnedRing() if ring is None else ring
        self._threads = _require_positive(staging_threads() if threads is None else threads, "the prefetch threads")
        self._depth = _require_positive(self._ring.slots if depth is None else depth, "the prefetch depth")
        self._pool: ThreadPoolExecutor | None = None
        self._plans: Iterator[WeightPlan] = iter(())
        self._staged: deque[Future[StagedWeight]] = deque()

    def start(self, plans: Sequence[WeightPlan]) -> None:
        """Queue the first ``depth`` reads, so :meth:`next` finds work in flight from its first call."""
        if self._pool is not None:
            raise RuntimeError("AsyncPinnedPrefetcher.start() was called twice; close() the running one first.")
        self._pool = ThreadPoolExecutor(max_workers=self._threads, thread_name_prefix="halo-fp8-prefetch")
        self._plans = iter(plans)
        self._fill()

    def next(self) -> StagedWeight:
        """The next plan's staged weight, in the order the plans were given. A reader's failure raises here with its
        own type and message, on the consumer's thread."""
        if self._pool is None:
            raise RuntimeError("AsyncPinnedPrefetcher.next() before start(plans).")
        if not self._staged:
            raise StopIteration(
                "AsyncPinnedPrefetcher.next(): every plan has been handed out; start(plans) a new run to read more."
            )
        staged = self._staged.popleft().result()
        self._fill()
        return staged

    def close(self) -> None:
        """Stop the pool and join its workers; a ring this prefetcher did not create stays the caller's to close."""
        pool, self._pool = self._pool, None
        if pool is None:
            return
        self._staged.clear()
        try:
            pool.shutdown(wait=True, cancel_futures=True)
        finally:
            if self._owns_ring:
                self._ring.close()

    def __enter__(self) -> AsyncPinnedPrefetcher:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _fill(self) -> None:
        """Queue reads until ``depth`` are in flight or the plans run out."""
        while len(self._staged) < self._depth:
            plan = next(self._plans, None)
            if plan is None:
                return
            self._staged.append(self._pool.submit(self._stage, plan))

    def _stage(self, plan: WeightPlan) -> StagedWeight:
        """Read ``plan`` and copy it into one slot: the weight at offset 0, the scale at the next aligned offset."""
        weight, scale = self._fetch(plan)
        scale_offset = _align_up(weight.nbytes)
        slot = self._ring.acquire(scale_offset + (0 if scale is None else scale.nbytes))
        try:
            staged_weight = slot.stage(weight)
            staged_scale = None if scale is None else slot.stage(scale, offset=scale_offset)
        except BaseException:
            # A slot claimed by a staging that failed would never be handed back, stalling every later read.
            slot.release()
            raise
        return StagedWeight(plan, staged_weight, staged_scale, slot)
