"""Materializing a planned safetensors checkpoint onto a meta shell, key by key; the expert disk layout is the EP
planner's knowledge and arrives here as plans."""

from __future__ import annotations

import gc
import logging
import os
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from functools import partial

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import PreTrainedModel

from halo.hardware import device_total_bytes
from halo.kernels.lowp.dequant_triton import warm_stream_dequant
from halo.log import KEY_PREVIEW_COUNT
from halo.model_loading.checkpoint_coverage import verify_checkpoint_coverage
from halo.model_loading.dtype import reject_fp8_tensor
from halo.model_loading.lazy_safetensors.conversion import FanIn
from halo.model_loading.lazy_safetensors.fp8_streaming import (
    FP8_SCALE_SUFFIX,
    AsyncPinnedPrefetcher,
    PinnedRing,
    ShardSpan,
    StagedRead,
    async_h2d_enabled,
    dequantize_fp8_weight,
    is_fp8_tensor,
    read_order,
    shard_spans,
    slice_scale_for_expert_shard,
    staging_slots,
    staging_threads,
    streaming_fp8_enabled,
)
from halo.models.introspection.param_roles import fp32_pinned_names

logger = logging.getLogger(__name__)


class WeightAction(Enum):
    EXPERT_SHARD = "expert_shard"
    REPLICATE = "replicate"
    IGNORE = "ignore"


@dataclass
class WeightPlan:
    action: WeightAction
    shard_file: str
    disk_key: str
    model_key: str
    shard_dim: int = 0
    shard_start: int = 0
    shard_end: int = 0
    # Hub-conversion ops applied after the ranged read; a leading fan-in reads its siblings the same way.
    ops: tuple = ()
    # Full extent the model expects along ``shard_dim`` (the config's expert count); 0 is unknown.
    shard_total: int = 0

    @property
    def disk_keys(self) -> tuple[str, ...]:
        """Every checkpoint key this plan reads: its own, then a fan-in's siblings."""
        return (self.disk_key, *(sibling for op in self.ops if isinstance(op, FanIn) for sibling in op.siblings))


@dataclass
class LoadStats:
    """What one :meth:`SafetensorsWeightLoader.load_into_model` moved, in the units a wire-byte report wants:
    ``h2d_bytes`` counts the bytes copied host to device as they sit on disk (a raw FP8 weight is one byte per
    parameter, never its dequantized output), ``dequant_bytes`` the bytes of dequantized output produced, and
    ``staging_bytes`` the peak pinned host footprint the staging ring held. The synchronous path copies on one
    stream and reports ``h2d_bytes`` 0."""

    tensors: int = 0
    expert_sharded: int = 0
    fp8_streamed: int = 0
    h2d_bytes: int = 0
    dequant_bytes: int = 0
    staging_bytes: int = 0

    def to_dict(self) -> dict[str, int]:
        """The counters by field name, for a benchmark's or a manifest's report."""
        return {
            "tensors": self.tensors,
            "expert_sharded": self.expert_sharded,
            "fp8_streamed": self.fp8_streamed,
            "h2d_bytes": self.h2d_bytes,
            "dequant_bytes": self.dequant_bytes,
            "staging_bytes": self.staging_bytes,
        }


def _hold_for_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    """Keep a CUDA ``tensor`` the copy stream allocated from returning to the allocator while ``stream`` still reads
    it: the assigned model tensor lives on, but a scale or an intermediate does not."""
    if tensor.is_cuda:
        tensor.record_stream(stream)


def materialize_weight_plan(plan: WeightPlan, read: Callable[[str, WeightPlan], torch.Tensor]) -> torch.Tensor:
    """Read a plan and replay its conversion ops through the caller's whole/ranged tensor reader."""
    tensor = read(plan.disk_key, plan)
    for op in plan.ops:
        if isinstance(op, FanIn):
            tensor = op.combine(tensor, [read(sibling, plan) for sibling in op.siblings])
        else:
            tensor = op(tensor)
    return tensor


def _resolve_owner(model: nn.Module, key: str) -> tuple[nn.Module, str]:
    owner, _, attr = key.rpartition(".")
    return model.get_submodule(owner), attr


def _target_tensor(model: nn.Module, key: str):
    """The live object currently at ``key`` on ``model``, or ``None`` when the path does not resolve."""
    try:
        owner, attr = _resolve_owner(model, key)
    except AttributeError:
        return None
    return getattr(owner, attr, None)


def verify_loaded_shape(
    model: nn.Module,
    model_key: str,
    source: str,
    tensor: torch.Tensor,
    shard_dim: int | None = None,
    shard_len: int | None = None,
) -> None:
    """Refuse a tensor whose shape disagrees with the live target's, since the lazy path installs the disk tensor and
    the checkpoint's shape would win. ``shard_dim``/``shard_len`` also catch a checkpoint with fewer experts than the
    config, where a ranged read past the end returns fewer rows instead of raising."""
    live = _target_tensor(model, model_key)
    if not isinstance(live, torch.Tensor):
        raise RuntimeError(
            f"Lazy load: planned model key {model_key!r} (from {source}) resolves to no tensor on "
            f"the model shell — the plan and the model tree disagree about this key."
        )
    expected = list(live.shape)
    if shard_dim is not None and shard_len is not None:
        expected[shard_dim] = shard_len
    if list(tensor.shape) == expected:
        return
    sliced = "" if shard_dim is None else f" (dim {shard_dim} = this rank's {shard_len}-expert slice)"
    raise RuntimeError(
        f"Lazy load: tensor from {source} has shape {tuple(tensor.shape)} but model tensor "
        f"{model_key!r} expects {tuple(expected)}{sliced}. The checkpoint does not match the "
        f"config.json the model was built from (e.g. a patch_vocab-grown checkpoint paired with "
        f"the base config, or a changed intermediate_size / expert count)."
    )


def assign_tensor_to_model(model: nn.Module, key: str, tensor: torch.Tensor, *, preserve_parameter: bool = False):
    """Install a real tensor, optionally retaining a pre-wrapper plain parameter's tied aliases."""
    owner, attr = _resolve_owner(model, key)
    old = getattr(owner, attr, None)
    if isinstance(old, nn.Parameter):
        if preserve_parameter:
            if type(old) is not nn.Parameter or type(old.data) is not torch.Tensor or old.is_meta:
                raise TypeError(f"Cannot replace storage of {key!r}: expected a real, plain pre-wrapper parameter.")
            old.data = tensor
        else:
            setattr(owner, attr, nn.Parameter(tensor, requires_grad=old.requires_grad))
    elif attr in dict(owner.named_buffers(recurse=False)):
        owner.register_buffer(attr, tensor)
    else:
        setattr(owner, attr, tensor)


class SafetensorsWeightLoader:
    """Materializes weight plans from a checkpoint whose index is ``weight_map``. Plan-named shards open before any
    read, so a missing one fails first; a shard reached only through a fan-in sibling opens on first use.

    When ``streaming_fp8`` is active (default-on unless ``HALO_STREAMING_FP8_LOAD=0``) and an FP8 weight tensor has a
    co-located ``<disk_key>_scale_inv`` in ``weight_map``, the tensor is dequantized on the fly (static scalar,
    per-expert 1-D, or block-scaled 2-D/3-D) without an offline FP8 -> BF16 conversion pass. On CUDA devices a pinned
    staging ring feeds the readers and two streams split the move: one copies a plan's raw checkpoint bytes (and its
    scale) host to device, the other waits on that copy and dequantizes, so a tensor's dequantization overlaps the next
    one's transfer. ``stats`` reports the bytes each step moved.
    """

    def __init__(
        self,
        model_path: str,
        weight_map: dict[str, str],
        device: str = "cpu",
        *,
        fp8_block_size: tuple[int, int] | None = None,
        streaming_fp8: bool | None = None,
    ):
        self._model_path = model_path
        self._weight_map = weight_map
        self._device = device
        self._fp8_block_size = fp8_block_size
        self._streaming_fp8 = streaming_fp8_enabled(default=True) if streaming_fp8 is None else streaming_fp8
        self._handles: dict = {}
        self._stats = LoadStats()
        self._dequant_scratch: torch.Tensor | None = None

    @property
    def stats(self) -> LoadStats:
        """What the last :meth:`load_into_model` moved; reset at the start of each load."""
        return self._stats

    def load_into_model(
        self,
        model: nn.Module,
        plans: list[WeightPlan],
        dtype: torch.dtype | None = None,
        keep_fp32: frozenset[str] = frozenset(),
    ):
        """Assign every non-``IGNORE`` plan's tensor, shape-checked. Float parameters take ``dtype`` (FSDP2 rejects
        mixed dtypes in one shard group) except the ``keep_fp32`` masters; a float buffer keeps its stored dtype unless
        the family pins it."""
        pinned = fp32_pinned_names(model, include_buffers=True)
        live = [plan for plan in plans if plan.action != WeightAction.IGNORE]
        self._stats = LoadStats(tensors=len(live))
        ring = self._staging_ring(live)
        if ring is not None:
            self._load_into_model_async_cuda(model, live, dtype=dtype, keep_fp32=keep_fp32, pinned=pinned, ring=ring)
            return

        try:
            for shard_file in sorted({plan.shard_file for plan in live}):
                self._handle(shard_file)
            for plan in live:
                # Ops act on non-shard dims (asserted at planning), so the ranged reads stay valid.
                tensor = materialize_weight_plan(plan, self._read)
                scale = self._maybe_read_scale(plan, tensor)
                dequant_bytes = self._finalize_and_assign(
                    model, plan, tensor, scale, dtype=dtype, keep_fp32=keep_fp32, pinned=pinned
                )
                self._stats.expert_sharded += plan.action == WeightAction.EXPERT_SHARD
                self._stats.dequant_bytes += dequant_bytes
                self._stats.fp8_streamed += dequant_bytes > 0
            self._log_loaded()
        finally:
            self._handles.clear()
            self._dequant_scratch = None

    def _staging_ring(self, live: list[WeightPlan]) -> PinnedRing | None:
        """The pinned ring the CUDA pipeline stages reads in, or ``None`` for the synchronous path, saying why.

        A ring holds no host memory until a reader stages into it, so building one here cannot fail; a page-locked
        allocation that does fail raises out of the reader, on the consumer's thread, rather than shrinking the load
        quietly."""
        slots, threads = staging_slots(), staging_threads()
        if not torch.cuda.is_available():
            reason = "torch reports no CUDA device"
        elif not str(self._device).startswith("cuda"):
            reason = f"device={self._device} is not a CUDA device"
        elif not async_h2d_enabled():
            reason = "HALO_STREAMING_FP8_ASYNC_H2D=0"
        elif len(live) < 2:
            reason = f"{len(live)} weight plan(s) cannot fill a pipeline"
        else:
            logger.info(
                f"Loading {len(live)} parameters to device={self._device} through the pinned staging pipeline "
                f"({slots} slots, {threads} reader threads)."
            )
            return PinnedRing(slots)
        logger.info(f"Loading {len(live)} parameters to device={self._device} synchronously: {reason}.")
        return None

    def _load_into_model_async_cuda(
        self,
        model: nn.Module,
        live: list[WeightPlan],
        *,
        dtype: torch.dtype | None,
        keep_fp32: frozenset[str],
        pinned: frozenset[str],
        ring: PinnedRing,
    ) -> None:
        """Overlap CPU safetensors reads (pinned, staged in ``ring``) with non-blocking H2D copies on one stream and
        GPU FP8 -> BF16 dequantization on a second, which waits on the copy of each tensor."""
        cpu_handles: dict = {}
        handles_lock = threading.Lock()

        def _cpu_handle(shard_file: str):
            with handles_lock:
                handle = cpu_handles.get(shard_file)
                if handle is None:
                    handle = cpu_handles[shard_file] = safe_open(
                        os.path.join(self._model_path, shard_file), framework="pt", device="cpu"
                    )
                return handle

        def _read_cpu(disk_key: str, plan: WeightPlan) -> torch.Tensor:
            return self._read_with_handle(disk_key, plan, _cpu_handle)

        spans = shard_spans(self._model_path, sorted({plan.shard_file for plan in live}))
        fp8 = self._streaming_fp8 and any(key.endswith(FP8_SCALE_SUFFIX) for key in self._weight_map)

        def _fetch_plan(plan: WeightPlan) -> StagedRead:
            direct = self._direct_read(plan, spans)
            if direct is not None:
                return direct
            tensor = materialize_weight_plan(plan, _read_cpu)
            scale = self._maybe_read_scale(plan, tensor, handle_fn=_cpu_handle)
            return StagedRead.copied(tensor, scale)

        if fp8:
            # The fused dequant compiles on its first launch here, at load, not inside the pipeline below.
            warm_stream_dequant(self._device)
        copy_stream = torch.cuda.Stream(device=self._device)
        dequant_stream = torch.cuda.Stream(device=self._device)
        try:
            # Validate all primary shards exist before spawning the prefetch threads.
            for shard_file in sorted({plan.shard_file for plan in live}):
                _cpu_handle(shard_file)
            with AsyncPinnedPrefetcher(_fetch_plan, ring=ring, threads=staging_threads()) as prefetcher:
                prefetcher.start(read_order(live, self._model_path))
                for _ in live:
                    staged = prefetcher.next()
                    plan = staged.plan
                    with torch.cuda.stream(copy_stream):
                        tensor = staged.weight.to(self._device, non_blocking=True)
                        scale = None if staged.scale is None else staged.scale.to(self._device, non_blocking=True)
                        self._stats.h2d_bytes += tensor.nbytes + (0 if scale is None else scale.nbytes)
                        copied = torch.cuda.Event()
                        copied.record(copy_stream)
                    # The slot's pinned host bytes are free again only once the copy of them has retired.
                    staged.release(copied)
                    with torch.cuda.stream(dequant_stream):
                        dequant_stream.wait_event(copied)
                        # Both device copies were allocated on the copy stream and are read here.
                        _hold_for_stream(tensor, dequant_stream)
                        if scale is not None:
                            _hold_for_stream(scale, dequant_stream)
                        dequant_bytes = self._finalize_and_assign(
                            model,
                            plan,
                            tensor,
                            scale,
                            dtype=dtype,
                            keep_fp32=keep_fp32,
                            pinned=pinned,
                            stream=dequant_stream,
                        )
                    self._stats.expert_sharded += plan.action == WeightAction.EXPERT_SHARD
                    self._stats.dequant_bytes += dequant_bytes
                    self._stats.fp8_streamed += dequant_bytes > 0
                # The assigned tensors are read from the caller's stream, after both halves of every plan.
                caller = torch.cuda.current_stream(self._device)
                caller.wait_stream(copy_stream)
                caller.wait_stream(dequant_stream)
                self._stats.staging_bytes = ring.capacity_bytes()
            self._log_loaded()
        finally:
            ring.close()
            cpu_handles.clear()
            self._dequant_scratch = None

    def _log_loaded(self) -> None:
        stats = self._stats
        fp8_note = f", {stats.fp8_streamed} streamed from FP8" if stats.fp8_streamed else ""
        logger.info(
            f"Loaded {stats.tensors} parameters ({stats.expert_sharded} expert-sharded{fp8_note}) "
            f"to device={self._device} ({stats.h2d_bytes} B host-to-device, {stats.staging_bytes} B pinned staging)"
        )

    def _finalize_and_assign(
        self,
        model: nn.Module,
        plan: WeightPlan,
        tensor: torch.Tensor,
        scale: torch.Tensor | None,
        *,
        dtype: torch.dtype | None,
        keep_fp32: frozenset[str],
        pinned: frozenset[str],
        stream: torch.cuda.Stream | None = None,
    ) -> int:
        """Dequantize, cast to the plan's dtype and install the tensor; returns the bytes of dequantized output, 0 when
        the tensor arrived at its stored dtype. ``stream`` queues the dequantization on the pipeline's dequant stream
        and is ``None`` on the synchronous path."""
        sharded = plan.action == WeightAction.EXPERT_SHARD
        verify_loaded_shape(
            model,
            plan.model_key,
            f"checkpoint key(s) {plan.disk_keys}",
            tensor,
            shard_dim=plan.shard_dim if sharded else None,
            shard_len=plan.shard_end - plan.shard_start if sharded else None,
        )
        dequantized = False
        target = _target_tensor(model, plan.model_key)
        is_param = isinstance(target, nn.Parameter)
        if scale is not None and is_fp8_tensor(tensor):
            if plan.model_key in keep_fp32 or (not is_param and plan.model_key in pinned):
                out_dtype = torch.float32
            else:
                out_dtype = dtype or torch.bfloat16
            tensor = dequantize_fp8_weight(
                tensor,
                scale,
                block_size=self._fp8_block_size,
                name=plan.model_key,
                out_dtype=out_dtype,
                scratch=self._dequant_scratch_for(tensor, out_dtype),
                stream=stream,
            )
            dequantized = True
        elif tensor.is_floating_point() and is_param:
            reject_fp8_tensor(plan.model_key, tensor, dtype)
            if dtype is not None:
                tensor = tensor.to(torch.float32 if plan.model_key in keep_fp32 else dtype)
        elif tensor.is_floating_point() and plan.model_key in pinned:
            tensor = tensor.to(torch.float32)
        assign_tensor_to_model(model, plan.model_key, tensor)
        return tensor.nbytes if dequantized else 0

    def _direct_read(self, plan: WeightPlan, spans: dict[str, ShardSpan]) -> StagedRead | None:
        """A read straight into the pinned slot when the plan's bytes are one contiguous run per key, or ``None`` when
        the plan needs the materializer: a fan-in sibling, a conversion op, or a slice off the leading dim.

        The span and the scale come from the shard headers, so this decides without touching a payload: a plan whose
        weight or scale is not one run is read the old way, and the copy that costs is the one on the pipeline's
        thread rather than a second host copy of every tensor.
        """
        if len(plan.disk_keys) != 1:
            return None
        weight = spans.get(plan.disk_key)
        if weight is None:
            return None
        if plan.action == WeightAction.EXPERT_SHARD:
            # Only the leading dim is one contiguous run, and a checkpoint with fewer experts than the config declares
            # is the materializer's to refuse, with the message that says which count is wrong.
            if plan.shard_dim != 0 or plan.shard_end <= plan.shard_start:
                return None
            if plan.shard_total and weight.shape[0] != plan.shard_total:
                return None
            weight = weight.rows(plan.shard_start, plan.shard_end)
        scale, readable = self._direct_scale_span(plan, weight, spans)
        if not readable:
            return None
        return StagedRead.spans(self._model_path, weight, scale)

    def _direct_scale_span(
        self, plan: WeightPlan, weight: ShardSpan, spans: dict[str, ShardSpan]
    ) -> tuple[ShardSpan | None, bool]:
        """``plan``'s FP8 scale span, which is ``None`` when its weight carries no scale, and whether the plan can be
        read this way at all. A scale off the leading dim, or one whose grid disagrees with the config's expert count,
        is the materializer's to read and to refuse."""
        if not self._streaming_fp8 or not (weight.dtype.is_floating_point and weight.dtype.itemsize == 1):
            return None, True
        scale_key = f"{plan.disk_key}{FP8_SCALE_SUFFIX}"
        if scale_key not in self._weight_map:
            return None, True
        span = spans.get(scale_key)
        if span is None:
            return None, False
        if plan.action != WeightAction.EXPERT_SHARD or span.nbytes == span.dtype.itemsize:
            return span, True
        if plan.shard_dim >= len(span.shape) or plan.shard_dim != 0:
            return None, False
        if plan.shard_total and span.shape[plan.shard_dim] != plan.shard_total:
            return None, False
        return span.rows(plan.shard_start, plan.shard_end), True

    def _maybe_read_scale(
        self, plan: WeightPlan, tensor: torch.Tensor, *, handle_fn: Callable[[str], object] | None = None
    ) -> torch.Tensor | None:
        if not self._streaming_fp8 or not is_fp8_tensor(tensor):
            return None
        scale_key = f"{plan.disk_key}{FP8_SCALE_SUFFIX}"
        shard_file = self._weight_map.get(scale_key)
        if shard_file is None:
            return None
        reader = handle_fn or self._handle
        scale_slice = reader(shard_file).get_slice(scale_key)
        if plan.action != WeightAction.EXPERT_SHARD:
            return scale_slice[...]
        return slice_scale_for_expert_shard(
            scale_slice,
            scale_key,
            shard_dim=plan.shard_dim,
            shard_start=plan.shard_start,
            shard_end=plan.shard_end,
            shard_total=plan.shard_total,
        )

    def _dequant_scratch_for(self, tensor: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor | None:
        """The fp32 staging buffer to widen ``tensor`` into, reused across the tensors of one load, or ``None``.

        A fresh buffer the size of a weight sits above glibc's mmap threshold, so its pages come back from the kernel
        on every tensor and cost more than the dequant multiply does. One buffer that grows to the largest weight
        turns that into a plain write without raising the peak: the widest tensor still sizes it, exactly as the
        transient allocation it replaces did, and every narrower one is a prefix of it. A CUDA tensor gets ``None``
        because the caching allocator already reuses the block, and so does an fp32 result, where the widening would
        be handed back as the loaded tensor and overwritten by the next key.
        """
        if tensor.device.type != "cpu" or out_dtype == torch.float32:
            return None
        needed = tensor.numel()
        if self._dequant_scratch is None or self._dequant_scratch.numel() < needed:
            self._dequant_scratch = torch.empty(needed, dtype=torch.float32)
        return self._dequant_scratch[:needed].view(tensor.shape)

    def _handle(self, shard_file: str):
        handle = self._handles.get(shard_file)
        if handle is None:
            handle = self._handles[shard_file] = safe_open(
                os.path.join(self._model_path, shard_file), framework="pt", device=self._device
            )
        return handle

    def _read_with_handle(self, disk_key: str, plan: WeightPlan, handle_fn: Callable[[str], object]) -> torch.Tensor:
        """``disk_key`` read the way ``plan`` reads its own key: whole, or this rank's expert slice."""
        shard_file = self._weight_map.get(disk_key)
        if shard_file is None:
            raise RuntimeError(
                f"Lazy load: planned checkpoint key {disk_key!r} (for model tensor {plan.model_key!r}) "
                f"is absent from the safetensors index at {self._model_path}."
            )
        s = handle_fn(shard_file).get_slice(disk_key)
        if plan.action != WeightAction.EXPERT_SHARD:
            return s[...]

        shape = s.get_shape()
        if plan.shard_total and shape[plan.shard_dim] != plan.shard_total:
            # A longer axis satisfies the ranged reads without error and no rank would own the extra
            # experts; a shorter one returns fewer rows and is caught by the post-read shape check.
            raise RuntimeError(
                f"Lazy load: checkpoint key {disk_key!r} holds {shape[plan.shard_dim]} "
                f"experts on dim {plan.shard_dim}, but the config declares {plan.shard_total}. "
                f"The expert-parallel split covers only the config's count, so the extra experts "
                f"would be dropped in silence. Load this checkpoint with its own config.json."
            )
        idx = [slice(None)] * len(shape)
        idx[plan.shard_dim] = slice(plan.shard_start, plan.shard_end)
        return s[tuple(idx)]

    def _read(self, disk_key: str, plan: WeightPlan) -> torch.Tensor:
        return self._read_with_handle(disk_key, plan, self._handle)


def materialize_empty_like(model: nn.Module, key: str, device: str, dtype: torch.dtype | None) -> None:
    """Give ``key`` uninitialized storage shaped like its meta tensor. A float parameter takes the run's dtype; a
    buffer keeps its own, since integer indices would be corrupted and a float one may be fp32 by design."""
    owner, attr = _resolve_owner(model, key)
    old = getattr(owner, attr)
    follows_run_dtype = dtype is not None and old.is_floating_point() and isinstance(old, nn.Parameter)
    target_dtype = dtype if follows_run_dtype else old.dtype
    assign_tensor_to_model(model, key, torch.empty_like(old, device=device, dtype=target_dtype))


def stranded_on_meta(model: nn.Module, context: str) -> str | None:
    """Why a parameter or buffer of a loaded ``model`` is still on meta, or ``None``. Equal layer shapes hide one until
    the first forward, and allocating it would train uninitialized memory."""
    stranded = sorted(name for name, tensor in model.state_dict().items() if tensor is not None and tensor.is_meta)
    if not stranded:
        return None
    return (
        f"{context}: {len(stranded)} parameter(s)/buffer(s) were never materialized and remain on the meta device, "
        f"so they would train as garbage or fail at the first forward. First few: {stranded[:KEY_PREVIEW_COUNT]}."
    )


def _nearest_init_weights(model: nn.Module, owner: str) -> Callable[[nn.Module], None]:
    """The ``_init_weights`` of the closest ``PreTrainedModel`` at or above ``owner``, as ``from_pretrained`` dispatches
    them: a composite's own knows nothing of a parameter its tower declares and leaves it uninitialized."""
    init_weights, module = model._init_weights, model
    for name in owner.split(".") if owner else ():
        module = getattr(module, name)
        if isinstance(module, PreTrainedModel):
            init_weights = module._init_weights
    return init_weights


def init_checkpoint_absent_modules(
    model: nn.Module,
    planned: set[str],
    device: str,
    context: str,
    *,
    dtype: torch.dtype | None = None,
) -> list[str]:
    """Random-init live tensors the checkpoint lacks, identically on every rank; returns their keys. A partially absent
    module raises, as ``_init_weights`` writes all its parameters; an absence in the backbone raises through the
    coverage gate."""
    # keep_vars, so a tied tensor is one object under both names: the post-load tie_weights() restores the
    # shadow, and drawing it here would allocate a second vocab-sized tensor only to discard it.
    state = model.state_dict(keep_vars=True)
    planned_tensors = {id(state[key]) for key in planned if key in state}
    absent = sorted(key for key, value in state.items() if key not in planned and id(value) not in planned_tensors)
    if not absent:
        return []

    by_owner: dict[str, set[str]] = defaultdict(set)
    for key in absent:
        by_owner[key.rpartition(".")[0]].add(key)

    # Partial absence first: every partially absent module is also an unexpected one, so the coverage gate
    # would otherwise mask the more specific diagnosis.
    for owner, keys in sorted(by_owner.items()):
        owned = {f"{owner}.{name}" if owner else name for name in model.get_submodule(owner).state_dict()}
        if owned - set(absent):
            raise RuntimeError(
                f"{context}: module {owner!r} is only PARTIALLY absent from the checkpoint "
                f"({len(keys)} of {len(owned)} tensors missing), so initializing it would overwrite "
                f"the tensors that did load, and skipping it would leave the rest on the meta "
                f"device. Missing: {sorted(keys)[:KEY_PREVIEW_COUNT]}."
            )

    verify_checkpoint_coverage(model, absent, source=context)

    if not callable(getattr(model, "_init_weights", None)):
        raise RuntimeError(
            f"{context}: {len(absent)} live tensor(s) are absent from the checkpoint and "
            f"{type(model).__name__} exposes no _init_weights to initialize them the way "
            f"from_pretrained would. First few: {absent[:KEY_PREVIEW_COUNT]}."
        )

    for owner, keys in sorted(by_owner.items()):
        module = model.get_submodule(owner)
        for key in sorted(keys):
            materialize_empty_like(model, key, device, dtype)
        module.apply(_nearest_init_weights(model, owner))

    logger.info(
        f"{context}: initialized {len(absent)} tensor(s) absent from the checkpoint: {absent[:KEY_PREVIEW_COUNT]}"
    )
    return absent


def planned_device_bytes(
    model: nn.Module,
    plans: list[WeightPlan],
    dtype: torch.dtype | None,
    keep_fp32: frozenset[str],
    fused: Iterable[tuple[str, int]] = (),
) -> int:
    """Bytes the load leaves on the device at the dtypes :meth:`SafetensorsWeightLoader.load_into_model` assigns: each
    plan's tensor (this rank's slice of an expert-sharded one) and each ``fused`` ``(model key, experts)`` tensor the
    per-expert fuser stacks on its first axis; a float parameter at ``dtype`` or fp32 as a ``keep_fp32`` master, a
    pinned float buffer at fp32, anything else at its meta dtype. Not counted: heads initialized for keys the
    checkpoint lacks, storage a pipeline stage drops, transient read copies and memory already on the device."""
    pinned = fp32_pinned_names(model, include_buffers=True)
    extents = [
        (
            plan.model_key,
            plan.shard_dim,
            plan.shard_end - plan.shard_start if plan.action == WeightAction.EXPERT_SHARD else None,
        )
        for plan in plans
        if plan.action != WeightAction.IGNORE
    ]
    extents += [(key, 0, experts) for key, experts in fused]
    total = 0
    for key, dim, rows in extents:
        target = _target_tensor(model, key)
        if not isinstance(target, torch.Tensor):
            continue
        elements = target.numel() if rows is None else target.numel() // target.shape[dim] * rows
        if target.is_floating_point() and isinstance(target, nn.Parameter) and dtype is not None:
            itemsize = torch.float32.itemsize if key in keep_fp32 else dtype.itemsize
        elif target.is_floating_point() and key in pinned:
            itemsize = torch.float32.itemsize
        else:
            itemsize = target.element_size()
        total += elements * itemsize
    return total


def reject_oversized_load(
    model: nn.Module,
    plans: list[WeightPlan],
    *,
    fused: Iterable[tuple[str, int]] = (),
    dtype: torch.dtype | None,
    keep_fp32: frozenset[str],
    device: str,
) -> None:
    """Refuse a load whose :func:`planned_device_bytes` outgrow the total memory of ``device`` (checked on CUDA only):
    each tensor sits there until the FSDP2 wrap shards the non-expert ones, so the stream could only run out of memory
    after reading most of this rank's share."""
    device_bytes = device_total_bytes(device)
    if device_bytes is None:
        return
    planned = planned_device_bytes(model, plans, dtype, keep_fp32, fused)
    if planned > device_bytes:
        raise ValueError(
            f"This rank's share of the checkpoint takes {planned / 2**30:.1f} GiB on its device, whose total memory is "
            f"{device_bytes / 2**30:.1f} GiB: the lazy load keeps every planned tensor on the device until the FSDP2 "
            f"wrap shards the non-expert ones, so it would run out of memory after streaming most of them. Raise "
            f"expert_parallel_size so each rank holds fewer experts (pipeline_parallel_size under pipeline "
            f"parallelism, so each stage holds fewer layers), or train on GPUs with more memory."
        )


def stream_planned_weights(
    model: nn.Module,
    plans: list[WeightPlan],
    planned: set[str],
    *,
    model_path: str,
    weight_map: dict[str, str],
    device: str,
    dtype: torch.dtype | None,
    keep_fp32: frozenset[str],
    run: Callable[[Callable[[], object]], object],
    label: str,
    fp8_block_size: tuple[int, int] | None = None,
    streaming_fp8: bool | None = None,
) -> None:
    """A lazy load's tail: random-init what the checkpoint lacks, then stream ``plans``. Each step goes through
    ``run``, the caller's deferred-failure guard, since both raise rank-locally between its collectives."""
    # Before the stream, with the planned set final: a task head the checkpoint lacks (``score`` on a CausalLM
    # base) is nobody else's to initialize, and the trainer's meta sweep would hand it per-rank garbage.
    run(partial(init_checkpoint_absent_modules, model, planned, device, label, dtype=dtype))
    loader = SafetensorsWeightLoader(
        model_path,
        weight_map,
        device=device,
        fp8_block_size=fp8_block_size,
        streaming_fp8=streaming_fp8,
    )
    run(partial(loader.load_into_model, model, plans, dtype=dtype, keep_fp32=keep_fp32))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
