"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size over the near band of a
full-attention layer's mask and not at all over its far region, the regions' and the sinks' softmaxes merged in fp32,
and causality, the sliding window, padding and packed documents in one block mask per batch per forward. A far region
runs FlashAttention-4 both ways (:class:`_FarFA4WithLSEGrad`); a KV-cache decode step runs the eager attention."""

from __future__ import annotations

import functools
import importlib.util
import logging
import os
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env


def inkling_far_backend() -> str:
    raw = (os.environ.get("HALO_INKLING_FAR_BACKEND") or "").strip().lower() or "auto"
    return raw if raw in ("auto", "flash", "triton") else "auto"


logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
# Set the same way: whether this batch's far regions are the causal triangle the FlashAttention-4 backward runs.
_FAR_TRIANGLE_ATTR = "_inkling2_relative_flex_far_triangle"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Layers whose sliding window caps the mask to one band (never split into near + far regions).
_SLIDING_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# FlexAttention's CuTe DSL FlashAttention-4 template, for a region whose score_mod is the identity. It reads none of the
# Triton tiles above, so this option travels alone.
_FA4_KERNEL_OPTIONS = {"BACKEND": "FLASH"}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so a shorter sequence is padded to this length and every batch row goes in one
# batched FlexAttention call.
_MIN_ROW_LENGTH = _TILE + 1

# Full-attention layers split their causal mask at ``max(_FAR_BAND, rel_extent)``: the near band keeps ``score_mod``
# (relative logits), while the far region runs ``score_mod=None`` (no bias gathers or backward atomic_adds).
_FAR_BAND = 1024

# Every call has one shape family per attention signature (heads, widths, relative extent, scaling, batch-1 vs batched,
# and near vs far), compiled at warm-up. Dynamic, so each micro-batch's length and batch>=2 reuse the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# FlexAttention's CuTe DSL FlashAttention-4 backend refuses SymInt captures in mask_mod, so it uses a static-shape compile.
_compiled_flex_fa4 = torch.compile(flex_attention, dynamic=False)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float
    window: int | None


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _bounds_mask_mod(lower: torch.Tensor, upper: torch.Tensor, valid: torch.Tensor):
    """The one ``mask_mod`` of every call and region: a query reads the keys between its inclusive bounds that any
    query may read. Taking the bounds as tensors, neither compiled graph guards on the window, the split boundary or an
    absent padding mask."""

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= upper[b, q_idx]) & (kv_idx >= lower[b, q_idx]) & (valid[b, kv_idx] > 0)

    return mask_mod


def _block_mask(
    lower: torch.Tensor, upper: torch.Tensor, valid: torch.Tensor, *, block_size: int = _TILE
) -> BlockMask:
    """``lower``, ``upper`` and ``valid`` are int32 ``[batch, seq]``: the inclusive key bounds of every query and the
    keys any query may read."""
    batch, length = lower.shape

    with torch.no_grad(), torch.autocast(lower.device.type, enabled=False):
        return _compiled_block_mask(
            _bounds_mask_mod(lower, upper, valid),
            B=batch,
            H=None,
            Q_LEN=length,
            KV_LEN=length,
            device=lower.device,
            BLOCK_SIZE=block_size,
        )


def _row_block_masks(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    band: int | None = None,
) -> list[BlockMask]:
    """One batched block mask per region (unsplit, or near + far for full-attention layers with ``length > band``),
    over ``max(length, _MIN_ROW_LENGTH)`` tokens and every batch row at once."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    split = band if band is not None and length > band else None
    key = (window, split, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    index = torch.arange(length, device=position_ids.device, dtype=torch.int32).expand(batch, -1).contiguous()
    first = _first_keys(position_ids, window, batch, length)
    bounds = [(first, index)]
    if split is not None:
        bounds = [(torch.maximum(first, index - (split - 1)), index), (first, index - split)]
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=torch.int32).expand(batch, -1)
        bounds = [(torch.cat([lower, tail], dim=-1), torch.cat([upper, tail], dim=-1)) for lower, upper in bounds]
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    far_block_size = 256 if _far_region_on_fa4(first.device) else _TILE
    block_masks = [
        _block_mask(lower, upper, valid, block_size=far_block_size if i == 1 else _TILE)
        for i, (lower, upper) in enumerate(bounds)
    ]
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[batch, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def _region_bias(position_bias: torch.Tensor, near: bool, records_grad: bool) -> torch.Tensor | None:
    """The relative logits a region's ``score_mod`` reads: the near band's, joined to the graph as a detached leaf when
    a frozen projection produced it, and ``None`` for the far region, whose ``score_mod`` is the identity. Nothing reads
    the far copy, and a captured buffer that requires grad is what FlexAttention's FlashAttention-4 template refuses."""
    if not near:
        return None
    if not records_grad or position_bias.requires_grad:
        return position_bias
    return position_bias.detach().requires_grad_()


@functools.lru_cache(maxsize=1)
def _fa4_available() -> bool:
    """``flash_attn.cute`` importable: PyTorch's own gate on the CuTe DSL template. Cached, so the probe runs once, at
    the load-time warm-up that compiles whatever this decides."""
    ensure_fa4_kernel_cache_env()
    try:
        return importlib.util.find_spec("flash_attn.cute") is not None
    except ImportError:
        return False


@functools.lru_cache(maxsize=1)
def _fa3_available() -> bool:
    """``flash_attn_interface`` (Hopper FlashAttention-3) importable."""
    try:
        return importlib.util.find_spec("flash_attn_interface") is not None
    except ImportError:
        return False


def _far_region_on_fa3(device: torch.device) -> bool:
    return (
        inkling_far_backend() != "triton"
        and device.type == "cuda"
        and is_hopper_gpu()
        and _fa3_available()
        and not torch.are_deterministic_algorithms_enabled()
    )


def _far_region_on_fa4(device: torch.device) -> bool:
    pinned = inkling_far_backend()
    if pinned == "triton":
        return False
    unmet = [
        msg
        for cond, msg in (
            (device.type != "cuda", f"device={device.type}"),
            (not is_blackwell_gpu(), "not Blackwell"),
            (not _fa4_available(), "no flash_attn.cute"),
            (torch.are_deterministic_algorithms_enabled(), "deterministic_algorithms"),
        )
        if cond
    ]
    if pinned == "flash" and unmet:
        raise ValueError(f"HALO_INKLING_FAR_BACKEND=flash unavailable: {'; '.join(unmet)}")
    return not unmet


def _far_region_is_one_triangle(position_ids: torch.Tensor, padding_mask: torch.Tensor | None, length: int) -> bool:
    cached = getattr(position_ids, _FAR_TRIANGLE_ATTR, None)
    if cached is not None and cached[0] is padding_mask:
        return cached[1]
    unpadded = padding_mask is None or bool(padding_mask.bool().all())
    value = unpadded and bool((position_ids == torch.arange(length, device=position_ids.device)).all())
    setattr(position_ids, _FAR_TRIANGLE_ATTR, (padding_mask, value))
    return value


def _region_kernel_options(
    device: torch.device, dtype: torch.dtype, identity_score_mod: bool, records_grad: bool
) -> dict | None:
    if dtype == torch.float32:
        return None
    if identity_score_mod and not records_grad and _far_region_on_fa4(device):
        return _FA4_KERNEL_OPTIONS
    return None if (device.type == "cuda" and is_hopper_gpu()) else _KERNEL_OPTIONS


class _FarFA4WithLSEGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, scale: float, block_mask: BlockMask, shift: int):
        with torch.no_grad():
            if query.device.type == "cuda":
                out, lse = _fa4_attention_forward(query, key, value, scale, shift)
            else:
                out, aux = _compiled_flex_fa4(
                    query,
                    key,
                    value,
                    score_mod=None,
                    block_mask=block_mask,
                    scale=scale,
                    enable_gqa=key.shape[1] != query.shape[1],
                    return_aux=AuxRequest(lse=True),
                    kernel_options=_FA4_KERNEL_OPTIONS,
                )
                out, lse = out.contiguous(), aux.lse.contiguous()
        ctx.save_for_backward(query, key, value, out, lse)
        ctx.scale, ctx.shift = scale, shift
        return out, lse

    @staticmethod
    def backward(ctx, dout: torch.Tensor, dlse: torch.Tensor) -> tuple:
        query, key, value, out, lse = ctx.saved_tensors
        dq, dk, dv = _fa4_attention_backward(query, key, value, out, lse, dout, dlse, ctx.scale, ctx.shift)
        return dq, dk, dv, None, None, None


def _fa4_attention_forward(query, key, value, scale: float, shift: int) -> tuple[torch.Tensor, torch.Tensor]:
    interface = importlib.import_module("flash_attn.cute.interface")
    kept = key.shape[2] - shift
    out_far, lse_far, *_ = interface._flash_attn_fwd(
        query[:, :, shift:].transpose(1, 2).contiguous(),
        key[:, :, :kept].transpose(1, 2).contiguous(),
        value[:, :, :kept].transpose(1, 2).contiguous(),
        softmax_scale=scale,
        causal=True,
        return_lse=True,
    )
    return (
        torch.nn.functional.pad(out_far.transpose(1, 2), (0, 0, shift, 0)).contiguous(),
        torch.nn.functional.pad(lse_far, (shift, 0), value=float("-inf")).contiguous(),
    )


def _fa4_attention_backward(query, key, value, out, lse, dout, dlse, scale: float, shift: int):
    interface = importlib.import_module("flash_attn.cute.interface")
    kept = key.shape[2] - shift
    dq, dk, dv = interface._flash_attn_bwd(
        query[:, :, shift:].transpose(1, 2).contiguous(),
        key[:, :, :kept].transpose(1, 2).contiguous(),
        value[:, :, :kept].transpose(1, 2).contiguous(),
        out[:, :, shift:].transpose(1, 2).contiguous(),
        dout[:, :, shift:].transpose(1, 2).contiguous(),
        lse[:, :, shift:].contiguous(),
        scale,
        causal=True,
        dlse=dlse[:, :, shift:].contiguous(),
    )
    return (
        torch.nn.functional.pad(dq.transpose(1, 2), (0, 0, shift, 0)),
        torch.nn.functional.pad(dk.transpose(1, 2), (0, 0, 0, key.shape[2] - kept)),
        torch.nn.functional.pad(dv.transpose(1, 2), (0, 0, 0, value.shape[2] - kept)),
    )


class _FarFA3WithLSEGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, scale: float, shift: int):
        fa3 = importlib.import_module("flash_attn_interface")
        kept = key.shape[2] - shift
        q_far = query[:, :, shift:].transpose(1, 2).contiguous()
        k_far = key[:, :, :kept].transpose(1, 2).contiguous()
        v_far = value[:, :, :kept].transpose(1, 2).contiguous()
        out_far, lse_far, *_ = fa3._flash_attn_forward(
            q_far,
            k_far,
            v_far,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            scale,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            attention_chunk=0,
            softcap=0.0,
            num_splits=1,
            pack_gqa=None,
            sm_margin=0,
        )
        out = torch.nn.functional.pad(out_far.transpose(1, 2), (0, 0, shift, 0)).contiguous()
        lse = torch.nn.functional.pad(lse_far, (shift, 0), value=float("-inf")).contiguous()
        ctx.save_for_backward(q_far, k_far, v_far, out_far, lse_far)
        ctx.scale, ctx.shift, ctx.kv_len = scale, shift, key.shape[2]
        return out, lse

    @staticmethod
    def backward(ctx, dout: torch.Tensor, dlse: torch.Tensor) -> tuple:
        fa3 = importlib.import_module("flash_attn_interface")
        q_far, k_far, v_far, out_far, lse_far = ctx.saved_tensors
        shift = ctx.shift
        dout_far = dout[:, :, shift:].transpose(1, 2).contiguous()
        dlse_far = dlse[:, :, shift:].transpose(1, 2).float()
        dout_f = dout_far.float()
        dout_sq = (dout_f * dout_f).sum(dim=-1, keepdim=True)
        coef = torch.where(dout_sq > 0, dlse_far.unsqueeze(-1) / dout_sq.clamp_min(1e-30), 0.0)
        out_adj = (out_far.float() - coef * dout_f).to(out_far.dtype).contiguous()
        dq, dk, dv = torch.empty_like(q_far), torch.empty_like(k_far), torch.empty_like(v_far)
        fa3._flash_attn_backward(
            dout_far,
            q_far,
            k_far,
            v_far,
            out_adj,
            lse_far,
            None,
            None,
            None,
            None,
            None,
            None,
            dq,
            dk,
            dv,
            ctx.scale,
            True,
            -1,
            -1,
            0.0,
            False,
            0,
        )
        return (
            torch.nn.functional.pad(dq.transpose(1, 2), (0, 0, shift, 0)),
            torch.nn.functional.pad(dk.transpose(1, 2), (0, 0, 0, ctx.kv_len - k_far.shape[1])),
            torch.nn.functional.pad(dv.transpose(1, 2), (0, 0, 0, ctx.kv_len - v_far.shape[1])),
            None,
            None,
        )


def _merge_region_softmax(
    outputs: list[torch.Tensor], normalizers: list[torch.Tensor], sinks: torch.Tensor
) -> torch.Tensor:
    sink = sinks.squeeze(-1).float()
    if len(outputs) == 1:
        return outputs[0] * torch.sigmoid(normalizers[0] - sink).unsqueeze(-1)
    centre = sink
    for lse in normalizers:
        centre = torch.maximum(centre, lse)
    centre = torch.where(torch.isfinite(centre), centre, torch.zeros_like(centre))
    weights = [torch.exp(lse - centre) for lse in normalizers]
    out = weights[0].unsqueeze(-1) * outputs[0]
    total = torch.exp(sink - centre) + weights[0]
    for weight, region in zip(weights[1:], outputs[1:], strict=True):
        out = out + weight.unsqueeze(-1) * region
        total = total + weight
    return out / total.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1)


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} requires both position_bias and sinks.")
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} expected position_bias {(batch, query.shape[1], length, extent)}, got {tuple(position_bias.shape)}"
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got {tuple(attention_mask.shape)}.")
    band = None if sliding_window is not None else max(_FAR_BAND, extent)
    block_masks = _row_block_masks(position_ids, attention_mask, sliding_window, batch, length, band)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    outputs, normalizers = [], []
    fa4_far = query.dtype != torch.float32 and _far_region_on_fa4(query.device)
    fa3_far = not fa4_far and query.dtype != torch.float32 and _far_region_on_fa3(query.device)
    far_shift = band if (fa4_far or fa3_far) else None
    if (
        (fa4_far or fa3_far)
        and not _far_region_is_one_triangle(position_ids, attention_mask, length)
        and (records_grad or fa3_far)
    ):
        far_shift = None
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        for region, block_mask in enumerate(block_masks):
            bias = _region_bias(position_bias, region == 0, records_grad)
            score_mod = _relative_score_mod(bias) if bias is not None else None
            if score_mod is None and fa4_far and records_grad and far_shift is not None:
                out, lse = _FarFA4WithLSEGrad.apply(query, key, value, scaling, block_mask, far_shift)
            elif score_mod is None and fa3_far and far_shift is not None:
                out, lse = _FarFA3WithLSEGrad.apply(query, key, value, scaling, far_shift)
            else:
                opts = _region_kernel_options(query.device, query.dtype, score_mod is None, records_grad)
                flex_fn = _compiled_flex_fa4 if opts is _FA4_KERNEL_OPTIONS else _compiled_flex
                out, aux = flex_fn(
                    query,
                    key,
                    value,
                    score_mod=score_mod,
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=key.shape[1] != query.shape[1],
                    return_aux=AuxRequest(lse=True),
                    kernel_options=opts,
                )
                lse = aux.lse
            out_f, lse_f = out[:, :, :length].float(), lse[:, :, :length].float()
            if len(block_masks) > 1:
                out_f = out_f.masked_fill(torch.isneginf(lse_f).unsqueeze(-1), 0.0)
            outputs.append(out_f)
            normalizers.append(lse_f)
    return _merge_region_softmax(outputs, normalizers, sinks).to(query.dtype).transpose(1, 2).contiguous(), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _layer_window(module: torch.nn.Module) -> int | None:
    if not isinstance(module, _SLIDING_CLASSES):
        return None
    window = getattr(module, "sliding_window", None) or getattr(module.config, "sliding_window", None)
    return window or module.rel_extent


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
            _layer_window(module),
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the block-mask graph and, per attention signature of the model, the training and forward-only graphs
    for both batch=1 and batched (B>=2) shapes plus the padded short-sequence path, so no rank compiles mid-run. A
    training graphs warms twice: over a packed row, whose far region keeps the Triton tiles, and over one document,
    whose far region runs FlashAttention-4's backward through :class:`_FarFA4WithLSEGrad`."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        lengths = {2 * span + 3, _TILE // 2}
        if 2 * span + 3 <= max(_FAR_BAND, call.extent):
            lengths.add(max(_FAR_BAND, call.extent) + _TILE + 1)
        for length in sorted(lengths):
            head = min(span, length)
            for documents in ((head, length - head), (length,)):
                # A fresh tensor per document layout: the block masks and the triangle test are cached on it.
                position_ids = torch.cat([torch.arange(n) for n in documents]).to(device).unsqueeze(0)
                # The packed row warms both graphs. One document — the layout whose far region runs FlashAttention-4's
                # backward — warms the training graph alone: its forward-only call is the packed one's graph again.
                for batch in (1, 2):
                    for records_grad in (True, False) if len(documents) > 1 else (True,):

                        def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                            return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                        out, _ = inkling2_relative_flex_attention(
                            None,
                            zeros(batch, call.heads, length, call.head_dim),
                            zeros(batch, call.kv_heads, length, call.head_dim),
                            zeros(batch, call.kv_heads, length, call.head_dim),
                            None,
                            call.scaling,
                            sliding_window=call.window,
                            # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                            position_bias=zeros(batch, length, call.heads, call.extent).transpose(1, 2),
                            sinks=zeros(batch, call.heads, length, 1),
                            position_ids=position_ids,
                        )
                        if records_grad:
                            out.sum().backward()
    far = "FlashAttention-4" if _far_region_on_fa4(device) else "Triton"
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        f"forward-only); the far region runs {far}, and its backward {far} on a one-document row and Triton on a "
        "packed one"
    )
