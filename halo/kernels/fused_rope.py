"""Single-tensor rotary position embedding in one pass: the ``(x * cos) + (rotate_half(x) * sin)`` the
families that rotate one tensor at a time call, as a kernel pair that writes both halves of one head
dimension per program. :func:`single_tensor_rope` wraps a family's own ``apply_rotary_pos_emb``, which stays
the reference every call the fused path declines runs, so the two implementations never duplicate the
arithmetic."""

from __future__ import annotations

import inspect
from collections.abc import Callable

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_FUSED_ROPE=0`` runs the family's own ``apply_rotary_pos_emb`` on CUDA too.
_FUSED_ROPE_ENABLED = env_flag("HALO_FUSED_ROPE", True)

# Columns of the half split per program. A head dimension Halo trains is 64 to 512, so one block usually
# covers a head and the grid's second axis is 1.
_BLOCK_HALF = 256

# The dtypes a rotary plane arrives in: the run dtype, or fp32 where a tower forces it.
_ROPE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _rope_fwd_kernel(x_ptr, cos_ptr, sin_ptr, out_ptr, half, heads, cos_row_stride, BLOCK: tl.constexpr):
    """``out[..., i] = x[..., i] * cos[..., i] - x[..., i + half] * sin[..., i]`` and the same for the upper
    half with ``rotate_half``'s other sign, one program per (row, column block) of the half split."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < half
    x_base = row * (2 * half) + cols
    cos_base = (row // heads) * cos_row_stride + cols
    x_lo = tl.load(x_ptr + x_base, mask=mask)
    x_hi = tl.load(x_ptr + x_base + half, mask=mask)
    cos_lo = tl.load(cos_ptr + cos_base, mask=mask)
    cos_hi = tl.load(cos_ptr + cos_base + half, mask=mask)
    sin_lo = tl.load(sin_ptr + cos_base, mask=mask)
    sin_hi = tl.load(sin_ptr + cos_base + half, mask=mask)
    tl.store(out_ptr + x_base, x_lo * cos_lo - x_hi * sin_lo, mask=mask)
    tl.store(out_ptr + x_base + half, x_hi * cos_hi + x_lo * sin_hi, mask=mask)


@triton.jit
def _rope_bwd_kernel(grad_ptr, cos_ptr, sin_ptr, out_ptr, half, heads, cos_row_stride, BLOCK: tl.constexpr):
    """The adjoint of :func:`_rope_fwd_kernel`: ``dx_lo = g_lo * cos_lo + g_hi * sin_hi`` and
    ``dx_hi = g_hi * cos_hi - g_lo * sin_lo``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < half
    g_base = row * (2 * half) + cols
    cos_base = (row // heads) * cos_row_stride + cols
    g_lo = tl.load(grad_ptr + g_base, mask=mask)
    g_hi = tl.load(grad_ptr + g_base + half, mask=mask)
    cos_lo = tl.load(cos_ptr + cos_base, mask=mask)
    cos_hi = tl.load(cos_ptr + cos_base + half, mask=mask)
    sin_lo = tl.load(sin_ptr + cos_base, mask=mask)
    sin_hi = tl.load(sin_ptr + cos_base + half, mask=mask)
    tl.store(out_ptr + g_base, g_lo * cos_lo + g_hi * sin_hi, mask=mask)
    tl.store(out_ptr + g_base + half, g_hi * cos_hi - g_lo * sin_lo, mask=mask)


def _grid(x: torch.Tensor) -> tuple[int, int]:
    half = x.shape[-1] // 2
    return (x.numel() // x.shape[-1], triton.cdiv(half, _BLOCK_HALF))


def launch_rope_forward(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, heads: int) -> torch.Tensor:
    """One launch over ``x``'s rows. ``cos`` and ``sin`` are ``[rows // heads, head_dim]``, each broadcast over
    the head axis; the launch runs wherever Triton does, so the interpreter serves it off CUDA."""
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _rope_fwd_kernel[_grid(x)](x, cos, sin, out, x.shape[-1] // 2, heads, cos.shape[-1], BLOCK=_BLOCK_HALF)
    return out


def launch_rope_backward(grad: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, heads: int) -> torch.Tensor:
    """The adjoint of :func:`launch_rope_forward`, one launch over ``grad``'s rows."""
    out = torch.empty_like(grad, memory_format=torch.contiguous_format)
    _rope_bwd_kernel[_grid(grad)](grad, cos, sin, out, grad.shape[-1] // 2, heads, cos.shape[-1], BLOCK=_BLOCK_HALF)
    return out


class _FusedRoPE(torch.autograd.Function):
    """``cos`` and ``sin`` take no gradient: they are built from the rotary module's buffers under
    ``torch.no_grad``, so the adjoint is a pass over ``grad`` alone."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, heads: int):
        ctx.save_for_backward(cos, sin)
        ctx.heads = heads
        return launch_rope_forward(x, cos, sin, heads)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        cos, sin = ctx.saved_tensors
        grad = grad_output.contiguous()
        return launch_rope_backward(grad, cos, sin, ctx.heads), None, None, None


def rope_decline_reason(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> str | None:
    """Why the fused kernel cannot serve this call, or None when it can. A reason means the caller must run the
    family's own implementation, so the check is the fast path's whole gate and is reported rather than hidden.
    The structural rejections come before the device one, which is what lets a CPU test reach them."""
    if not _FUSED_ROPE_ENABLED:
        return "HALO_FUSED_ROPE=0"
    if x.dtype not in _ROPE_DTYPES:
        return f"dtype {x.dtype}"
    if cos.dtype != x.dtype or sin.dtype != x.dtype:
        return f"cos/sin dtype {cos.dtype}/{sin.dtype} against x {x.dtype}"
    if not isinstance(unsqueeze_dim, int) or x.dim() < 3 or unsqueeze_dim != x.dim() - 2:
        # The head axis must be the one cos is unsqueezed against and the last but one, which is what makes a
        # flat row index divide down onto the cos row.
        return f"unsqueeze_dim {unsqueeze_dim} on a {x.dim()}-d tensor"
    if x.shape[-1] % 2:
        return f"odd head dimension {x.shape[-1]}"
    # cos is the run's [.., head_dim] plane: x without its head axis.
    if cos.shape != x.shape[:-2] + x.shape[-1:] or sin.shape != cos.shape:
        return f"cos/sin shape {tuple(cos.shape)} against x {tuple(x.shape)}"
    if not (x.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()):
        return "non-contiguous operand"
    if x.device.type != "cuda":
        return f"device {x.device.type}"
    return None


def fused_rope_apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> torch.Tensor:
    """The fused embedding, refusing a call :func:`rope_decline_reason` rejects rather than returning a plane
    the reference would not."""
    reason = rope_decline_reason(x, cos, sin, unsqueeze_dim)
    if reason is not None:
        raise ValueError(f"fused rotary cannot serve this call: {reason}")
    return _FusedRoPE.apply(x, cos, sin, x.shape[-2])


# The three parameters a single-tensor ``apply_rotary_pos_emb`` names; Liger's two-tensor kernel names
# ``q``/``k``/``position_ids`` and would take ``cos`` for its key, so the wrapper is built only on a match.
_SINGLE_TENSOR_PARAMETERS = ("x", "cos", "sin")


def wraps_single_tensor_rope(reference: Callable) -> bool:
    """Whether ``reference`` reads one tensor at a time, by the names of its leading parameters."""
    try:
        names = tuple(inspect.signature(reference).parameters)
    except (TypeError, ValueError):
        return False
    return names[: len(_SINGLE_TENSOR_PARAMETERS)] == _SINGLE_TENSOR_PARAMETERS


def single_tensor_rope(reference: Callable) -> Callable:
    """A drop-in ``apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1)`` that runs the fused kernel and hands
    anything it declines to ``reference``, the family's own implementation, unchanged."""
    if not wraps_single_tensor_rope(reference):
        raise TypeError(
            f"{getattr(reference, '__qualname__', reference)!r} is not a single-tensor apply_rotary_pos_emb: "
            f"its leading parameters are not {_SINGLE_TENSOR_PARAMETERS}. Another applier has already claimed "
            f"the family's rotary role; drop the role from the spec instead of stacking two swaps."
        )

    def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
        if rope_decline_reason(x, cos, sin, unsqueeze_dim) is None:
            return _FusedRoPE.apply(x, cos, sin, x.shape[-2])
        return reference(x, cos, sin, unsqueeze_dim)

    apply_rotary_pos_emb.__doc__ = reference.__doc__
    apply_rotary_pos_emb.__qualname__ = getattr(reference, "__qualname__", "apply_rotary_pos_emb")
    return apply_rotary_pos_emb
