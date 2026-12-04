"""Fused elementwise and GLU kernels for Muse Glimmer, applied even when `use_liger_kernel: false`.

Replaces the stock unfused PyTorch forwards on CUDA (for non-fp64 inputs) while keeping CPU/fp64 on upstream's
exact implementation:
- `MuseGlimmerTextCenteredRMSNorm`: Triton centered RMSNorm (`offset=1.0`, FP32 variance & weight multiply,
  skipping `dW` allocation/reduction when `weight.requires_grad` is False under LoRA).
- `MuseGlimmerRMSNorm`: PyTorch fused `F.rms_norm` for weightless Q/K/embed norms and weighted final norm.
- `MuseGlimmerTextMLP`: Triton fused SwiGLU (`halo.kernels.fused_glu`), with packed `[gate | up]` GEMM when
  `gate_proj`/`up_proj` are plain `nn.Linear` layers and separate projections under PEFT LoRA.
- `apply_rotary_pos_emb`: Liger's fused rotary kernel when `liger_kernel` is available.

Idempotent; `HALO_MUSE_GLIMMER_KERNELS=0` leaves upstream's classes as they are.
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag

import os
import triton
import triton.language as tl

_CENTERED_RMS_NORM_ENABLED = env_flag("HALO_CENTERED_RMS_NORM", True)
_MAX_FUSED_SIZE = 65536

def centered_rms_norm_enabled() -> bool:
    return _CENTERED_RMS_NORM_ENABLED


def _num_warps_for_block(block_size: int) -> int:
    if block_size <= 2048:
        return 4
    if block_size <= 8192:
        return 8
    if block_size <= 32768:
        return 16
    return 32


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_y,
    eps,
    offset,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x_row = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w_row = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x_row * x_row, axis=0) / n_cols
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)

    y_row = (x_row * rstd) * (offset + w_row)
    tl.store(y_ptr + row * stride_y + cols, y_row, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_bwd_dx_only_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_dy,
    stride_dx,
    offset,
    BLOCK_SIZE: tl.constexpr,
):
    """Fast backward when `weight` is frozen (e.g. LoRA): 1 CTA per row, no `dW` buffer or reduction."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x_row = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dy_row = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    w_row = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)

    x_hat = x_row * rstd
    m = dy_row * (offset + w_row)
    dot = tl.sum(m * x_hat, axis=0) / n_cols
    dx_row = rstd * (m - dot * x_hat)
    tl.store(dx_ptr + row * stride_dx + cols, dx_row, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_bwd_dx_dw_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_dy,
    stride_dx,
    stride_partial_dw,
    offset,
    COMPUTE_DX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Persistent backward computing partial `dW` (and optionally `dX`) across strided rows."""
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    w_row = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale = offset + w_row
    dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    row = pid
    while row < n_rows:
        x_row = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy_row = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)

        x_hat = x_row * rstd
        dw_acc += dy_row * x_hat

        if COMPUTE_DX:
            m = dy_row * scale
            dot = tl.sum(m * x_hat, axis=0) / n_cols
            dx_row = rstd * (m - dot * x_hat)
            tl.store(dx_ptr + row * stride_dx + cols, dx_row, mask=mask)

        row += n_progs

    tl.store(partial_dw_ptr + pid * stride_partial_dw + cols, dw_acc, mask=mask)


class _CenteredRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, offset: float) -> torch.Tensor:
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.contiguous().view(-1, n_cols)
        n_rows = x_2d.shape[0]
        if n_rows == 0:
            ctx.save_for_backward(x_2d, weight, torch.empty((0,), device=x.device, dtype=torch.float32))
            ctx.orig_shape = orig_shape
            ctx.offset = offset
            return torch.empty_like(x)

        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_size = triton.next_power_of_2(n_cols)
        num_warps = _num_warps_for_block(block_size)

        _centered_rms_norm_fwd_kernel[(n_rows,)](
            x_2d,
            weight,
            y_2d,
            rstd,
            n_rows,
            n_cols,
            x_2d.stride(0),
            y_2d.stride(0),
            eps,
            offset,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )

        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.offset = offset
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not need_dx and not need_dw:
            return None, None, None, None

        x_2d, weight, rstd = ctx.saved_tensors
        n_rows, n_cols = x_2d.shape
        if n_rows == 0:
            dx = torch.empty(ctx.orig_shape, device=dy.device, dtype=x_2d.dtype) if need_dx else None
            dw = torch.zeros_like(weight) if need_dw else None
            return dx, dw, None, None

        dy_2d = dy.contiguous().view(n_rows, n_cols)
        block_size = triton.next_power_of_2(n_cols)
        num_warps = _num_warps_for_block(block_size)

        if not need_dw:
            dx_2d = torch.empty_like(x_2d)
            _centered_rms_norm_bwd_dx_only_kernel[(n_rows,)](
                x_2d,
                weight,
                dy_2d,
                rstd,
                dx_2d,
                n_rows,
                n_cols,
                x_2d.stride(0),
                dy_2d.stride(0),
                dx_2d.stride(0),
                ctx.offset,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
            return dx_2d.view(ctx.orig_shape), None, None, None

        sm_count = torch.cuda.get_device_properties(x_2d.device).multi_processor_count
        n_progs = min(n_rows, sm_count * 2)
        partial_dw = torch.empty((n_progs, n_cols), device=x_2d.device, dtype=torch.float32)
        dx_2d = torch.empty_like(x_2d) if need_dx else x_2d

        _centered_rms_norm_bwd_dx_dw_kernel[(n_progs,)](
            x_2d,
            weight,
            dy_2d,
            rstd,
            dx_2d,
            partial_dw,
            n_rows,
            n_cols,
            x_2d.stride(0),
            dy_2d.stride(0),
            dx_2d.stride(0),
            partial_dw.stride(0),
            ctx.offset,
            COMPUTE_DX=need_dx,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )

        dw = partial_dw.sum(dim=0).to(weight.dtype)
        dx = dx_2d.view(ctx.orig_shape) if need_dx else None
        return dx, dw, None, None


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, offset: float = 1.0) -> torch.Tensor:
    """Compute `(x_fp32 * rsqrt(mean(x_fp32^2) + eps) * (offset + weight_fp32)).type_as(x)`."""
    if (
        _CENTERED_RMS_NORM_ENABLED
        and x.is_cuda
        and weight.is_cuda
        and x.dtype != torch.float64
        and weight.dtype != torch.float64
        and x.shape[-1] <= _MAX_FUSED_SIZE
    ):
        return _CenteredRMSNormFn.apply(x, weight, float(eps), float(offset))
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * (offset + weight.float())).type_as(x)

from halo.kernels.fused_glu import can_pack_gate_up, packed_gate_up_linear, resolve_fused_glu_mul
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_kernels"
_GLU_MUL_CACHE_ATTR = "_halo_muse_glimmer_glu_mul"
_UNRESOLVED = object()


def _install_centered_rms_norm() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    stock = cls.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return False
    verify_upstream_parameters(stock, ("self", "x"), "apply_muse_glimmer_patches")

    @functools.wraps(stock)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype != torch.float64:
            return centered_rms_norm(x, self.weight, self.eps, offset=1.0)
        return stock(self, x)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _install_rms_norm() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    stock = cls.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return False
    verify_upstream_parameters(stock, ("self", "hidden_states"), "apply_muse_glimmer_patches")

    @functools.wraps(stock)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and hidden_states.dtype != torch.float64:
            weight = self.weight if getattr(self, "with_scale", True) else None
            shape = (hidden_states.shape[-1],)
            if weight is not None and weight.dtype != hidden_states.dtype:
                return F.rms_norm(hidden_states.float(), shape, weight.float(), self.eps).type_as(hidden_states)
            return F.rms_norm(hidden_states, shape, weight, self.eps)
        return stock(self, hidden_states)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _install_glu_mlp() -> bool:
    cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    stock = cls.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return False
    verify_upstream_parameters(stock, ("self", "x"), "apply_muse_glimmer_patches")

    @functools.wraps(stock)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype != torch.float64:
            glu_mul = getattr(self, _GLU_MUL_CACHE_ATTR, _UNRESOLVED)
            if glu_mul is _UNRESOLVED:
                glu_mul = resolve_fused_glu_mul(getattr(self, "act_fn", None))
                setattr(self, _GLU_MUL_CACHE_ATTR, glu_mul)
            if glu_mul is not None:
                if can_pack_gate_up(self.gate_proj, self.up_proj, glu_mul):
                    gate_up = packed_gate_up_linear(x, self.gate_proj.weight, self.up_proj.weight)
                    return self.down_proj(glu_mul.packed(gate_up))
                return self.down_proj(glu_mul(self.gate_proj(x), self.up_proj(x)))
        return stock(self, x)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)
    return True


def _install_rope() -> bool:
    stock = modeling_muse_glimmer.apply_rotary_pos_emb
    if getattr(stock, _PATCHED_ATTR, False):
        return False
    try:
        from liger_kernel.transformers.rope import liger_rotary_pos_emb  # noqa: PLC0415
    except ImportError:
        return False
    if stock is liger_rotary_pos_emb:
        return False

    @functools.wraps(stock)
    def fused_apply_rotary_pos_emb(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.is_cuda and q.dtype != torch.float64 and unsqueeze_dim == 1:
            return liger_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
        return stock(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    setattr(fused_apply_rotary_pos_emb, _PATCHED_ATTR, True)
    modeling_muse_glimmer.apply_rotary_pos_emb = fused_apply_rotary_pos_emb
    return True


def apply_muse_glimmer_patches() -> None:
    """Install fused CUDA kernels on Muse Glimmer's norm, MLP, and rotary modules. Idempotent."""
    if not env_flag("HALO_MUSE_GLIMMER_KERNELS", True):
        return
    installed: list[str] = []
    if _install_centered_rms_norm():
        installed.append("MuseGlimmerTextCenteredRMSNorm")
    if _install_rms_norm():
        installed.append("MuseGlimmerRMSNorm")
    if _install_glu_mlp():
        installed.append("MuseGlimmerTextMLP")
    if _install_rope():
        installed.append("apply_rotary_pos_emb")
    if installed and is_global_main_process():
        logger.info(f"Patched Muse Glimmer onto fused CUDA kernels: {', '.join(installed)}")
