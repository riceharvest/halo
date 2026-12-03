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
from halo.kernels.centered_rms_norm import centered_rms_norm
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
