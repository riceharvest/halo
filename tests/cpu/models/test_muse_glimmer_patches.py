"""Unit tests for Muse Glimmer's fused CUDA kernels (`halo.kernels.centered_rms_norm` and
`halo.models.families.muse_glimmer.apply_muse_glimmer_patches`)."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.kernels.centered_rms_norm import centered_rms_norm
from halo.models.families.muse_glimmer import _PATCHED_ATTR, apply_muse_glimmer_patches


def _tiny_text_config() -> MuseGlimmerTextConfig:
    return MuseGlimmerTextConfig(
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0],
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        hidden_activation="silu",
        _attn_implementation="sdpa",
    )


def _reference_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, offset: float = 1.0) -> torch.Tensor:
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * (offset + weight.float())).type_as(x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_requires_grad", [True, False])
def test_centered_rms_norm_cpu_parity(dtype: torch.dtype, weight_requires_grad: bool) -> None:
    torch.manual_seed(0)
    x_ref = torch.randn(2, 16, 128, dtype=dtype, requires_grad=True)
    w_ref = (torch.randn(128, dtype=dtype) * 0.1).requires_grad_(weight_requires_grad)
    x_test = x_ref.detach().clone().requires_grad_(True)
    w_test = w_ref.detach().clone().requires_grad_(weight_requires_grad)

    y_ref = _reference_centered_rms_norm(x_ref, w_ref, eps=1e-5, offset=1.0)
    y_test = centered_rms_norm(x_test, w_test, eps=1e-5, offset=1.0)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_test.backward(dy)

    assert torch.equal(y_ref, y_test)
    assert torch.equal(x_ref.grad, x_test.grad)
    if weight_requires_grad:
        assert torch.equal(w_ref.grad, w_test.grad)
    else:
        assert w_test.grad is None


def test_apply_muse_glimmer_patches_is_idempotent() -> None:
    apply_muse_glimmer_patches()
    first_centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
    first_rms = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
    first_mlp = modeling_muse_glimmer.MuseGlimmerTextMLP.forward

    assert getattr(first_centered, _PATCHED_ATTR, False)
    assert getattr(first_rms, _PATCHED_ATTR, False)
    assert getattr(first_mlp, _PATCHED_ATTR, False)

    apply_muse_glimmer_patches()
    assert modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward is first_centered
    assert modeling_muse_glimmer.MuseGlimmerRMSNorm.forward is first_rms
    assert modeling_muse_glimmer.MuseGlimmerTextMLP.forward is first_mlp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_requires_grad", [True, False])
def test_centered_rms_norm_cuda_parity(dtype: torch.dtype, weight_requires_grad: bool) -> None:
    torch.manual_seed(1)
    x_ref = torch.randn(2, 64, 6656, device="cuda", dtype=dtype, requires_grad=True)
    w_ref = (torch.randn(6656, device="cuda", dtype=dtype) * 0.1).requires_grad_(weight_requires_grad)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    w_tri = w_ref.detach().clone().requires_grad_(weight_requires_grad)

    y_ref = _reference_centered_rms_norm(x_ref, w_ref, eps=1e-5, offset=1.0)
    y_tri = centered_rms_norm(x_tri, w_tri, eps=1e-5, offset=1.0)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_tri.backward(dy)

    atol_fwd = 2e-6 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y_tri, y_ref, atol=atol_fwd, rtol=rtol)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=2e-5 if dtype == torch.float32 else 5e-2, rtol=rtol)
    if weight_requires_grad:
        torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=5e-4 if dtype == torch.float32 else 5e-2, rtol=rtol)
    else:
        assert w_tri.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_centered_rms_norm_cuda_empty_rows() -> None:
    x = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.zeros(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = centered_rms_norm(x, w, eps=1e-5, offset=1.0)
    assert y.shape == x.shape and y.dtype == x.dtype
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    assert w.grad is not None and torch.equal(w.grad, torch.zeros_like(w))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_muse_glimmer_mlp_fused_with_wrapped_lora_like_projections() -> None:
    """Verify fused SwiGLU still runs when gate_proj/up_proj are wrapped (not plain nn.Linear), matching PEFT LoRA."""

    class _LoraLikeLinear(nn.Module):
        def __init__(self, base: nn.Linear) -> None:
            super().__init__()
            self.base = base
            self.lora_a = nn.Linear(base.in_features, 8, bias=False, device=base.weight.device, dtype=base.weight.dtype)
            self.lora_b = nn.Linear(8, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + self.lora_b(self.lora_a(x))

    apply_muse_glimmer_patches()
    cfg = _tiny_text_config()
    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP(cfg).to(device="cuda", dtype=torch.bfloat16)
    mlp.gate_proj = _LoraLikeLinear(mlp.gate_proj)
    mlp.up_proj = _LoraLikeLinear(mlp.up_proj)
    mlp_ref = copy.deepcopy(mlp)

    x1 = torch.randn(1, 32, cfg.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y_fused = mlp(x1)
    y_eager = mlp_ref.down_proj(mlp_ref.act_fn(mlp_ref.gate_proj(x2)) * mlp_ref.up_proj(x2))
    dy = torch.randn_like(y_fused)
    y_fused.backward(dy)
    y_eager.backward(dy)

    torch.testing.assert_close(y_fused, y_eager, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x1.grad, x2.grad, atol=5e-2, rtol=2e-2)
