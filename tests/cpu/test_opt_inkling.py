#!/usr/bin/env python
"""Parity and gradient checks for ``halo/kernels/inkling2_fused.py``."""

import math

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.inkling2_fused import (
    fused_block_attn_residual,
    fused_block_attn_residual_pair,
    fused_dual_rms_norm_cat,
    fused_dynamic_short_conv,
    fused_message_gate_mix,
    fused_sigmoid_topk_router,
    fused_static_short_conv,
)


def _eager_unweighted_rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_dual_rms_norm_cat_matches_eager_and_gradients(out_dtype):
    torch.manual_seed(0)
    h = torch.randn(2, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    m = torch.randn(2, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    h2, m2 = h.detach().clone().requires_grad_(True), m.detach().clone().requires_grad_(True)
    eps = 1e-6
    ref = torch.cat([_eager_unweighted_rms(h.float(), eps), _eager_unweighted_rms(m.float(), eps)], dim=-1).to(
        out_dtype
    )
    out = fused_dual_rms_norm_cat(h2, m2, eps, out_dtype)
    assert out.dtype == out_dtype
    torch.testing.assert_close(out, ref, atol=1e-2 if out_dtype == torch.bfloat16 else 1e-5, rtol=1e-2)
    upstream = torch.randn_like(out)
    ref.backward(upstream)
    out.backward(upstream)
    torch.testing.assert_close(h2.grad, h.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(m2.grad, m.grad, atol=2e-2, rtol=2e-2)


def test_message_gate_mix_matches_eager_and_gradients():
    torch.manual_seed(1)
    h = torch.randn(2, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    msg = torch.randn(2, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    fl = torch.randn(2, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    ml = torch.randn(2, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    clones = [t.detach().clone().requires_grad_(True) for t in (h, msg, fl, ml)]
    ref = (1 - torch.tanh(fl.float())) * h.float() + torch.tanh(ml.float()) * msg.float()
    out = fused_message_gate_mix(*clones)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)
    upstream = torch.randn_like(out)
    ref.backward(upstream)
    out.backward(upstream)
    for orig, clone in zip((h, msg, fl, ml), clones, strict=True):
        torch.testing.assert_close(clone.grad, orig.grad, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_queries", [1, 4])
def test_block_attn_residual_matches_eager_and_gradients(num_queries):
    torch.manual_seed(2)
    stacked = torch.randn(2, 12, 5, 64, dtype=torch.bfloat16, requires_grad=True)
    queries = torch.randn(num_queries, 64, dtype=torch.float32, requires_grad=True)
    s2 = stacked.detach().clone().requires_grad_(True)
    q2 = queries.detach().clone().requires_grad_(True)
    eps = 1e-6
    normed = _eager_unweighted_rms(stacked.float(), eps)
    weights = (normed @ queries.T * (64**-0.5)).softmax(dim=-2)
    ref = weights.transpose(-1, -2) @ normed
    out = fused_block_attn_residual(s2, q2, eps)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    upstream = torch.randn_like(out)
    ref.backward(upstream)
    out.backward(upstream)
    torch.testing.assert_close(s2.grad, stacked.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q2.grad, queries.grad, atol=1e-4, rtol=1e-4)


def _eager_dynamic_short_conv(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    input_dtype = x.dtype
    B, S, H = x.shape
    K = static_weight.shape[0]
    num_heads = dynamic_weights.shape[2]
    dw = dynamic_weights.float().view(B, S, num_heads, 1, K)
    weights = static_weight.float().T.view(num_heads, -1, K) + dw
    if position_ids is not None:
        pos = position_ids.view(-1, S)
        reach = pos[:, :, None] >= torch.arange(K, device=pos.device)
        weights = weights * reach[:, :, None, None, :]
    weights = weights.flip(-1)
    residual = x.float()
    context = residual * conv_mask[:, :, None] if conv_mask is not None else residual
    context = F.pad(context.transpose(1, 2), (K - 1, 0))
    windows = context.unfold(-1, K, 1).transpose(1, 2).reshape(B, S, num_heads, -1, K)
    out = (windows * weights).sum(-1).reshape(B, S, H)
    return ((out + residual) * scale).to(input_dtype)


def _eager_static_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    input_dtype = x.dtype
    B, S, H = x.shape
    K = weight.shape[1]
    residual = x.float()
    context = residual * conv_mask[:, :, None] if conv_mask is not None else residual
    context = F.pad(context.transpose(1, 2), (K - 1, 0))
    windows = context.unfold(-1, K, 1).transpose(1, 2)
    if position_ids is not None:
        pos = position_ids.view(-1, S)
        lags = torch.arange(K - 1, -1, -1, device=pos.device)
        reach = (pos[:, :, None] >= lags).unsqueeze(-2)
        windows = windows * reach
    out = (windows * weight.float().view(1, 1, H, K)).sum(-1)
    if bias is not None:
        out = out + bias.float().view(1, 1, H)
    return ((out + residual) * scale).to(input_dtype)


def _packed_position_ids(seq_len: int, device: torch.device) -> torch.Tensor:
    doc_lens = [1, 2, 3, 5, 11, 23]
    parts = []
    rem = seq_len
    idx = 0
    while rem > 0:
        length = min(rem, doc_lens[idx % len(doc_lens)])
        parts.append(torch.arange(length, device=device, dtype=torch.long))
        rem -= length
        idx += 1
    return torch.cat(parts).unsqueeze(0)


_SHORT_CONV_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device_str", _SHORT_CONV_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
def test_dynamic_short_conv_matches_eager_and_gradients(device_str, dtype, packed):
    device = torch.device(device_str)
    torch.manual_seed(3)
    B, S, H, num_heads, K = (1, 73, 192, 4, 4) if packed else (2, 65, 192, 4, 4)
    x = torch.randn(B, S, H, device=device, dtype=dtype, requires_grad=True)
    ws = torch.randn(K, H, device=device, dtype=dtype, requires_grad=True)
    wd = torch.randn(B, S, num_heads, K, device=device, dtype=dtype, requires_grad=True)
    pos = _packed_position_ids(S, device) if packed else None
    scale = 1.0 / math.sqrt(2 * K + 1)

    x2 = x.detach().clone().requires_grad_(True)
    ws2 = ws.detach().clone().requires_grad_(True)
    wd2 = wd.detach().clone().requires_grad_(True)

    ref = _eager_dynamic_short_conv(x, ws, wd, pos, None, scale)
    out = fused_dynamic_short_conv(x2, ws2, wd2, pos, None, scale)
    assert out.dtype == dtype
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

    upstream = torch.randn_like(out)
    ref.backward(upstream)
    out.backward(upstream)
    torch.testing.assert_close(x2.grad, x.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(ws2.grad, ws.grad, atol=tol * 2, rtol=tol)
    torch.testing.assert_close(wd2.grad, wd.grad, atol=tol, rtol=tol)

    if device.type == "cuda":
        x3 = x.detach().clone().requires_grad_(True)
        ws3 = ws.detach().clone().requires_grad_(True)
        wd3 = wd.detach().clone().requires_grad_(True)
        out3 = fused_dynamic_short_conv(x3, ws3, wd3, pos, None, scale)
        out3.backward(upstream)
        assert torch.equal(out3, out)
        assert torch.equal(x3.grad, x2.grad)
        assert torch.equal(ws3.grad, ws2.grad)
        assert torch.equal(wd3.grad, wd2.grad)


@pytest.mark.parametrize("device_str", _SHORT_CONV_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_static_short_conv_matches_eager_and_gradients(device_str, dtype, packed, with_bias):
    device = torch.device(device_str)
    torch.manual_seed(4)
    B, S, H, K = (1, 73, 195, 4) if packed else (2, 65, 195, 4)
    x = torch.randn(B, S, H, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(H, K, device=device, dtype=dtype, requires_grad=True)
    b = torch.randn(H, device=device, dtype=dtype, requires_grad=True) if with_bias else None
    pos = _packed_position_ids(S, device) if packed else None
    scale = 1.0 / math.sqrt(K + 1)

    x2 = x.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True) if with_bias else None

    ref = _eager_static_short_conv(x, w, b, pos, None, scale)
    out = fused_static_short_conv(x2, w2, b2, pos, None, scale)
    assert out.dtype == dtype
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

    upstream = torch.randn_like(out)
    ref.backward(upstream)
    out.backward(upstream)
    torch.testing.assert_close(x2.grad, x.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(w2.grad, w.grad, atol=tol * 2, rtol=tol)
    if with_bias:
        torch.testing.assert_close(b2.grad, b.grad, atol=tol * 2, rtol=tol)

    if device.type == "cuda":
        x3 = x.detach().clone().requires_grad_(True)
        w3 = w.detach().clone().requires_grad_(True)
        b3 = b.detach().clone().requires_grad_(True) if with_bias else None
        out3 = fused_static_short_conv(x3, w3, b3, pos, None, scale)
        out3.backward(upstream)
        assert torch.equal(out3, out)
        assert torch.equal(x3.grad, x2.grad)
        assert torch.equal(w3.grad, w2.grad)
        if with_bias:
            assert torch.equal(b3.grad, b2.grad)


@pytest.mark.parametrize("device_str", _SHORT_CONV_DEVICES)
def test_short_conv_fallbacks_with_mask_and_large_k(device_str):
    device = torch.device(device_str)
    torch.manual_seed(5)
    B, S, H, num_heads, K = 2, 24, 64, 4, 10  # K > 8 forces PyTorch fallback
    x = torch.randn(B, S, H, device=device, dtype=torch.float32, requires_grad=True)
    ws = torch.randn(K, H, device=device, dtype=torch.float32, requires_grad=True)
    wd = torch.randn(B, S, num_heads, K, device=device, dtype=torch.float32, requires_grad=True)
    w = torch.randn(H, K, device=device, dtype=torch.float32, requires_grad=True)
    mask = (torch.rand(B, S, device=device) > 0.2).float()

    ref_d = _eager_dynamic_short_conv(x, ws, wd, None, mask, 0.5)
    out_d = fused_dynamic_short_conv(x, ws, wd, None, mask, 0.5)
    torch.testing.assert_close(out_d, ref_d, atol=1e-6, rtol=1e-6)

    ref_s = _eager_static_short_conv(x, w, None, None, mask, 0.5)
    out_s = fused_static_short_conv(x, w, None, None, mask, 0.5)
    torch.testing.assert_close(out_s, ref_s, atol=1e-6, rtol=1e-6)


# --- Muse Glimmer Centered RMSNorm + Patch Parity ---



import copy

import pytest
import torch
import torch.nn as nn
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.models.families.muse_glimmer import _PATCHED_ATTR, apply_muse_glimmer_patches, centered_rms_norm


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
    torch.testing.assert_close(x1.grad, x2.grad, atol=5e-2, rtol=2e-2)


def test_fused_sigmoid_topk_router_cpu_fallback() -> None:
    logits = torch.randn(16, 128, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(128, dtype=torch.float32) * 0.1
    w, idx = fused_sigmoid_topk_router(logits, bias, 8, 8.0)
    assert w.shape == (16, 8) and idx.shape == (16, 8)
    w.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_sigmoid_topk_router_cuda_parity() -> None:
    torch.manual_seed(0)
    l_ref = torch.randn(65, 384, device="cuda", dtype=torch.float32, requires_grad=True)
    l_got = l_ref.detach().clone().requires_grad_(True)
    # Large non-zero bias flips top-k index selection while weights & grad remain unbiased sigmoid(logits).
    bias = torch.randn(384, device="cuda", dtype=torch.float32) * 2.0
    dw_full = torch.randn(65, 384, device="cuda", dtype=torch.float32)

    scores = torch.sigmoid(l_ref)
    i_ref = torch.topk(scores + bias, 8, dim=-1, sorted=False).indices
    assert not torch.equal(
        i_ref.sort(dim=-1).values,
        torch.topk(scores, 8, dim=-1, sorted=False).indices.sort(dim=-1).values,
    )
    w_ref = scores.gather(1, i_ref)
    w_ref = (w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20)) * 8.0

    w_got, i_got = fused_sigmoid_topk_router(l_got, bias, 8, 8.0)
    r_ord = i_ref.argsort(dim=-1)
    g_ord = i_got.argsort(dim=-1)
    assert torch.equal(i_ref.gather(1, r_ord), i_got.gather(1, g_ord))
    assert (w_ref.gather(1, r_ord) - w_got.gather(1, g_ord)).abs().max().item() < 1e-5

    (w_ref * dw_full.gather(1, i_ref)).sum().backward()
    (w_got * dw_full.gather(1, i_got)).sum().backward()
    assert (l_ref.grad - l_got.grad).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_block_attn_residual_pair_cuda_parity() -> None:
    torch.manual_seed(0)
    b1 = torch.randn(1, 64, 4, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    p1 = torch.randn(1, 64, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q1 = torch.randn(3, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b2, p2, q2 = (t.detach().clone().requires_grad_(True) for t in (b1, p1, q1))
    dy = torch.randn(1, 64, 3, 2304, device="cuda", dtype=torch.float32)

    y_ref = fused_block_attn_residual(torch.cat([b1, p1.unsqueeze(-2)], dim=-2), q1, 1e-6)
    y_got = fused_block_attn_residual_pair(b2, p2, q2, 1e-6)
    assert (y_ref - y_got).abs().max().item() < 1e-5
    y_ref.backward(dy)
    y_got.backward(dy)
    assert (b1.grad - b2.grad).abs().max().item() < 1e-3
    assert (p1.grad - p2.grad).abs().max().item() < 1e-3
    assert (q1.grad - q2.grad).abs().max().item() < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("b_dtype", "p_dtype"),
    [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)],
)
def test_fused_block_attn_residual_pair_mixed_dtype_cuda_parity(b_dtype, p_dtype) -> None:
    """Inkling-2 passes mixed-dtype (block_states, partial_block_states) pairs on every layer."""
    torch.manual_seed(0)
    b1 = torch.randn(1, 32, 4, 256, device="cuda", dtype=b_dtype, requires_grad=True)
    p1 = torch.randn(1, 32, 256, device="cuda", dtype=p_dtype, requires_grad=True)
    q1 = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b2, p2, q2 = (t.detach().clone().requires_grad_(True) for t in (b1, p1, q1))
    dy = torch.randn(1, 32, 3, 256, device="cuda", dtype=torch.float32)

    y_ref = fused_block_attn_residual(torch.cat([b1.float(), p1.float().unsqueeze(-2)], dim=-2), q1, 1e-6)
    y_got = fused_block_attn_residual_pair(b2, p2, q2, 1e-6)
    assert (y_ref - y_got).abs().max().item() < 1e-4
    y_ref.backward(dy)
    y_got.backward(dy)
    assert b2.grad.dtype == b_dtype
    assert p2.grad.dtype == p_dtype
    assert (b1.grad.float() - b2.grad.float()).abs().max().item() < 5e-3
    assert (p1.grad.float() - p2.grad.float()).abs().max().item() < 5e-3
    assert (q1.grad.float() - q2.grad.float()).abs().max().item() < 2e-2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
