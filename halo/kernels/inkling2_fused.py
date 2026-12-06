"""Fused Triton kernels for Inkling 2 / Inkling-2-Mini's hot fp32 residual, message-gate, and short-conv ops:

1. :func:`fused_dual_rms_norm_cat`: unweighted RMSNorm of ``hidden_states`` and ``message`` written directly into a
   single concatenated buffer at the projection's dtype (eliminates two fp32 casts, two unfused RMSNorms, a ``cat``,
   and a bf16 cast).
2. :func:`fused_message_gate_mix`: ``(1 - tanh(forget_logits)) * hidden_states + tanh(message_logits) * message`` in
   fp32 from native-dtype operands (eliminates fp32 casts, unfused ``tanh`` / ``tanh_backward``, and elementwise ops).
3. :func:`fused_block_attn_residual`: unweighted RMSNorm + scaled dot-product attention over the block axis in fp32
   without materialising an fp32 ``[N, K, H]`` tensor or launching fp32 GEMM/GEMV kernels.
4. :func:`fused_dynamic_short_conv`: causal dynamic short convolution + ``position_ids`` crossing-tap masking +
   residual add + output scale in fp32 registers from native-dtype operands (eliminates fp32 casts, ``F.pad``,
   ``unfold``, and ``K``x intermediate slabs).
5. :func:`fused_static_short_conv`: causal depthwise static short convolution + optional bias + ``position_ids``
   crossing-tap masking + residual add + output scale in fp32 registers from native-dtype operands.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

_INKLING2_FUSED_ENABLED = env_flag("HALO_INKLING2_FUSED", True)
_MAX_FUSED_HIDDEN = 8192
_MIX_BLOCK = 1024
_BAR_H_BLOCK = 256
_BAR_DQ_SPLITS = 64


def inkling2_fused_enabled() -> bool:
    return _INKLING2_FUSED_ENABLED


# ---------------------------------------------------------------------------
# 1. Dual unweighted RMSNorm + concat + cast
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rms_norm_cat_fwd_kernel(
    h_ptr, m_ptr, out_ptr, rstd_h_ptr, rstd_m_ptr, n_rows, H: tl.constexpr, eps, BLOCK_H: tl.constexpr
):
    row, side = tl.program_id(0).to(tl.int64), tl.program_id(1)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    src_ptr = h_ptr if side == 0 else m_ptr
    rstd_ptr = rstd_h_ptr if side == 0 else rstd_m_ptr
    x = tl.load(src_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * (2 * H) + side * H + cols, (x * rstd).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rms_norm_cat_bwd_kernel(
    h_ptr, m_ptr, rstd_h_ptr, rstd_m_ptr, dout_ptr, dh_ptr, dm_ptr, n_rows, H: tl.constexpr, BLOCK_H: tl.constexpr
):
    row, side = tl.program_id(0).to(tl.int64), tl.program_id(1)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    src_ptr = h_ptr if side == 0 else m_ptr
    rstd_ptr = rstd_h_ptr if side == 0 else rstd_m_ptr
    dst_ptr = dh_ptr if side == 0 else dm_ptr
    x = tl.load(src_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    g = tl.load(dout_ptr + row * (2 * H) + side * H + cols, mask=mask, other=0.0).to(tl.float32)
    x_hat = x * rstd
    dx = rstd * (g - x_hat * (tl.sum(g * x_hat, axis=0) / H))
    tl.store(dst_ptr + row * H + cols, dx.to(dst_ptr.dtype.element_ty), mask=mask)


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype):
        shape = hidden_states.shape
        H = shape[-1]
        h_2d, m_2d = hidden_states.contiguous().view(-1, H), message.contiguous().view(-1, H)
        n_rows = h_2d.shape[0]
        out = torch.empty((n_rows, 2 * H), device=h_2d.device, dtype=out_dtype)
        rstd_h = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        rstd_m = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(H)
        if n_rows > 0:
            _dual_rms_norm_cat_fwd_kernel[(n_rows, 2)](
                h_2d, m_2d, out, rstd_h, rstd_m, n_rows, H=H, eps=eps, BLOCK_H=block_h
            )
        ctx.save_for_backward(h_2d, m_2d, rstd_h, rstd_m)
        ctx.shape, ctx.H, ctx.block_h = shape, H, block_h
        return out.view(*shape[:-1], 2 * H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, m_2d, rstd_h, rstd_m = ctx.saved_tensors
        n_rows, H = h_2d.shape[0], ctx.H
        dout_2d = grad_out.contiguous().view(n_rows, 2 * H)
        dh, dm = torch.empty_like(h_2d), torch.empty_like(m_2d)
        if n_rows > 0:
            _dual_rms_norm_cat_bwd_kernel[(n_rows, 2)](
                h_2d, m_2d, rstd_h, rstd_m, dout_2d, dh, dm, n_rows, H=H, BLOCK_H=ctx.block_h
            )
        return dh.view(ctx.shape), dm.view(ctx.shape), None, None


def fused_dual_rms_norm_cat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    H = hidden_states.shape[-1]
    if (
        inkling2_fused_enabled()
        and hidden_states.is_cuda
        and message.is_cuda
        and hidden_states.shape == message.shape
        and H <= _MAX_FUSED_HIDDEN
    ):
        return _FusedDualRMSNormCat.apply(hidden_states, message, float(eps), out_dtype)
    h_n = F.rms_norm(hidden_states.float(), (H,), None, eps)
    m_n = F.rms_norm(message.float(), (H,), None, eps)
    return torch.cat([h_n, m_n], dim=-1).to(out_dtype)


@triton.jit(do_not_specialize=["n_elements"])
def _message_gate_mix_fwd_kernel(h_ptr, msg_ptr, f_ptr, m_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + offs, (1.0 - f) * h + g * msg, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _message_gate_mix_bwd_kernel(
    h_ptr, msg_ptr, f_ptr, m_ptr, dout_ptr, dh_ptr, dmsg_ptr, df_ptr, dm_ptr, n_elements, BLOCK: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dh_ptr + offs, (dout * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dmsg_ptr + offs, (dout * g).to(dmsg_ptr.dtype.element_ty), mask=mask)
    tl.store(df_ptr + offs, (-dout * h * (1.0 - f * f)).to(df_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + offs, (dout * msg * (1.0 - g * g)).to(dm_ptr.dtype.element_ty), mask=mask)


class _FusedMessageGateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, forget_logits, message_logits) -> torch.Tensor:
        h, msg, f, m = (
            hidden_states.contiguous(),
            message.contiguous(),
            forget_logits.contiguous(),
            message_logits.contiguous(),
        )
        n_elements = h.numel()
        out = torch.empty(h.shape, device=h.device, dtype=torch.float32)
        if n_elements > 0:
            _message_gate_mix_fwd_kernel[(triton.cdiv(n_elements, _MIX_BLOCK),)](
                h, msg, f, m, out, n_elements, BLOCK=_MIX_BLOCK
            )
        ctx.save_for_backward(h, msg, f, m)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h, msg, f, m = ctx.saved_tensors
        dout, n_elements = grad_out.contiguous(), h.numel()
        dh, dmsg, df, dm = torch.empty_like(h), torch.empty_like(msg), torch.empty_like(f), torch.empty_like(m)
        if n_elements > 0:
            _message_gate_mix_bwd_kernel[(triton.cdiv(n_elements, _MIX_BLOCK),)](
                h, msg, f, m, dout, dh, dmsg, df, dm, n_elements, BLOCK=_MIX_BLOCK
            )
        return dh, dmsg, df, dm


def fused_message_gate_mix(
    hidden_states: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
) -> torch.Tensor:
    if (
        inkling2_fused_enabled()
        and hidden_states.is_cuda
        and hidden_states.shape == message.shape == forget_logits.shape == message_logits.shape
    ):
        return _FusedMessageGateMix.apply(hidden_states, message, forget_logits, message_logits)
    return (1 - torch.tanh(forget_logits.float())) * hidden_states.float() + torch.tanh(
        message_logits.float()
    ) * message.float()


@triton.jit(do_not_specialize=["n_tokens", "K", "K_prev", "Q"])
def _bar_fwd_scores_kernel(
    b_ptr,
    p_ptr,
    q_ptr,
    rstd_ptr,
    scores_ptr,
    n_tokens,
    K,
    K_prev,
    Q,
    scale,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n, k = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask, nk = cols < H, n * K + k
    if k == K_prev:
        x = tl.load(p_ptr + n * H + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(b_ptr + (n * K_prev + k) * H + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(rstd_ptr + nk, rstd)
    x_hat = x * rstd
    for q in range(0, Q):
        qv = tl.load(q_ptr + q * H + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(scores_ptr + nk * Q + q, tl.sum(x_hat * qv, axis=0) * scale)


@triton.jit(do_not_specialize=["n_tokens", "K", "K_prev", "Q"])
def _bar_fwd_out_kernel(
    b_ptr, p_ptr, rstd_ptr, w_ptr, out_ptr, n_tokens, K, K_prev, Q, H: tl.constexpr, BLOCK_H: tl.constexpr
):
    n, q = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    cols = tl.program_id(2).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in range(0, K):
        nk = n * K + k
        if k == K_prev:
            x = tl.load(p_ptr + n * H + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(b_ptr + (n * K_prev + k) * H + cols, mask=mask, other=0.0).to(tl.float32)
        acc += (tl.load(w_ptr + nk * Q + q) * tl.load(rstd_ptr + nk)) * x
    tl.store(out_ptr + (n * Q + q) * H + cols, acc, mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "K", "K_prev", "Q"])
def _bar_bwd_dw_kernel(
    b_ptr, p_ptr, rstd_ptr, dout_ptr, dw_ptr, n_tokens, K, K_prev, Q, H: tl.constexpr, BLOCK_H: tl.constexpr
):
    n, k = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask, nk = cols < H, n * K + k
    if k == K_prev:
        x_hat = tl.load(p_ptr + n * H + cols, mask=mask, other=0.0).to(tl.float32) * tl.load(rstd_ptr + nk)
    else:
        x_hat = tl.load(b_ptr + (n * K_prev + k) * H + cols, mask=mask, other=0.0).to(tl.float32) * tl.load(rstd_ptr + nk)
    for q in range(0, Q):
        g = tl.load(dout_ptr + (n * Q + q) * H + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(dw_ptr + nk * Q + q, tl.sum(g * x_hat, axis=0))


@triton.jit(do_not_specialize=["n_tokens", "K", "K_prev", "Q"])
def _bar_bwd_dx_kernel(
    b_ptr,
    p_ptr,
    q_ptr,
    rstd_ptr,
    w_ptr,
    ds_ptr,
    dout_ptr,
    db_ptr,
    dp_ptr,
    n_tokens,
    K,
    K_prev,
    Q,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n, k = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask, nk = cols < H, n * K + k
    rstd = tl.load(rstd_ptr + nk)
    if k == K_prev:
        x_hat = tl.load(p_ptr + n * H + cols, mask=mask, other=0.0).to(tl.float32) * rstd
    else:
        x_hat = tl.load(b_ptr + (n * K_prev + k) * H + cols, mask=mask, other=0.0).to(tl.float32) * rstd
    g_xhat = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for q in range(0, Q):
        g = tl.load(dout_ptr + (n * Q + q) * H + cols, mask=mask, other=0.0).to(tl.float32)
        qv = tl.load(q_ptr + q * H + cols, mask=mask, other=0.0).to(tl.float32)
        g_xhat += tl.load(w_ptr + nk * Q + q) * g + tl.load(ds_ptr + nk * Q + q) * qv
    dx = rstd * (g_xhat - x_hat * (tl.sum(g_xhat * x_hat, axis=0) / H))
    if k == K_prev:
        tl.store(dp_ptr + n * H + cols, dx.to(dp_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(db_ptr + (n * K_prev + k) * H + cols, dx.to(db_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "K", "K_prev", "Q", "n_splits"])
def _bar_bwd_dq_partial_kernel(
    b_ptr, p_ptr, rstd_ptr, ds_ptr, partial_ptr, n_rows, K, K_prev, Q, n_splits, H: tl.constexpr, BLOCK_H: tl.constexpr
):
    split, q = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    cols = tl.program_id(2).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    chunk = tl.cdiv(n_rows, n_splits)
    start, end = split * chunk, tl.minimum((split + 1) * chunk, n_rows)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for nk in range(start, end):
        n = nk // K
        k = nk - n * K
        if k == K_prev:
            x = tl.load(p_ptr + n * H + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(b_ptr + (n * K_prev + k) * H + cols, mask=mask, other=0.0).to(tl.float32)
        acc += (tl.load(ds_ptr + nk * Q + q) * tl.load(rstd_ptr + nk)) * x
    tl.store(partial_ptr + (split * Q + q) * H + cols, acc, mask=mask)


class _FusedBlockAttnResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial_block_states, queries, eps: float) -> torch.Tensor:
        has_partial = partial_block_states is not None
        lead_shape = block_states.shape[:-2]
        K_prev, H = block_states.shape[-2], block_states.shape[-1]
        K, Q = K_prev + int(has_partial), queries.shape[0]
        b_3d = block_states.contiguous().view(-1, K_prev, H)
        N = b_3d.shape[0]
        p_2d = partial_block_states.contiguous().view(N, H) if has_partial else b_3d.view(-1, H)
        q_2d = queries.contiguous().view(Q, H)
        scale, block_h = 1.0 / math.sqrt(H), triton.next_power_of_2(H)

        rstd = torch.empty((N, K), device=b_3d.device, dtype=torch.float32)
        scores = torch.empty((N, K, Q), device=b_3d.device, dtype=torch.float32)
        if N > 0 and K > 0:
            _bar_fwd_scores_kernel[(N, K)](
                b_3d, p_2d, q_2d, rstd, scores, N, K, K_prev, Q, scale, eps, H=H, BLOCK_H=block_h, num_warps=8
            )
        weights = torch.softmax(scores, dim=-2)
        out = torch.empty((N, Q, H), device=b_3d.device, dtype=torch.float32)
        if N > 0 and Q > 0:
            _bar_fwd_out_kernel[(N, Q, triton.cdiv(H, _BAR_H_BLOCK))](
                b_3d, p_2d, rstd, weights, out, N, K, K_prev, Q, H=H, BLOCK_H=_BAR_H_BLOCK
            )
        ctx.save_for_backward(*(b_3d, p_2d, q_2d, rstd, weights) if has_partial else (b_3d, q_2d, rstd, weights))
        ctx.lead_shape, ctx.K, ctx.K_prev, ctx.has_partial = lead_shape, K, K_prev, has_partial
        ctx.scale, ctx.block_h, ctx.orig_q_dtype = scale, block_h, queries.dtype
        return out.view(*lead_shape, Q, H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_partial:
            b_3d, p_2d, q_2d, rstd, weights = ctx.saved_tensors
        else:
            b_3d, q_2d, rstd, weights = ctx.saved_tensors
            p_2d = b_3d.view(-1, b_3d.shape[2])
        N, H, K, K_prev, Q = b_3d.shape[0], b_3d.shape[2], ctx.K, ctx.K_prev, q_2d.shape[0]
        dout_3d = grad_out.contiguous().view(N, Q, H)

        dw = torch.empty((N, K, Q), device=b_3d.device, dtype=torch.float32)
        if N > 0 and K > 0:
            _bar_bwd_dw_kernel[(N, K)](b_3d, p_2d, rstd, dout_3d, dw, N, K, K_prev, Q, H=H, BLOCK_H=ctx.block_h)
        ds = weights * (dw - (weights * dw).sum(dim=-2, keepdim=True)) * ctx.scale

        db = dp = None
        if ctx.needs_input_grad[0] or (ctx.has_partial and ctx.needs_input_grad[1]):
            db = torch.empty_like(b_3d)
            dp = torch.empty((N, H), device=b_3d.device, dtype=p_2d.dtype) if ctx.has_partial else b_3d.view(-1, H)
            if N > 0 and K > 0:
                _bar_bwd_dx_kernel[(N, K)](
                    b_3d,
                    p_2d,
                    q_2d,
                    rstd,
                    weights,
                    ds,
                    dout_3d,
                    db,
                    dp,
                    N,
                    K,
                    K_prev,
                    Q,
                    H=H,
                    BLOCK_H=ctx.block_h,
                    num_warps=8,
                )

        dq = None
        if ctx.needs_input_grad[2]:
            n_rows = N * K
            n_splits = min(_BAR_DQ_SPLITS, max(1, n_rows))
            partial = torch.empty((n_splits, Q, H), device=b_3d.device, dtype=torch.float32)
            if n_rows > 0 and Q > 0:
                _bar_bwd_dq_partial_kernel[(n_splits, Q, triton.cdiv(H, _BAR_H_BLOCK))](
                    b_3d, p_2d, rstd, ds, partial, n_rows, K, K_prev, Q, n_splits, H=H, BLOCK_H=_BAR_H_BLOCK
                )
                dq = partial.sum(dim=0).to(ctx.orig_q_dtype)
            else:
                dq = torch.zeros_like(q_2d, dtype=ctx.orig_q_dtype)

        return (
            db.view(*ctx.lead_shape, K_prev, H) if (ctx.needs_input_grad[0] and db is not None) else None,
            dp.view(*ctx.lead_shape, H) if (ctx.has_partial and ctx.needs_input_grad[1] and dp is not None) else None,
            dq,
            None,
        )


def _bar_fallback(stacked_states: torch.Tensor, queries: torch.Tensor, eps: float) -> torch.Tensor:
    normed = F.rms_norm(stacked_states.float(), (stacked_states.shape[-1],), None, eps)
    weights = (normed @ queries.float().T * (stacked_states.shape[-1] ** -0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def fused_block_attn_residual(stacked_states: torch.Tensor, queries: torch.Tensor, eps: float) -> torch.Tensor:
    H = stacked_states.shape[-1]
    if (
        inkling2_fused_enabled()
        and stacked_states.is_cuda
        and queries.is_cuda
        and queries.dim() == 2
        and queries.shape[1] == H
        and H <= _MAX_FUSED_HIDDEN
    ):
        return _FusedBlockAttnResidual.apply(stacked_states, None, queries, float(eps))
    return _bar_fallback(stacked_states, queries, eps)


def fused_block_attn_residual_pair(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    H = block_states.shape[-1]
    if (
        inkling2_fused_enabled()
        and block_states.is_cuda
        and partial_block_states.is_cuda
        and queries.is_cuda
        and queries.dim() == 2
        and queries.shape[1] == H
        and H <= _MAX_FUSED_HIDDEN
    ):
        return _FusedBlockAttnResidual.apply(block_states, partial_block_states, queries, float(eps))
    return _bar_fallback(torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2), queries, eps)


# ---------------------------------------------------------------------------
# 4. Fused dynamic short convolution (causal + position_ids + residual + scale)
# ---------------------------------------------------------------------------

_SHORT_CONV_MAX_K = 8
_SHORT_CONV_MAX_HEAD_DIM = 1024
_SHORT_CONV_TARGET_SPLITS = 64
_SHORT_CONV_STATIC_BLOCK_H = 128
_SHORT_CONV_STATIC_BLOCK_T = 16


def _normalize_position_ids(position_ids: torch.Tensor | None, B: int, S: int) -> tuple[torch.Tensor | None, int]:
    if position_ids is None:
        return None, 0
    if position_ids.dim() == 1:
        pos = position_ids.contiguous().view(1, S)
        return pos, 0
    pos = position_ids.contiguous()
    pos_stride_b = 0 if pos.shape[0] == 1 else S
    return pos, pos_stride_b


def _short_conv_t_splits(B: int, S: int) -> int:
    if B <= 0 or S <= 0:
        return 1
    return max(1, min(triton.cdiv(S, 64), max(1, _SHORT_CONV_TARGET_SPLITS // B)))


@triton.jit(do_not_specialize=["B", "S", "pos_stride_b"])
def _short_conv_fwd_kernel(
    x_ptr,
    ws_ptr,
    wd_ptr,
    b_ptr,
    pos_ptr,
    out_ptr,
    B,
    S,
    pos_stride_b,
    scale,
    H: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    IS_STATIC: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    n_d_blocks: tl.constexpr = tl.cdiv(HEAD_DIM, BLOCK_D)
    t_block = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1).to(tl.int64)
    d_block = pid1 % n_d_blocks
    tmp = pid1 // n_d_blocks
    head = tmp % NUM_HEADS
    b = tmp // NUM_HEADS

    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < S
    d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < HEAD_DIM
    h_offs = head * HEAD_DIM + d_offs
    b_s = b * S

    x0 = tl.load(
        x_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :], mask=t_mask[:, None] & d_mask[None, :], other=0.0
    ).to(tl.float32)
    acc = x0
    if HAS_BIAS:
        acc += tl.load(b_ptr + h_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
    if HAS_POS:
        pos = tl.load(pos_ptr + b * pos_stride_b + t_offs, mask=t_mask, other=0)

    wd_base = (b_s + t_offs) * (NUM_HEADS * K) + head * K
    for lag in tl.static_range(K):
        ws_off = h_offs * K + (K - 1 - lag) if IS_STATIC else lag * H + h_offs
        ws = tl.load(ws_ptr + ws_off, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        if not IS_STATIC:
            ws = ws + tl.load(wd_ptr + wd_base + lag, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        if lag == 0:
            valid = t_mask & (pos >= 0) if HAS_POS else t_mask
            acc += tl.where(valid[:, None], ws * x0, 0.0)
        else:
            t_src = t_offs - lag
            valid = t_mask & (t_src >= 0)
            if HAS_POS:
                valid = valid & (pos >= lag)
            x_lag = tl.load(
                x_ptr + (b_s + t_src)[:, None] * H + h_offs[None, :],
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.where(valid[:, None], ws * x_lag, 0.0)

    tl.store(
        out_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
        (acc * scale).to(out_ptr.dtype.element_ty),
        mask=t_mask[:, None] & d_mask[None, :],
    )


@triton.jit(do_not_specialize=["B", "S", "pos_stride_b"])
def _short_conv_bwd_dx_kernel(
    dout_ptr,
    ws_ptr,
    wd_ptr,
    pos_ptr,
    dx_ptr,
    B,
    S,
    pos_stride_b,
    scale,
    H: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    IS_STATIC: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    n_d_blocks: tl.constexpr = tl.cdiv(HEAD_DIM, BLOCK_D)
    t_block = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1).to(tl.int64)
    d_block = pid1 % n_d_blocks
    tmp = pid1 // n_d_blocks
    head = tmp % NUM_HEADS
    b = tmp // NUM_HEADS

    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < S
    d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < HEAD_DIM
    h_offs = head * HEAD_DIM + d_offs
    b_s = b * S

    g0 = (
        tl.load(
            dout_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        * scale
    )
    acc = g0

    for lag in tl.static_range(K):
        ws_off = h_offs * K + (K - 1 - lag) if IS_STATIC else lag * H + h_offs
        ws = tl.load(ws_ptr + ws_off, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        t_dst = t_offs + lag
        valid = t_mask & (t_dst < S)
        if HAS_POS:
            pos_dst = tl.load(pos_ptr + b * pos_stride_b + t_dst, mask=valid, other=0)
            valid = valid & (pos_dst >= lag)
        if not IS_STATIC:
            ws = (
                ws
                + tl.load(wd_ptr + (b_s + t_dst) * (NUM_HEADS * K) + head * K + lag, mask=valid, other=0.0).to(
                    tl.float32
                )[:, None]
            )
        if lag == 0:
            acc += tl.where(valid[:, None], ws * g0, 0.0)
        else:
            g_dst = (
                tl.load(
                    dout_ptr + (b_s + t_dst)[:, None] * H + h_offs[None, :],
                    mask=valid[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                * scale
            )
            acc += tl.where(valid[:, None], ws * g_dst, 0.0)

    tl.store(
        dx_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
        acc.to(dx_ptr.dtype.element_ty),
        mask=t_mask[:, None] & d_mask[None, :],
    )


@triton.jit(do_not_specialize=["B", "S", "pos_stride_b", "n_t_splits"])
def _short_conv_bwd_dw_kernel(
    x_ptr,
    dout_ptr,
    pos_ptr,
    dwd_ptr,
    partial_ws_ptr,
    partial_b_ptr,
    B,
    S,
    pos_stride_b,
    n_t_splits,
    scale,
    H: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    IS_STATIC: tl.constexpr,
    HAS_POS: tl.constexpr,
    STORE_DWD: tl.constexpr,
    STORE_DWS: tl.constexpr,
    STORE_DB: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    n_d_blocks: tl.constexpr = tl.cdiv(HEAD_DIM, BLOCK_D)
    split_global = tl.program_id(0).to(tl.int64)
    b = split_global // n_t_splits
    t_split = split_global % n_t_splits
    pid1 = tl.program_id(1).to(tl.int64)
    d_block = pid1 % n_d_blocks
    head = pid1 // n_d_blocks
    lag = tl.program_id(2).to(tl.int64)

    chunk = tl.cdiv(S, n_t_splits)
    t_start = t_split * chunk
    t_end = tl.minimum(t_start + chunk, S)

    d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < HEAD_DIM
    h_offs = head * HEAD_DIM + d_offs
    b_s = b * S

    acc_ws = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_D,), dtype=tl.float32)
    t0 = t_start
    while t0 < t_end:
        t_offs = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
        t_mask = t_offs < t_end
        t_src = t_offs - lag
        valid = t_mask & (t_src >= 0)
        if HAS_POS:
            pos = tl.load(pos_ptr + b * pos_stride_b + t_offs, mask=t_mask, other=0)
            valid = valid & (pos >= lag)

        g = (
            tl.load(
                dout_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
                mask=t_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            * scale
        )
        if STORE_DWD or STORE_DWS:
            x_lag = tl.load(
                x_ptr + (b_s + t_src)[:, None] * H + h_offs[None, :],
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            prod = tl.where(valid[:, None] & d_mask[None, :], g * x_lag, 0.0)
            if STORE_DWD:
                tl.store(
                    dwd_ptr + (b_s + t_offs) * (NUM_HEADS * K) + head * K + lag,
                    tl.sum(prod, axis=1).to(dwd_ptr.dtype.element_ty),
                    mask=t_mask,
                )
            if STORE_DWS:
                acc_ws += tl.sum(prod, axis=0)
        if STORE_DB and lag == 0:
            acc_b += tl.sum(tl.where(t_mask[:, None], g, 0.0), axis=0)
        t0 += BLOCK_T

    if STORE_DWS:
        lag_slot = (K - 1 - lag) if IS_STATIC else lag
        tl.store(partial_ws_ptr + (split_global * K + lag_slot) * H + h_offs, acc_ws, mask=d_mask)
    if STORE_DB and lag == 0:
        tl.store(partial_b_ptr + split_global * H + h_offs, acc_b, mask=d_mask)


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, ws, wd, bias, position_ids, scale: float, is_static: bool) -> torch.Tensor:
        x = hidden_states.contiguous()
        ws_c = ws.contiguous()
        wd_c = wd.contiguous() if wd is not None else None
        b_c = bias.contiguous() if bias is not None else None
        B, S, H = x.shape
        K = ws_c.shape[1] if is_static else ws_c.shape[0]
        num_heads = 1 if is_static else wd_c.shape[2]
        head_dim = H // num_heads
        pos, pos_stride_b = _normalize_position_ids(position_ids, B, S)
        has_pos, has_bias = pos is not None, b_c is not None

        out = torch.empty_like(x)
        if B > 0 and S > 0 and H > 0:
            block_d = _SHORT_CONV_STATIC_BLOCK_H if is_static else min(128, triton.next_power_of_2(head_dim))
            block_t = 8
            n_d_blocks = triton.cdiv(head_dim, block_d)
            _short_conv_fwd_kernel[(triton.cdiv(S, block_t), B * num_heads * n_d_blocks)](
                x,
                ws_c,
                wd_c if wd_c is not None else x,
                b_c if has_bias else x,
                pos if has_pos else x,
                out,
                B,
                S,
                pos_stride_b,
                scale,
                H=H,
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                K=K,
                IS_STATIC=is_static,
                HAS_BIAS=has_bias,
                HAS_POS=has_pos,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=4,
            )

        ctx.save_for_backward(x, ws_c, wd_c, pos)
        ctx.has_bias = has_bias
        ctx.bias_dtype = b_c.dtype if has_bias else None
        ctx.pos_stride_b, ctx.scale, ctx.is_static = pos_stride_b, scale, is_static
        ctx.num_heads, ctx.head_dim, ctx.K = num_heads, head_dim, K
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, ws_c, wd_c, pos = ctx.saved_tensors
        dout = grad_out.contiguous()
        B, S, H = x.shape
        K, num_heads, head_dim, is_static = ctx.K, ctx.num_heads, ctx.head_dim, ctx.is_static
        has_pos = pos is not None
        pos_arg = pos if has_pos else x
        scale = ctx.scale

        needs_x, needs_ws = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        needs_wd = (not is_static) and ctx.needs_input_grad[2]
        needs_b = ctx.has_bias and ctx.needs_input_grad[3]

        dx = dws = dwd = db = None
        block_d = _SHORT_CONV_STATIC_BLOCK_H if is_static else min(128, triton.next_power_of_2(head_dim))
        block_t = _SHORT_CONV_STATIC_BLOCK_T
        n_d_blocks = triton.cdiv(head_dim, block_d)

        if needs_x:
            dx = torch.empty_like(x)
            if B > 0 and S > 0 and H > 0:
                _short_conv_bwd_dx_kernel[(triton.cdiv(S, 8), B * num_heads * n_d_blocks)](
                    dout,
                    ws_c,
                    wd_c if wd_c is not None else x,
                    pos_arg,
                    dx,
                    B,
                    S,
                    ctx.pos_stride_b,
                    scale,
                    H=H,
                    NUM_HEADS=num_heads,
                    HEAD_DIM=head_dim,
                    K=K,
                    IS_STATIC=is_static,
                    HAS_POS=has_pos,
                    BLOCK_T=8,
                    BLOCK_D=block_d,
                    num_warps=4,
                )

        if needs_ws or needs_wd or needs_b:
            if B > 0 and S > 0 and H > 0:
                n_t_splits = _short_conv_t_splits(B, S)
                n_total_splits = B * n_t_splits
                dwd = torch.empty_like(wd_c) if needs_wd else x
                partial_ws = (
                    torch.empty((n_total_splits, K, H), device=x.device, dtype=torch.float32) if needs_ws else x
                )
                partial_b = torch.empty((n_total_splits, H), device=x.device, dtype=torch.float32) if needs_b else x
                _short_conv_bwd_dw_kernel[(n_total_splits, num_heads * n_d_blocks, K)](
                    x,
                    dout,
                    pos_arg,
                    dwd,
                    partial_ws,
                    partial_b,
                    B,
                    S,
                    ctx.pos_stride_b,
                    n_t_splits,
                    scale,
                    H=H,
                    NUM_HEADS=num_heads,
                    HEAD_DIM=head_dim,
                    K=K,
                    IS_STATIC=is_static,
                    HAS_POS=has_pos,
                    STORE_DWD=needs_wd,
                    STORE_DWS=needs_ws,
                    STORE_DB=needs_b,
                    BLOCK_T=block_t,
                    BLOCK_D=block_d,
                )
                if needs_ws:
                    ws_sum = partial_ws.sum(dim=0)
                    dws = (ws_sum.T.contiguous() if is_static else ws_sum).to(ws_c.dtype)
                if needs_b:
                    db = partial_b.sum(dim=0).to(ctx.bias_dtype)
                if not needs_wd:
                    dwd = None
            else:
                if needs_ws:
                    dws = torch.zeros_like(ws_c)
                if needs_wd:
                    dwd = torch.zeros_like(wd_c)
                if needs_b:
                    db = torch.zeros((H,), device=x.device, dtype=ctx.bias_dtype)

        return dx, dws, dwd, db, None, None, None


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    B, S, H = hidden_states.shape
    K = static_weight.shape[0]
    dw = dynamic_weights.squeeze(-2) if dynamic_weights.dim() == 5 else dynamic_weights
    num_heads = dw.shape[2]
    head_dim = H // num_heads if num_heads > 0 else 0
    if (
        inkling2_fused_enabled()
        and hidden_states.device.type == "cuda"
        and static_weight.is_cuda
        and dw.is_cuda
        and (position_ids is None or position_ids.is_cuda)
        and conv_mask is None
        and 1 <= K <= _SHORT_CONV_MAX_K
        and num_heads > 0
        and H % num_heads == 0
        and head_dim <= _SHORT_CONV_MAX_HEAD_DIM
    ):
        return _FusedShortConv.apply(hidden_states, static_weight, dw, None, position_ids, float(scale), False)

    input_dtype = hidden_states.dtype
    dw_f = dw.float().view(B, S, num_heads, 1, K)
    weights = static_weight.float().T.view(num_heads, -1, K) + dw_f
    if position_ids is not None:
        pos = position_ids.view(-1, S)
        weights = weights * (pos[:, :, None] >= torch.arange(K, device=pos.device))[:, :, None, None, :]
    weights = weights.flip(-1)
    residual = hidden_states.float()
    context = residual * conv_mask[:, :, None] if conv_mask is not None else residual
    context = F.pad(context.transpose(1, 2), (K - 1, 0))
    windows = context.unfold(-1, K, 1).transpose(1, 2).reshape(B, S, num_heads, -1, K)
    return (((windows * weights).sum(-1).reshape(B, S, H) + residual) * scale).to(input_dtype)


def fused_static_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    w = weight.squeeze(1) if weight.dim() == 3 else weight
    B, S, H = hidden_states.shape
    K = w.shape[1]
    if (
        inkling2_fused_enabled()
        and hidden_states.device.type == "cuda"
        and w.is_cuda
        and (bias is None or bias.is_cuda)
        and (position_ids is None or position_ids.is_cuda)
        and conv_mask is None
        and 1 <= K <= _SHORT_CONV_MAX_K
    ):
        return _FusedShortConv.apply(hidden_states, w, None, bias, position_ids, float(scale), True)

    input_dtype = hidden_states.dtype
    residual = hidden_states.float()
    context = residual * conv_mask[:, :, None] if conv_mask is not None else residual
    context = F.pad(context.transpose(1, 2), (K - 1, 0))
    windows = context.unfold(-1, K, 1).transpose(1, 2)
    if position_ids is not None:
        pos = position_ids.view(-1, S)
        lags = torch.arange(K - 1, -1, -1, device=pos.device)
        windows = windows * (pos[:, :, None] >= lags).unsqueeze(-2)
    out = (windows * w.float().view(1, 1, H, K)).sum(-1)
    if bias is not None:
        out = out + bias.float().view(1, 1, H)
    return ((out + residual) * scale).to(input_dtype)


# ---------------------------------------------------------------------------
# 6. Fused sigmoid + bias + top-k + gather + renorm + scale router
# ---------------------------------------------------------------------------

_ROUTER_MAX_EXPERTS = 1024
_ROUTER_MAX_TOP_K = 16


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_topk_router_fwd_kernel(
    logits_ptr,
    bias_ptr,
    weights_ptr,
    indices_ptr,
    sel_scores_ptr,
    denom_ptr,
    n_rows,
    stride_l,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    scale,
    eps,
):
    row_offs = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask, col_offs = row_offs < n_rows, tl.arange(0, BLOCK_E)
    col_mask = col_offs < E
    mask_2d = row_mask[:, None] & col_mask[None, :]
    logits = tl.load(logits_ptr + row_offs[:, None] * stride_l + col_offs[None, :], mask=mask_2d, other=0.0).to(
        tl.float32
    )
    bias = tl.load(bias_ptr + col_offs, mask=col_mask, other=0.0).to(tl.float32)
    scores = tl.sigmoid(logits)
    biased = tl.where(mask_2d, scores + bias[None, :], -float("inf"))

    score_sum = tl.zeros((ROWS_PER_CTA,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        idx = tl.argmax(biased, axis=1)
        sel = tl.sum(tl.where(col_offs[None, :] == idx[:, None], scores, 0.0), axis=1)
        biased = tl.where(col_offs[None, :] == idx[:, None], -float("inf"), biased)
        tl.store(indices_ptr + row_offs * TOP_K + k, idx.to(tl.int64), mask=row_mask)
        tl.store(sel_scores_ptr + row_offs * TOP_K + k, sel, mask=row_mask)
        score_sum += sel

    denom = score_sum + eps
    tl.store(denom_ptr + row_offs, denom, mask=row_mask)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = row_mask[:, None] & (k_offs[None, :] < TOP_K)
    sel_all = tl.load(sel_scores_ptr + row_offs[:, None] * TOP_K + k_offs[None, :], mask=k_mask, other=0.0)
    tl.store(
        weights_ptr + row_offs[:, None] * TOP_K + k_offs[None, :], sel_all * (scale / denom)[:, None], mask=k_mask
    )


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_topk_router_bwd_kernel(
    dweights_ptr,
    indices_ptr,
    sel_scores_ptr,
    denom_ptr,
    dlogits_ptr,
    n_rows,
    stride_dl,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    scale,
):
    row_offs = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask, k_offs = row_offs < n_rows, tl.arange(0, BLOCK_K)
    k_mask = row_mask[:, None] & (k_offs[None, :] < TOP_K)
    dw = tl.load(dweights_ptr + row_offs[:, None] * TOP_K + k_offs[None, :], mask=k_mask, other=0.0).to(tl.float32)
    s = tl.load(sel_scores_ptr + row_offs[:, None] * TOP_K + k_offs[None, :], mask=k_mask, other=0.0).to(tl.float32)
    idx = tl.load(indices_ptr + row_offs[:, None] * TOP_K + k_offs[None, :], mask=k_mask, other=0).to(tl.int64)
    inv_denom = 1.0 / tl.load(denom_ptr + row_offs, mask=row_mask, other=1.0).to(tl.float32)
    ds = scale * (dw * inv_denom[:, None] - tl.sum(dw * s, axis=1)[:, None] * (inv_denom * inv_denom)[:, None])
    tl.store(dlogits_ptr + row_offs[:, None] * stride_dl + idx, ds * s * (1.0 - s), mask=k_mask)


class _FusedSigmoidTopKRouter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, bias, top_k: int, routed_scaling_factor: float, eps: float):
        n_rows, E = logits.shape
        ROWS_PER_CTA = 4 if E <= 128 else 1
        weights = torch.empty((n_rows, top_k), device=logits.device, dtype=torch.float32)
        indices = torch.empty((n_rows, top_k), device=logits.device, dtype=torch.int64)
        sel_scores = torch.empty((n_rows, top_k), device=logits.device, dtype=torch.float32)
        denom = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
        _sigmoid_topk_router_fwd_kernel[(triton.cdiv(n_rows, ROWS_PER_CTA),)](
            logits,
            bias,
            weights,
            indices,
            sel_scores,
            denom,
            n_rows,
            logits.stride(0),
            E=E,
            TOP_K=top_k,
            BLOCK_E=triton.next_power_of_2(E),
            BLOCK_K=triton.next_power_of_2(top_k),
            ROWS_PER_CTA=ROWS_PER_CTA,
            scale=float(routed_scaling_factor),
            eps=float(eps),
            num_warps=4,
        )
        ctx.save_for_backward(indices, sel_scores, denom)
        ctx.top_k, ctx.E, ctx.logits_dtype, ctx.scale = top_k, E, logits.dtype, float(routed_scaling_factor)
        ctx.mark_non_differentiable(indices)
        return weights, indices

    @staticmethod
    def backward(ctx, dweights: torch.Tensor, dindices: torch.Tensor | None):
        indices, sel_scores, denom = ctx.saved_tensors
        n_rows = indices.shape[0]
        dlogits = torch.zeros((n_rows, ctx.E), device=indices.device, dtype=ctx.logits_dtype)
        if n_rows > 0:
            _sigmoid_topk_router_bwd_kernel[(triton.cdiv(n_rows, 4),)](
                dweights.contiguous(),
                indices,
                sel_scores,
                denom,
                dlogits,
                n_rows,
                dlogits.stride(0),
                TOP_K=ctx.top_k,
                BLOCK_K=triton.next_power_of_2(ctx.top_k),
                ROWS_PER_CTA=4,
                scale=ctx.scale,
                num_warps=4,
            )
        return dlogits, None, None, None, None


def fused_sigmoid_topk_router(
    logits: torch.Tensor, bias: torch.Tensor, top_k: int, routed_scaling_factor: float, eps: float = 1e-20
) -> tuple[torch.Tensor, torch.Tensor]:
    E = logits.shape[-1]
    if (
        inkling2_fused_enabled()
        and logits.is_cuda
        and bias.is_cuda
        and logits.dim() == 2
        and bias.dim() == 1
        and bias.shape[0] == E
        and 1 <= E <= _ROUTER_MAX_EXPERTS
        and 1 <= top_k <= min(E, _ROUTER_MAX_TOP_K)
        and logits.shape[0] > 0
    ):
        return _FusedSigmoidTopKRouter.apply(logits, bias, int(top_k), float(routed_scaling_factor), float(eps))
    scores = torch.sigmoid(logits)
    indices = torch.topk(scores + bias, top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    return (weights / (weights.sum(dim=-1, keepdim=True) + eps)) * routed_scaling_factor, indices
