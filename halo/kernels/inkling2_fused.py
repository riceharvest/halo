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
    h_ptr,
    m_ptr,
    out_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    n_rows,
    H: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    side = tl.program_id(1)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    src_ptr = h_ptr if side == 0 else m_ptr
    rstd_ptr = rstd_h_ptr if side == 0 else rstd_m_ptr
    x = tl.load(src_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    out_off = row * (2 * H) + side * H + cols
    tl.store(out_ptr + out_off, (x * rstd).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rms_norm_cat_bwd_kernel(
    h_ptr,
    m_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    dout_ptr,
    dh_ptr,
    dm_ptr,
    n_rows,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    side = tl.program_id(1)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    src_ptr = h_ptr if side == 0 else m_ptr
    rstd_ptr = rstd_h_ptr if side == 0 else rstd_m_ptr
    dst_ptr = dh_ptr if side == 0 else dm_ptr
    x = tl.load(src_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    g = tl.load(dout_ptr + row * (2 * H) + side * H + cols, mask=mask, other=0.0).to(tl.float32)
    x_hat = x * rstd
    dot = tl.sum(g * x_hat, axis=0) / H
    dx = rstd * (g - x_hat * dot)
    tl.store(dst_ptr + row * H + cols, dx.to(dst_ptr.dtype.element_ty), mask=mask)


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype):
        shape = hidden_states.shape
        H = shape[-1]
        h_2d = hidden_states.contiguous().view(-1, H)
        m_2d = message.contiguous().view(-1, H)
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
        ctx.shape = shape
        ctx.H = H
        ctx.block_h = block_h
        return out.view(*shape[:-1], 2 * H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, m_2d, rstd_h, rstd_m = ctx.saved_tensors
        n_rows = h_2d.shape[0]
        H = ctx.H
        dout_2d = grad_out.contiguous().view(n_rows, 2 * H)
        dh = torch.empty_like(h_2d)
        dm = torch.empty_like(m_2d)
        if n_rows > 0:
            _dual_rms_norm_cat_bwd_kernel[(n_rows, 2)](
                h_2d, m_2d, rstd_h, rstd_m, dout_2d, dh, dm, n_rows, H=H, BLOCK_H=ctx.block_h
            )
        return dh.view(ctx.shape), dm.view(ctx.shape), None, None


def fused_dual_rms_norm_cat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``torch.cat([rms_norm(hidden_states.float()), rms_norm(message.float())], dim=-1).to(out_dtype)``."""
    H = hidden_states.shape[-1]
    if (
        inkling2_fused_enabled()
        and hidden_states.is_cuda
        and message.is_cuda
        and hidden_states.shape == message.shape
        and H <= _MAX_FUSED_HIDDEN
    ):
        return _FusedDualRMSNormCat.apply(hidden_states, message, float(eps), out_dtype)
    h_f, m_f = hidden_states.float(), message.float()
    h_n = F.rms_norm(h_f, (H,), None, eps)
    m_n = F.rms_norm(m_f, (H,), None, eps)
    return torch.cat([h_n, m_n], dim=-1).to(out_dtype)


# ---------------------------------------------------------------------------
# 2. Fused message-gate mix: (1 - tanh(f)) * h + tanh(m) * msg
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elements"])
def _message_gate_mix_fwd_kernel(
    h_ptr,
    msg_ptr,
    f_ptr,
    m_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    out = (1.0 - f) * h + g * msg
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _message_gate_mix_bwd_kernel(
    h_ptr,
    msg_ptr,
    f_ptr,
    m_ptr,
    dout_ptr,
    dh_ptr,
    dmsg_ptr,
    df_ptr,
    dm_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dh = dout * (1.0 - f)
    dmsg = dout * g
    df = -dout * h * (1.0 - f * f)
    dm = dout * msg * (1.0 - g * g)
    tl.store(dh_ptr + offs, dh.to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dmsg_ptr + offs, dmsg.to(dmsg_ptr.dtype.element_ty), mask=mask)
    tl.store(df_ptr + offs, df.to(df_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + offs, dm.to(dm_ptr.dtype.element_ty), mask=mask)


class _FusedMessageGateMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logits: torch.Tensor,
        message_logits: torch.Tensor,
    ) -> torch.Tensor:
        h = hidden_states.contiguous()
        msg = message.contiguous()
        f = forget_logits.contiguous()
        m = message_logits.contiguous()
        n_elements = h.numel()
        out = torch.empty(h.shape, device=h.device, dtype=torch.float32)
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, _MIX_BLOCK),)
            _message_gate_mix_fwd_kernel[grid](h, msg, f, m, out, n_elements, BLOCK=_MIX_BLOCK)
        ctx.save_for_backward(h, msg, f, m)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h, msg, f, m = ctx.saved_tensors
        dout = grad_out.contiguous()
        n_elements = h.numel()
        dh = torch.empty_like(h)
        dmsg = torch.empty_like(msg)
        df = torch.empty_like(f)
        dm = torch.empty_like(m)
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, _MIX_BLOCK),)
            _message_gate_mix_bwd_kernel[grid](h, msg, f, m, dout, dh, dmsg, df, dm, n_elements, BLOCK=_MIX_BLOCK)
        return dh, dmsg, df, dm


def fused_message_gate_mix(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> torch.Tensor:
    """``(1 - tanh(forget_logits.float())) * hidden_states.float() + tanh(message_logits.float()) * message.float()``."""
    if (
        inkling2_fused_enabled()
        and hidden_states.is_cuda
        and hidden_states.shape == message.shape == forget_logits.shape == message_logits.shape
    ):
        return _FusedMessageGateMix.apply(hidden_states, message, forget_logits, message_logits)
    forget_gate = torch.tanh(forget_logits.float())
    message_gate = torch.tanh(message_logits.float())
    return (1 - forget_gate) * hidden_states.float() + message_gate * message.float()


# ---------------------------------------------------------------------------
# 3. Fused block/message attention residual (unweighted RMSNorm + block attn)
# ---------------------------------------------------------------------------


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
    n = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    nk = n * K + k
    if k == K_prev:
        x = tl.load(p_ptr + n * H + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(b_ptr + (n * K_prev + k) * H + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(rstd_ptr + nk, rstd)
    x_hat = x * rstd
    for q in range(0, Q):
        qv = tl.load(q_ptr + q * H + cols, mask=mask, other=0.0).to(tl.float32)
        score = tl.sum(x_hat * qv, axis=0) * scale
        tl.store(scores_ptr + nk * Q + q, score)


@triton.jit(do_not_specialize=["n_tokens", "K", "K_prev", "Q"])
def _bar_fwd_out_kernel(
    b_ptr,
    p_ptr,
    rstd_ptr,
    w_ptr,
    out_ptr,
    n_tokens,
    K,
    K_prev,
    Q,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1).to(tl.int64)
    h0 = tl.program_id(2).to(tl.int64) * BLOCK_H
    cols = h0 + tl.arange(0, BLOCK_H)
    mask = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in range(0, K):
        nk = n * K + k
        w = tl.load(w_ptr + nk * Q + q)
        rstd = tl.load(rstd_ptr + nk)
        if k == K_prev:
            x = tl.load(p_ptr + n * H + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(b_ptr + (n * K_prev + k) * H + cols, mask=mask, other=0.0).to(tl.float32)
        acc += (w * rstd) * x
    tl.store(out_ptr + (n * Q + q) * H + cols, acc, mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "K", "K_prev", "Q"])
def _bar_bwd_dw_kernel(
    b_ptr,
    p_ptr,
    rstd_ptr,
    dout_ptr,
    dw_ptr,
    n_tokens,
    K,
    K_prev,
    Q,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    nk = n * K + k
    if k == K_prev:
        x = tl.load(p_ptr + n * H + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(b_ptr + (n * K_prev + k) * H + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + nk)
    x_hat = x * rstd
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
    n = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    nk = n * K + k
    if k == K_prev:
        x = tl.load(p_ptr + n * H + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(b_ptr + (n * K_prev + k) * H + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + nk)
    x_hat = x * rstd
    g_xhat = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for q in range(0, Q):
        w = tl.load(w_ptr + nk * Q + q)
        ds = tl.load(ds_ptr + nk * Q + q)
        g = tl.load(dout_ptr + (n * Q + q) * H + cols, mask=mask, other=0.0).to(tl.float32)
        qv = tl.load(q_ptr + q * H + cols, mask=mask, other=0.0).to(tl.float32)
        g_xhat += w * g + ds * qv
    dot = tl.sum(g_xhat * x_hat, axis=0) / H
    dx = rstd * (g_xhat - x_hat * dot)
    if k == K_prev:
        tl.store(dp_ptr + n * H + cols, dx.to(dp_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(db_ptr + (n * K_prev + k) * H + cols, dx.to(db_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "K", "K_prev", "Q", "n_splits"])
def _bar_bwd_dq_partial_kernel(
    b_ptr,
    p_ptr,
    rstd_ptr,
    ds_ptr,
    partial_ptr,
    n_rows,
    K,
    K_prev,
    Q,
    n_splits,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    split = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1).to(tl.int64)
    h0 = tl.program_id(2).to(tl.int64) * BLOCK_H
    cols = h0 + tl.arange(0, BLOCK_H)
    mask = cols < H
    chunk = tl.cdiv(n_rows, n_splits)
    start = split * chunk
    end = tl.minimum(start + chunk, n_rows)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for nk in range(start, end):
        n = nk // K
        k = nk - n * K
        ds = tl.load(ds_ptr + nk * Q + q)
        rstd = tl.load(rstd_ptr + nk)
        if k == K_prev:
            x = tl.load(p_ptr + n * H + cols, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(b_ptr + (n * K_prev + k) * H + cols, mask=mask, other=0.0).to(tl.float32)
        acc += (ds * rstd) * x
    tl.store(partial_ptr + (split * Q + q) * H + cols, acc, mask=mask)


class _FusedBlockAttnResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor | None,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        has_partial = partial_block_states is not None
        lead_shape = block_states.shape[:-2]
        K_prev, H = block_states.shape[-2], block_states.shape[-1]
        K = K_prev + 1 if has_partial else K_prev
        Q = queries.shape[0]
        b_3d = block_states.contiguous().view(-1, K_prev, H)
        N = b_3d.shape[0]
        p_2d = partial_block_states.contiguous().view(N, H) if has_partial else b_3d.view(-1, H)
        q_2d = queries.contiguous().view(Q, H)
        scale = 1.0 / math.sqrt(H)
        block_h = triton.next_power_of_2(H)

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
        if has_partial:
            ctx.save_for_backward(b_3d, p_2d, q_2d, rstd, weights)
        else:
            ctx.save_for_backward(b_3d, q_2d, rstd, weights)
        ctx.lead_shape = lead_shape
        ctx.K = K
        ctx.K_prev = K_prev
        ctx.has_partial = has_partial
        ctx.scale = scale
        ctx.block_h = block_h
        ctx.orig_q_dtype = queries.dtype
        return out.view(*lead_shape, Q, H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_partial:
            b_3d, p_2d, q_2d, rstd, weights = ctx.saved_tensors
        else:
            b_3d, q_2d, rstd, weights = ctx.saved_tensors
            p_2d = b_3d.view(-1, b_3d.shape[2])
        N, H = b_3d.shape[0], b_3d.shape[2]
        K, K_prev = ctx.K, ctx.K_prev
        Q = q_2d.shape[0]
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
                    b_3d, p_2d, q_2d, rstd, weights, ds, dout_3d, db, dp, N, K, K_prev, Q, H=H, BLOCK_H=ctx.block_h, num_warps=8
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

        db_out = db.view(*ctx.lead_shape, K_prev, H) if (ctx.needs_input_grad[0] and db is not None) else None
        dp_out = dp.view(*ctx.lead_shape, H) if (ctx.has_partial and ctx.needs_input_grad[1] and dp is not None) else None
        return db_out, dp_out, dq, None


def fused_block_attn_residual(stacked_states: torch.Tensor, queries: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused unweighted RMSNorm + block-axis attention residual. Returns fp32 ``[..., Q, H]``."""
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
    normed = F.rms_norm(stacked_states.float(), (H,), None, eps)
    q = queries.float()
    weights = (normed @ q.T * (H**-0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def fused_block_attn_residual_pair(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Zero-cat fused Attention Residuals over ``block_states [..., K-1, H]`` and ``partial_block_states [..., H]``."""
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
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2)
    normed = F.rms_norm(stacked_states.float(), (H,), None, eps)
    q = queries.float()
    weights = (normed @ q.T * (H**-0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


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
def _dyn_short_conv_fwd_kernel(
    x_ptr,
    ws_ptr,
    wd_ptr,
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
        x_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
        mask=t_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc = x0

    if HAS_POS:
        pos = tl.load(pos_ptr + b * pos_stride_b + t_offs, mask=t_mask, other=0)

    wd_base = (b_s + t_offs) * (NUM_HEADS * K) + head * K
    for l in tl.static_range(K):
        ws = tl.load(ws_ptr + l * H + h_offs, mask=d_mask, other=0.0).to(tl.float32)
        wd = tl.load(wd_ptr + wd_base + l, mask=t_mask, other=0.0).to(tl.float32)
        if l == 0:
            if HAS_POS:
                valid = t_mask & (pos >= 0)
            else:
                valid = t_mask
            acc += tl.where(valid[:, None], (ws[None, :] + wd[:, None]) * x0, 0.0)
        else:
            t_src = t_offs - l
            valid = t_mask & (t_src >= 0)
            if HAS_POS:
                valid = valid & (pos >= l)
            x_lag = tl.load(
                x_ptr + (b_s + t_src)[:, None] * H + h_offs[None, :],
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.where(valid[:, None], (ws[None, :] + wd[:, None]) * x_lag, 0.0)

    out = acc * scale
    tl.store(
        out_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=t_mask[:, None] & d_mask[None, :],
    )


@triton.jit(do_not_specialize=["B", "S", "pos_stride_b"])
def _dyn_short_conv_bwd_dx_kernel(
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

    for l in tl.static_range(K):
        ws = tl.load(ws_ptr + l * H + h_offs, mask=d_mask, other=0.0).to(tl.float32)
        t_dst = t_offs + l
        valid = t_mask & (t_dst < S)
        if HAS_POS:
            pos_dst = tl.load(pos_ptr + b * pos_stride_b + t_dst, mask=valid, other=0)
            valid = valid & (pos_dst >= l)
        wd_dst = tl.load(
            wd_ptr + (b_s + t_dst) * (NUM_HEADS * K) + head * K + l,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        if l == 0:
            acc += tl.where(valid[:, None], (ws[None, :] + wd_dst[:, None]) * g0, 0.0)
        else:
            g_dst = (
                tl.load(
                    dout_ptr + (b_s + t_dst)[:, None] * H + h_offs[None, :],
                    mask=valid[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                * scale
            )
            acc += tl.where(valid[:, None], (ws[None, :] + wd_dst[:, None]) * g_dst, 0.0)

    tl.store(
        dx_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
        acc.to(dx_ptr.dtype.element_ty),
        mask=t_mask[:, None] & d_mask[None, :],
    )


@triton.jit(do_not_specialize=["B", "S", "pos_stride_b", "n_t_splits"])
def _dyn_short_conv_bwd_dw_kernel(
    x_ptr,
    dout_ptr,
    pos_ptr,
    dwd_ptr,
    partial_ws_ptr,
    B,
    S,
    pos_stride_b,
    n_t_splits,
    scale,
    H: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    HAS_POS: tl.constexpr,
    STORE_DWD: tl.constexpr,
    STORE_DWS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    split_global = tl.program_id(0).to(tl.int64)
    b = split_global // n_t_splits
    t_split = split_global % n_t_splits
    head = tl.program_id(1).to(tl.int64)
    lag = tl.program_id(2).to(tl.int64)

    chunk = tl.cdiv(S, n_t_splits)
    t_start = t_split * chunk
    t_end = tl.minimum(t_start + chunk, S)

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < HEAD_DIM
    h_offs = head * HEAD_DIM + d_offs
    b_s = b * S

    acc_ws = tl.zeros((BLOCK_D,), dtype=tl.float32)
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
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            * scale
        )
        x_lag = tl.load(
            x_ptr + (b_s + t_src)[:, None] * H + h_offs[None, :],
            mask=valid[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        prod = tl.where(valid[:, None] & d_mask[None, :], g * x_lag, 0.0)
        if STORE_DWD:
            dwd_val = tl.sum(prod, axis=1)
            tl.store(
                dwd_ptr + (b_s + t_offs) * (NUM_HEADS * K) + head * K + lag,
                dwd_val.to(dwd_ptr.dtype.element_ty),
                mask=t_mask,
            )
        if STORE_DWS:
            acc_ws += tl.sum(prod, axis=0)
        t0 += BLOCK_T

    if STORE_DWS:
        tl.store(partial_ws_ptr + (split_global * K + lag) * H + h_offs, acc_ws, mask=d_mask)


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
        position_ids: torch.Tensor | None,
        scale: float,
    ) -> torch.Tensor:
        x = hidden_states.contiguous()
        ws = static_weight.contiguous()
        wd = dynamic_weights.contiguous()
        B, S, H = x.shape
        K = ws.shape[0]
        num_heads = wd.shape[2]
        head_dim = H // num_heads
        pos, pos_stride_b = _normalize_position_ids(position_ids, B, S)
        has_pos = pos is not None

        out = torch.empty_like(x)
        if B > 0 and S > 0 and H > 0:
            block_d = min(128, triton.next_power_of_2(head_dim))
            block_t = 16
            n_d_blocks = triton.cdiv(head_dim, block_d)
            pos_arg = pos if has_pos else x
            grid = (triton.cdiv(S, block_t), B * num_heads * n_d_blocks)
            _dyn_short_conv_fwd_kernel[grid](
                x,
                ws,
                wd,
                pos_arg,
                out,
                B,
                S,
                pos_stride_b,
                scale,
                H=H,
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                K=K,
                HAS_POS=has_pos,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
            )

        ctx.save_for_backward(x, ws, wd, pos)
        ctx.pos_stride_b = pos_stride_b
        ctx.scale = scale
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.K = K
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, ws, wd, pos = ctx.saved_tensors
        dout = grad_out.contiguous()
        B, S, H = x.shape
        K = ctx.K
        num_heads = ctx.num_heads
        head_dim = ctx.head_dim
        has_pos = pos is not None
        pos_arg = pos if has_pos else x
        scale = ctx.scale

        needs_x = ctx.needs_input_grad[0]
        needs_ws = ctx.needs_input_grad[1]
        needs_wd = ctx.needs_input_grad[2]

        dx = None
        if needs_x:
            dx = torch.empty_like(x)
            if B > 0 and S > 0 and H > 0:
                block_d = min(128, triton.next_power_of_2(head_dim))
                block_t = 16
                n_d_blocks = triton.cdiv(head_dim, block_d)
                grid = (triton.cdiv(S, block_t), B * num_heads * n_d_blocks)
                _dyn_short_conv_bwd_dx_kernel[grid](
                    dout,
                    ws,
                    wd,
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
                    HAS_POS=has_pos,
                    BLOCK_T=block_t,
                    BLOCK_D=block_d,
                )

        dws = None
        dwd = None
        if needs_ws or needs_wd:
            if B > 0 and S > 0 and H > 0:
                n_t_splits = _short_conv_t_splits(B, S)
                n_total_splits = B * n_t_splits
                block_d = triton.next_power_of_2(head_dim)
                block_t = max(4, min(32, 2048 // block_d))
                dwd_buf = torch.empty_like(wd) if needs_wd else x
                partial_ws = (
                    torch.empty((n_total_splits, K, H), device=x.device, dtype=torch.float32) if needs_ws else x
                )
                grid = (n_total_splits, num_heads, K)
                _dyn_short_conv_bwd_dw_kernel[grid](
                    x,
                    dout,
                    pos_arg,
                    dwd_buf,
                    partial_ws,
                    B,
                    S,
                    ctx.pos_stride_b,
                    n_t_splits,
                    scale,
                    H=H,
                    NUM_HEADS=num_heads,
                    HEAD_DIM=head_dim,
                    K=K,
                    HAS_POS=has_pos,
                    STORE_DWD=needs_wd,
                    STORE_DWS=needs_ws,
                    BLOCK_T=block_t,
                    BLOCK_D=block_d,
                )
                if needs_wd:
                    dwd = dwd_buf
                if needs_ws:
                    dws = partial_ws.sum(dim=0).to(ws.dtype)
            else:
                if needs_wd:
                    dwd = torch.zeros_like(wd)
                if needs_ws:
                    dws = torch.zeros_like(ws)

        return dx, dws, dwd, None, None


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Causal dynamic short convolution + ``position_ids`` crossing-tap masking + residual + output scale.

    ``hidden_states``: ``[B, S, H]``.
    ``static_weight``: ``[K, H]`` where index ``l`` weights ``x[t - l]``.
    ``dynamic_weights``: ``[B, S, num_heads, K]`` (or ``[B, S, num_heads, 1, K]``).
    ``position_ids``: optional ``[1, S]``, ``[B, S]``, or ``[S]`` token positions; taps with ``pos < lag`` are zeroed.
    """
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
        return _FusedDynamicShortConv.apply(hidden_states, static_weight, dw, position_ids, float(scale))

    input_dtype = hidden_states.dtype
    dw_f = dw.float().view(B, S, num_heads, 1, K)
    weights = static_weight.float().T.view(num_heads, -1, K) + dw_f
    if position_ids is not None:
        pos = position_ids.view(-1, S)
        reach = pos[:, :, None] >= torch.arange(K, device=pos.device)
        weights = weights * reach[:, :, None, None, :]
    weights = weights.flip(-1)

    residual = hidden_states.float()
    context = residual * conv_mask[:, :, None] if conv_mask is not None else residual
    context = F.pad(context.transpose(1, 2), (K - 1, 0))
    windows = context.unfold(-1, K, 1).transpose(1, 2).reshape(B, S, num_heads, -1, K)
    out = (windows * weights).sum(-1).reshape(B, S, H)
    return ((out + residual) * scale).to(input_dtype)


# ---------------------------------------------------------------------------
# 5. Fused static short convolution (causal + position_ids + residual + scale)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["B", "S", "pos_stride_b"])
def _static_short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    pos_ptr,
    out_ptr,
    B,
    S,
    pos_stride_b,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n_h_blocks: tl.constexpr = tl.cdiv(H, BLOCK_H)
    t_block = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1).to(tl.int64)
    h_block = pid1 % n_h_blocks
    b = pid1 // n_h_blocks

    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < S
    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < H
    b_s = b * S

    x0 = tl.load(
        x_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
        mask=t_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc = x0

    if HAS_BIAS:
        bias_v = tl.load(b_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        acc += bias_v[None, :]

    if HAS_POS:
        pos = tl.load(pos_ptr + b * pos_stride_b + t_offs, mask=t_mask, other=0)

    for l in tl.static_range(K):
        w = tl.load(w_ptr + h_offs * K + (K - 1 - l), mask=h_mask, other=0.0).to(tl.float32)
        if l == 0:
            if HAS_POS:
                valid = t_mask & (pos >= 0)
            else:
                valid = t_mask
            acc += tl.where(valid[:, None], w[None, :] * x0, 0.0)
        else:
            t_src = t_offs - l
            valid = t_mask & (t_src >= 0)
            if HAS_POS:
                valid = valid & (pos >= l)
            x_lag = tl.load(
                x_ptr + (b_s + t_src)[:, None] * H + h_offs[None, :],
                mask=valid[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.where(valid[:, None], w[None, :] * x_lag, 0.0)

    out = acc * scale
    tl.store(
        out_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=t_mask[:, None] & h_mask[None, :],
    )


@triton.jit(do_not_specialize=["B", "S", "pos_stride_b"])
def _static_short_conv_bwd_dx_kernel(
    dout_ptr,
    w_ptr,
    pos_ptr,
    dx_ptr,
    B,
    S,
    pos_stride_b,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n_h_blocks: tl.constexpr = tl.cdiv(H, BLOCK_H)
    t_block = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1).to(tl.int64)
    h_block = pid1 % n_h_blocks
    b = pid1 // n_h_blocks

    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < S
    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < H
    b_s = b * S

    g0 = (
        tl.load(
            dout_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
            mask=t_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        * scale
    )
    acc = g0

    for l in tl.static_range(K):
        w = tl.load(w_ptr + h_offs * K + (K - 1 - l), mask=h_mask, other=0.0).to(tl.float32)
        t_dst = t_offs + l
        valid = t_mask & (t_dst < S)
        if HAS_POS:
            pos_dst = tl.load(pos_ptr + b * pos_stride_b + t_dst, mask=valid, other=0)
            valid = valid & (pos_dst >= l)
        if l == 0:
            acc += tl.where(valid[:, None], w[None, :] * g0, 0.0)
        else:
            g_dst = (
                tl.load(
                    dout_ptr + (b_s + t_dst)[:, None] * H + h_offs[None, :],
                    mask=valid[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                * scale
            )
            acc += tl.where(valid[:, None], w[None, :] * g_dst, 0.0)

    tl.store(
        dx_ptr + (b_s + t_offs)[:, None] * H + h_offs[None, :],
        acc.to(dx_ptr.dtype.element_ty),
        mask=t_mask[:, None] & h_mask[None, :],
    )


@triton.jit(do_not_specialize=["B", "S", "pos_stride_b", "n_t_splits"])
def _static_short_conv_bwd_dw_kernel(
    x_ptr,
    dout_ptr,
    pos_ptr,
    partial_w_ptr,
    partial_b_ptr,
    B,
    S,
    pos_stride_b,
    n_t_splits,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    HAS_POS: tl.constexpr,
    STORE_DW: tl.constexpr,
    STORE_DB: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    split_global = tl.program_id(0).to(tl.int64)
    b = split_global // n_t_splits
    t_split = split_global % n_t_splits
    h_block = tl.program_id(1).to(tl.int64)
    lag = tl.program_id(2).to(tl.int64)

    chunk = tl.cdiv(S, n_t_splits)
    t_start = t_split * chunk
    t_end = tl.minimum(t_start + chunk, S)

    h_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < H
    b_s = b * S

    acc_w = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_H,), dtype=tl.float32)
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
                mask=t_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            * scale
        )
        if STORE_DW:
            x_lag = tl.load(
                x_ptr + (b_s + t_src)[:, None] * H + h_offs[None, :],
                mask=valid[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_w += tl.sum(tl.where(valid[:, None], g * x_lag, 0.0), axis=0)
        if STORE_DB and lag == 0:
            acc_b += tl.sum(tl.where(t_mask[:, None], g, 0.0), axis=0)
        t0 += BLOCK_T

    if STORE_DW:
        tl.store(partial_w_ptr + (split_global * K + (K - 1 - lag)) * H + h_offs, acc_w, mask=h_mask)
    if STORE_DB and lag == 0:
        tl.store(partial_b_ptr + split_global * H + h_offs, acc_b, mask=h_mask)


class _FusedStaticShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        scale: float,
    ) -> torch.Tensor:
        x = hidden_states.contiguous()
        w = weight.contiguous()
        b_tensor = bias.contiguous() if bias is not None else None
        B, S, H = x.shape
        K = w.shape[1]
        pos, pos_stride_b = _normalize_position_ids(position_ids, B, S)
        has_pos = pos is not None
        has_bias = b_tensor is not None

        out = torch.empty_like(x)
        if B > 0 and S > 0 and H > 0:
            block_h = _SHORT_CONV_STATIC_BLOCK_H
            block_t = _SHORT_CONV_STATIC_BLOCK_T
            n_h_blocks = triton.cdiv(H, block_h)
            grid = (triton.cdiv(S, block_t), B * n_h_blocks)
            _static_short_conv_fwd_kernel[grid](
                x,
                w,
                b_tensor if has_bias else x,
                pos if has_pos else x,
                out,
                B,
                S,
                pos_stride_b,
                scale,
                H=H,
                K=K,
                HAS_BIAS=has_bias,
                HAS_POS=has_pos,
                BLOCK_T=block_t,
                BLOCK_H=block_h,
            )

        ctx.save_for_backward(x, w, pos)
        ctx.has_bias = has_bias
        ctx.bias_dtype = b_tensor.dtype if has_bias else None
        ctx.pos_stride_b = pos_stride_b
        ctx.scale = scale
        ctx.K = K
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w, pos = ctx.saved_tensors
        dout = grad_out.contiguous()
        B, S, H = x.shape
        K = ctx.K
        has_pos = pos is not None
        pos_arg = pos if has_pos else x
        scale = ctx.scale

        needs_x = ctx.needs_input_grad[0]
        needs_w = ctx.needs_input_grad[1]
        needs_b = ctx.has_bias and ctx.needs_input_grad[2]

        dx = None
        if needs_x:
            dx = torch.empty_like(x)
            if B > 0 and S > 0 and H > 0:
                block_h = _SHORT_CONV_STATIC_BLOCK_H
                block_t = _SHORT_CONV_STATIC_BLOCK_T
                n_h_blocks = triton.cdiv(H, block_h)
                grid = (triton.cdiv(S, block_t), B * n_h_blocks)
                _static_short_conv_bwd_dx_kernel[grid](
                    dout,
                    w,
                    pos_arg,
                    dx,
                    B,
                    S,
                    ctx.pos_stride_b,
                    scale,
                    H=H,
                    K=K,
                    HAS_POS=has_pos,
                    BLOCK_T=block_t,
                    BLOCK_H=block_h,
                )

        dw = None
        db = None
        if needs_w or needs_b:
            if B > 0 and S > 0 and H > 0:
                n_t_splits = _short_conv_t_splits(B, S)
                n_total_splits = B * n_t_splits
                block_h = _SHORT_CONV_STATIC_BLOCK_H
                block_t = _SHORT_CONV_STATIC_BLOCK_T
                partial_w = (
                    torch.empty((n_total_splits, K, H), device=x.device, dtype=torch.float32) if needs_w else x
                )
                partial_b = (
                    torch.empty((n_total_splits, H), device=x.device, dtype=torch.float32) if needs_b else x
                )
                grid = (n_total_splits, triton.cdiv(H, block_h), K)
                _static_short_conv_bwd_dw_kernel[grid](
                    x,
                    dout,
                    pos_arg,
                    partial_w,
                    partial_b,
                    B,
                    S,
                    ctx.pos_stride_b,
                    n_t_splits,
                    scale,
                    H=H,
                    K=K,
                    HAS_POS=has_pos,
                    STORE_DW=needs_w,
                    STORE_DB=needs_b,
                    BLOCK_T=block_t,
                    BLOCK_H=block_h,
                )
                if needs_w:
                    dw = partial_w.sum(dim=0).T.contiguous().to(w.dtype)
                if needs_b:
                    db = partial_b.sum(dim=0).to(ctx.bias_dtype)
            else:
                if needs_w:
                    dw = torch.zeros_like(w)
                if needs_b:
                    db = torch.zeros((H,), device=x.device, dtype=ctx.bias_dtype)

        return dx, dw, db, None, None


def fused_static_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Causal depthwise static short convolution + optional bias + ``position_ids`` crossing-tap masking + residual + scale.

    ``hidden_states``: ``[B, S, H]``.
    ``weight``: ``[H, K]`` (or ``[H, 1, K]``) in ``Conv1d`` order where ``weight[h, K - 1 - l]`` weights ``x[t - l]``.
    ``bias``: optional ``[H]``.
    ``position_ids``: optional ``[1, S]``, ``[B, S]``, or ``[S]`` token positions; taps with ``pos < lag`` are zeroed.
    """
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
        return _FusedStaticShortConv.apply(hidden_states, w, bias, position_ids, float(scale))

    input_dtype = hidden_states.dtype
    residual = hidden_states.float()
    context = residual * conv_mask[:, :, None] if conv_mask is not None else residual
    context = F.pad(context.transpose(1, 2), (K - 1, 0))
    windows = context.unfold(-1, K, 1).transpose(1, 2)
    if position_ids is not None:
        pos = position_ids.view(-1, S)
        lags = torch.arange(K - 1, -1, -1, device=pos.device)
        reach = (pos[:, :, None] >= lags).unsqueeze(-2)
        windows = windows * reach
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
    row_mask = row_offs < n_rows
    col_offs = tl.arange(0, BLOCK_E)
    col_mask = col_offs < E
    mask_2d = row_mask[:, None] & col_mask[None, :]
    logits = tl.load(logits_ptr + row_offs[:, None] * stride_l + col_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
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
    inv_denom_scale = scale / denom
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = row_mask[:, None] & (k_offs[None, :] < TOP_K)
    sel_all = tl.load(sel_scores_ptr + row_offs[:, None] * TOP_K + k_offs[None, :], mask=k_mask, other=0.0)
    tl.store(weights_ptr + row_offs[:, None] * TOP_K + k_offs[None, :], sel_all * inv_denom_scale[:, None], mask=k_mask)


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
    row_mask = row_offs < n_rows
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = row_mask[:, None] & (k_offs[None, :] < TOP_K)
    dw = tl.load(dweights_ptr + row_offs[:, None] * TOP_K + k_offs[None, :], mask=k_mask, other=0.0).to(tl.float32)
    s = tl.load(sel_scores_ptr + row_offs[:, None] * TOP_K + k_offs[None, :], mask=k_mask, other=0.0).to(tl.float32)
    idx = tl.load(indices_ptr + row_offs[:, None] * TOP_K + k_offs[None, :], mask=k_mask, other=0).to(tl.int64)
    denom = tl.load(denom_ptr + row_offs, mask=row_mask, other=1.0).to(tl.float32)

    dot_dws = tl.sum(dw * s, axis=1)
    inv_denom = 1.0 / denom
    ds = scale * (dw * inv_denom[:, None] - dot_dws[:, None] * (inv_denom * inv_denom)[:, None])
    dl = ds * s * (1.0 - s)
    tl.store(dlogits_ptr + row_offs[:, None] * stride_dl + idx, dl, mask=k_mask)


class _FusedSigmoidTopKRouter(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows, E = logits.shape
        BLOCK_E = triton.next_power_of_2(E)
        BLOCK_K = triton.next_power_of_2(top_k)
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
            BLOCK_E=BLOCK_E,
            BLOCK_K=BLOCK_K,
            ROWS_PER_CTA=ROWS_PER_CTA,
            scale=float(routed_scaling_factor),
            eps=float(eps),
            num_warps=4,
        )
        ctx.save_for_backward(indices, sel_scores, denom)
        ctx.top_k = top_k
        ctx.E = E
        ctx.logits_dtype = logits.dtype
        ctx.scale = float(routed_scaling_factor)
        ctx.mark_non_differentiable(indices)
        return weights, indices

    @staticmethod
    def backward(ctx, dweights: torch.Tensor, dindices: torch.Tensor | None):
        indices, sel_scores, denom = ctx.saved_tensors
        n_rows = indices.shape[0]
        dlogits = torch.zeros((n_rows, ctx.E), device=indices.device, dtype=ctx.logits_dtype)
        if n_rows > 0:
            BLOCK_K = triton.next_power_of_2(ctx.top_k)
            ROWS_PER_CTA = 4
            _sigmoid_topk_router_bwd_kernel[(triton.cdiv(n_rows, ROWS_PER_CTA),)](
                dweights.contiguous(),
                indices,
                sel_scores,
                denom,
                dlogits,
                n_rows,
                dlogits.stride(0),
                TOP_K=ctx.top_k,
                BLOCK_K=BLOCK_K,
                ROWS_PER_CTA=ROWS_PER_CTA,
                scale=ctx.scale,
                num_warps=4,
            )
        return dlogits, None, None, None, None


def fused_sigmoid_topk_router(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``sigmoid(logits)``, ``bias``-steered top-k, gather, renormalization, and ``routed_scaling_factor``."""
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
    weights = weights / (weights.sum(dim=-1, keepdim=True) + eps)
    return weights * routed_scaling_factor, indices
