"""Causal attention in Triton for a head wider than FlashAttention's 256, over native GQA and an optional row mask:
the head dimension is the MMA k-loop, split into four 16-aligned chunks, so no program holds a wider accumulator than
one chunk and no ``S x S`` score matrix is ever materialised. The backward is two passes, one over the query tiles for
dQ and one over the key tiles for dK/dV: a key tile owns its own dK/dV, so the second pass writes them outright instead
of accumulating them into fp32 atomics that a K/V head's query heads contend on."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.log import warn_once

logger = logging.getLogger(__name__)

# ``tl.dot`` takes no operand narrower than this, so a head split into ``CHUNKS`` of these is the narrowest it runs.
MIN_CHUNK = 16
# The head's four chunks: 128 lanes each at Gemma 4's 512-wide global heads, which is the widest ``tcgen05`` tile that
# still leaves room for a pipelined stage beside it in a Blackwell SM's 256 KiB of tensor memory.
CHUNKS = 4
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


class LaunchConfig(NamedTuple):
    rows: int
    keys: int
    warps: int
    stages: int


# One forward program holds ``CHUNKS`` fp32 accumulators of ``rows x chunk``:
# - Hopper (SM90, 228 KiB SMEM, no TMEM limit): ``(32, 64, 8, 2)`` gives 2-stage async pipelining in both forward
#   (32x64) and backward (32x32 after halving keys), measured 10.85 ms vs 15.20 ms (1.40x faster) on H200 at D=512.
# - Blackwell (SM100+, 227 KiB SMEM, 512-col TMEM limit): ``(32, 32, 4, 1)`` stays within 512 TMEM columns in backward.
# - Ampere / default (99 KiB SMEM): ``(32, 32, 4, 1)`` keeps per-warp tile work high on 32x16 backward tiles.
LAUNCH_CONFIGS = {
    9: LaunchConfig(32, 64, 8, 2),
    10: LaunchConfig(32, 32, 4, 1),
}
DEFAULT_LAUNCH_CONFIG = LaunchConfig(32, 32, 4, 1)
_LOG2_E = 1.4426950408889634

# (dtype, device, head dim, chunk, group, rows, keys, warps, stages, masked) of every binary compiled or warmed.
_compiled_variants: set[tuple] = set()


def compiled_variants() -> frozenset[tuple]:
    return frozenset(_compiled_variants)


def launch_config(device: torch.device) -> LaunchConfig:
    if device.type != "cuda":  # Triton's interpreter, which is where the CPU tests run this
        return DEFAULT_LAUNCH_CONFIG
    return LAUNCH_CONFIGS.get(torch.cuda.get_device_capability(device)[0], DEFAULT_LAUNCH_CONFIG)


def backward_config(config: LaunchConfig) -> LaunchConfig:
    """The tile both backward passes run: each holds more accumulator state than a forward program does -- four dQ
    accumulators beside the score and probability tiles in the query pass, four dK and four dV accumulators in the key
    pass -- so each takes half the key tile. Measured on a 99 KiB SM (Ampere), a 32-row program takes 106 KiB for the
    query pass and 135 KiB for the key pass at a 32-key tile, against 43 KiB for the forward, and 86 and 100 KiB at a
    16-key tile. A key pass also walks the ``GROUP`` query heads that read its tile, so its grid is the narrower one."""
    return config._replace(keys=max(config.keys // 2, MIN_CHUNK))


def chunk_width(head_dim: int) -> int:
    """The lanes one accumulator tile spans: a quarter of the head, which is 16-aligned for every width Halo trains."""
    return head_dim // CHUNKS


def wide_head_geometry_reason(heads: int, kv_heads: int, head_dim: int) -> str | None:
    """The part of the gate a warm-up answers without a call: whether the head splits into the kernel's chunks and
    whether its query heads group over its K/V heads."""
    if head_dim <= 0 or head_dim % CHUNKS or chunk_width(head_dim) % MIN_CHUNK:
        return (
            f"head dimension {head_dim} does not split into {CHUNKS} chunks of at least {MIN_CHUNK} lanes, which is one "
            f"accumulator per program"
        )
    if kv_heads < 1 or heads % kv_heads:
        return f"{heads} query heads do not group over {kv_heads} K/V heads"
    return None


def wide_head_flash_decline_reason(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    causal: bool,
) -> str | None:
    """Why the kernel cannot serve this call, or ``None`` when it can. A reason means the caller keeps SDPA, so the
    check is the fast path's whole gate and is reported rather than hidden; the structural rejections come before the
    device one, which is what lets a CPU test reach them."""
    if query.dim() != 4:
        return f"query {tuple(query.shape)} is not [batch, heads, tokens, head_dim]"
    if not causal:
        return "not a causal call"
    if not query.dtype == key.dtype == value.dtype:
        return f"one dtype for Q/K/V, got {query.dtype}, {key.dtype} and {value.dtype}"
    if query.dtype not in SUPPORTED_DTYPES:
        return f"dtype {query.dtype}"
    batch, heads, tokens, head_dim = query.shape
    if key.shape != value.shape:
        return (
            f"key {tuple(key.shape)} and value {tuple(value.shape)} differ: the kernel reads K and V as two tensors of "
            f"the query's width, so a value head of its own has no path here"
        )
    if key.shape[0] != batch or key.shape[2:] != (tokens, head_dim):
        return f"key {tuple(key.shape)} against query {tuple(query.shape)}: this kernel runs self-attention only"
    reason = wide_head_geometry_reason(heads, key.shape[1], head_dim)
    if reason is not None:
        return reason
    if attention_mask is not None:
        if attention_mask.dtype != torch.bool:
            return f"a {attention_mask.dtype} mask, which a score tile cannot read as allowed or not"
        if attention_mask.shape != (batch, 1, tokens, tokens):
            return f"mask {tuple(attention_mask.shape)} against a {(batch, 1, tokens, tokens)} call"
    return None


@triton.jit(do_not_specialize=["n_tokens"])
def _forward_kernel(
    Q,
    K,
    V,
    O,  # noqa: E741
    LSE,
    MASKS,
    scale,
    n_tokens,
    qsb,
    qsh,
    qss,
    ksb,
    ksh,
    kss,
    vsb,
    vsh,
    vss,
    osb,
    osh,
    oss,
    msb,
    mss,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_MASK: tl.constexpr,
    N_CHUNKS: tl.constexpr = 4,
):
    """One program per (query tile, query head, batch row). ``QK^T`` accumulates one ``BM x BN`` fp32 tile over the head
    chunks and ``P@V`` one ``BM x CHUNK`` tile per chunk, so the widest accumulator any program holds is one chunk."""
    block, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    kv_head = head // GROUP
    lane = tl.arange(0, CHUNK)
    tile_keys = tl.arange(0, BN)
    rows = block * BM + tl.arange(0, BM)
    in_rows = rows < n_tokens
    q_base = Q + batch * qsb + head * qsh
    k_base = K + batch * ksb + kv_head * ksh
    v_base = V + batch * vsb + kv_head * vsh
    mask_base = MASKS + batch * msb
    accumulator0 = tl.zeros((BM, CHUNK), tl.float32)
    accumulator1 = tl.zeros((BM, CHUNK), tl.float32)
    accumulator2 = tl.zeros((BM, CHUNK), tl.float32)
    accumulator3 = tl.zeros((BM, CHUNK), tl.float32)
    running_max = tl.full((BM,), -1.0e30, tl.float32)
    running_sum = tl.zeros((BM,), tl.float32)
    # A causal call stops at its own last row (program-id arithmetic, so one binary covers every row length); a masked
    # one takes the mask's word for which keys each query sees, padded rows included.
    end = n_tokens if HAS_MASK else tl.minimum((block + 1) * BM, n_tokens)
    for start in range(0, end, BN):
        keys = start + tile_keys
        in_keys = keys < n_tokens
        if HAS_MASK:
            allowed = tl.load(
                mask_base + rows[:, None] * mss + keys[None, :], mask=in_rows[:, None] & in_keys[None, :], other=0
            )
            allowed = allowed != 0
        else:
            allowed = in_keys[None, :] & (keys[None, :] <= rows[:, None]) & in_rows[:, None]
        scores = tl.zeros((BM, BN), tl.float32)
        for chunk in tl.static_range(0, N_CHUNKS):
            dims = chunk * CHUNK + lane
            query = tl.load(q_base + rows[:, None] * qss + dims[None, :], mask=in_rows[:, None], other=0.0)
            key = tl.load(k_base + keys[:, None] * kss + dims[None, :], mask=in_keys[:, None], other=0.0)
            # An fp32 call would otherwise take tf32's 10-bit mantissa on the tensor cores.
            scores = tl.dot(query, tl.trans(key), scores, input_precision="ieee")
        scaled = scores * scale
        new_max = tl.maximum(running_max, tl.max(tl.where(allowed, scaled, -1.0e30), 1))
        decay = tl.exp2(running_max - new_max)
        probabilities = tl.where(allowed, tl.exp2(scaled - new_max[:, None]), 0.0)
        running_sum = running_sum * decay + tl.sum(probabilities, 1)
        weights = probabilities.to(V.dtype.element_ty)
        for chunk in tl.static_range(0, N_CHUNKS):
            dims = chunk * CHUNK + lane
            value = tl.load(v_base + keys[:, None] * vss + dims[None, :], mask=in_keys[:, None], other=0.0)
            if chunk == 0:
                accumulator0 = tl.dot(weights, value, accumulator0 * decay[:, None], input_precision="ieee")
            elif chunk == 1:
                accumulator1 = tl.dot(weights, value, accumulator1 * decay[:, None], input_precision="ieee")
            elif chunk == 2:
                accumulator2 = tl.dot(weights, value, accumulator2 * decay[:, None], input_precision="ieee")
            else:
                accumulator3 = tl.dot(weights, value, accumulator3 * decay[:, None], input_precision="ieee")
        running_max = new_max
    normalizer = tl.maximum(running_sum, 1.0e-20)
    for chunk in tl.static_range(0, N_CHUNKS):
        if chunk == 0:
            output = accumulator0
        elif chunk == 1:
            output = accumulator1
        elif chunk == 2:
            output = accumulator2
        else:
            output = accumulator3
        dims = chunk * CHUNK + lane
        tl.store(
            O + batch * osb + head * osh + rows[:, None] * oss + dims[None, :],
            (output / normalizer[:, None]).to(O.dtype.element_ty),
            mask=in_rows[:, None],
        )
    # A query that sees no key keeps a log2-sum-exp no score reaches, so the backward's probabilities there are zero.
    tl.store(
        LSE + (batch * tl.num_programs(1) + head) * n_tokens + rows,
        tl.where(running_sum > 0, running_max + tl.log2(normalizer), -1.0e30),
        mask=in_rows,
    )


@triton.jit(do_not_specialize=["n_tokens"])
def _backward_query_kernel(
    Q,
    K,
    V,
    O,  # noqa: E741
    LSE,
    MASKS,
    DO,
    DQ,
    DELTA,
    scale,
    qk_scale,
    n_tokens,
    qsb,
    qsh,
    qss,
    ksb,
    ksh,
    kss,
    vsb,
    vsh,
    vss,
    osb,
    osh,
    oss,
    dob,
    doh,
    dos,
    dqb,
    dqh,
    dqs,
    msb,
    mss,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_MASK: tl.constexpr,
    N_CHUNKS: tl.constexpr = 4,
):
    """The adjoint's query half, one program per (query tile, query head, batch row): dQ lands in its own tile and
    ``delta``, the output's dot with its gradient, is published for the key tiles that need it. dK and dV are the other
    pass's, which is why nothing here is scattered or accumulated twice."""
    block, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    kv_head = head // GROUP
    lane = tl.arange(0, CHUNK)
    tile_keys = tl.arange(0, BN)
    rows = block * BM + tl.arange(0, BM)
    in_rows = rows < n_tokens
    q_base = Q + batch * qsb + head * qsh
    k_base = K + batch * ksb + kv_head * ksh
    v_base = V + batch * vsb + kv_head * vsh
    dq_base = DQ + batch * dqb + head * dqh
    mask_base = MASKS + batch * msb
    lse = tl.load(LSE + (batch * tl.num_programs(1) + head) * n_tokens + rows, mask=in_rows, other=0.0)
    # ``delta`` is the output's dot with its gradient over the whole head, so it too sums chunk products.
    delta = tl.zeros((BM,), tl.float32)
    grad_query0 = tl.zeros((BM, CHUNK), tl.float32)
    grad_query1 = tl.zeros((BM, CHUNK), tl.float32)
    grad_query2 = tl.zeros((BM, CHUNK), tl.float32)
    grad_query3 = tl.zeros((BM, CHUNK), tl.float32)
    for chunk in tl.static_range(0, N_CHUNKS):
        dims = chunk * CHUNK + lane
        output = tl.load(
            O + batch * osb + head * osh + rows[:, None] * oss + dims[None, :], mask=in_rows[:, None], other=0.0
        )
        grad_output = tl.load(
            DO + batch * dob + head * doh + rows[:, None] * dos + dims[None, :], mask=in_rows[:, None], other=0.0
        )
        delta += tl.sum(output.to(tl.float32) * grad_output.to(tl.float32), 1)
    tl.store(DELTA + (batch * tl.num_programs(1) + head) * n_tokens + rows, delta, mask=in_rows)
    end = n_tokens if HAS_MASK else tl.minimum((block + 1) * BM, n_tokens)
    for start in range(0, end, BN):
        keys = start + tile_keys
        in_keys = keys < n_tokens
        if HAS_MASK:
            allowed = tl.load(
                mask_base + rows[:, None] * mss + keys[None, :], mask=in_rows[:, None] & in_keys[None, :], other=0
            )
            allowed = allowed != 0
        else:
            allowed = in_keys[None, :] & (keys[None, :] <= rows[:, None]) & in_rows[:, None]
        scores = tl.zeros((BM, BN), tl.float32)
        grad_probabilities = tl.zeros((BM, BN), tl.float32)
        for chunk in tl.static_range(0, N_CHUNKS):
            dims = chunk * CHUNK + lane
            query = tl.load(q_base + rows[:, None] * qss + dims[None, :], mask=in_rows[:, None], other=0.0)
            key = tl.load(k_base + keys[:, None] * kss + dims[None, :], mask=in_keys[:, None], other=0.0)
            value = tl.load(v_base + keys[:, None] * vss + dims[None, :], mask=in_keys[:, None], other=0.0)
            grad_output = tl.load(
                DO + batch * dob + head * doh + rows[:, None] * dos + dims[None, :], mask=in_rows[:, None], other=0.0
            )
            scores = tl.dot(query, tl.trans(key), scores, input_precision="ieee")
            grad_probabilities = tl.dot(grad_output, tl.trans(value), grad_probabilities, input_precision="ieee")
        probabilities = tl.where(allowed, tl.exp2(scores * qk_scale - lse[:, None]), 0.0)
        grad_scores_input = (probabilities * (grad_probabilities - delta[:, None]) * scale).to(K.dtype.element_ty)
        for chunk in tl.static_range(0, N_CHUNKS):
            dims = chunk * CHUNK + lane
            key = tl.load(k_base + keys[:, None] * kss + dims[None, :], mask=in_keys[:, None], other=0.0)
            if chunk == 0:
                grad_query0 = tl.dot(grad_scores_input, key, grad_query0, input_precision="ieee")
            elif chunk == 1:
                grad_query1 = tl.dot(grad_scores_input, key, grad_query1, input_precision="ieee")
            elif chunk == 2:
                grad_query2 = tl.dot(grad_scores_input, key, grad_query2, input_precision="ieee")
            else:
                grad_query3 = tl.dot(grad_scores_input, key, grad_query3, input_precision="ieee")
    for chunk in tl.static_range(0, N_CHUNKS):
        if chunk == 0:
            grad_query = grad_query0
        elif chunk == 1:
            grad_query = grad_query1
        elif chunk == 2:
            grad_query = grad_query2
        else:
            grad_query = grad_query3
        dims = chunk * CHUNK + lane
        tl.store(
            dq_base + rows[:, None] * dqs + dims[None, :],
            grad_query.to(DQ.dtype.element_ty),
            mask=in_rows[:, None],
        )


@triton.jit(do_not_specialize=["n_tokens"])
def _backward_key_value_kernel(
    Q,
    K,
    V,
    LSE,
    MASKS,
    DO,
    DELTA,
    DK,
    DV,
    scale,
    qk_scale,
    n_tokens,
    qsb,
    qsh,
    qss,
    ksb,
    ksh,
    kss,
    vsb,
    vsh,
    vss,
    dob,
    doh,
    dos,
    dkb,
    dkh,
    dks,
    dvb,
    dvh,
    dvs,
    msb,
    mss,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_MASK: tl.constexpr,
    N_CHUNKS: tl.constexpr = 4,
):
    """The adjoint's key half, one program per (key tile, K/V head, batch row): it owns that tile's dK and dV over the
    whole group of query heads that reads it, so both land with one store per head chunk and no atomic. A causal key
    tile is reached only by the query tiles whose last row touches it, and a masked one by every query tile."""
    block, kv_head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lane = tl.arange(0, CHUNK)
    keys = block * BN + tl.arange(0, BN)
    in_keys = keys < n_tokens
    k_base = K + batch * ksb + kv_head * ksh
    v_base = V + batch * vsb + kv_head * vsh
    dk_base = DK + batch * dkb + kv_head * dkh
    dv_base = DV + batch * dvb + kv_head * dvh
    mask_base = MASKS + batch * msb
    heads = tl.num_programs(1) * GROUP
    grad_key0 = tl.zeros((BN, CHUNK), tl.float32)
    grad_key1 = tl.zeros((BN, CHUNK), tl.float32)
    grad_key2 = tl.zeros((BN, CHUNK), tl.float32)
    grad_key3 = tl.zeros((BN, CHUNK), tl.float32)
    grad_value0 = tl.zeros((BN, CHUNK), tl.float32)
    grad_value1 = tl.zeros((BN, CHUNK), tl.float32)
    grad_value2 = tl.zeros((BN, CHUNK), tl.float32)
    grad_value3 = tl.zeros((BN, CHUNK), tl.float32)
    # The first query tile whose last row reaches this key tile, from program-id arithmetic; a masked call takes the
    # mask's word for it and walks every tile.
    first = 0 if HAS_MASK else (block * BN) // BM
    for start in range(first * BM, n_tokens, BM):
        rows = start + tl.arange(0, BM)
        in_rows = rows < n_tokens
        if HAS_MASK:
            allowed = tl.load(
                mask_base + rows[:, None] * mss + keys[None, :], mask=in_rows[:, None] & in_keys[None, :], other=0
            )
            allowed = allowed != 0
        else:
            allowed = in_keys[None, :] & (keys[None, :] <= rows[:, None]) & in_rows[:, None]
        for group in range(0, GROUP):
            head = kv_head * GROUP + group
            position = (batch * heads + head) * n_tokens + rows
            lse = tl.load(LSE + position, mask=in_rows, other=0.0)
            delta = tl.load(DELTA + position, mask=in_rows, other=0.0)
            q_base = Q + batch * qsb + head * qsh
            do_base = DO + batch * dob + head * doh
            scores = tl.zeros((BM, BN), tl.float32)
            grad_probabilities = tl.zeros((BM, BN), tl.float32)
            for chunk in tl.static_range(0, N_CHUNKS):
                dims = chunk * CHUNK + lane
                query = tl.load(q_base + rows[:, None] * qss + dims[None, :], mask=in_rows[:, None], other=0.0)
                key = tl.load(k_base + keys[:, None] * kss + dims[None, :], mask=in_keys[:, None], other=0.0)
                value = tl.load(v_base + keys[:, None] * vss + dims[None, :], mask=in_keys[:, None], other=0.0)
                grad_output = tl.load(do_base + rows[:, None] * dos + dims[None, :], mask=in_rows[:, None], other=0.0)
                scores = tl.dot(query, tl.trans(key), scores, input_precision="ieee")
                grad_probabilities = tl.dot(grad_output, tl.trans(value), grad_probabilities, input_precision="ieee")
            probabilities = tl.where(allowed, tl.exp2(scores * qk_scale - lse[:, None]), 0.0)
            grad_scores = (probabilities * (grad_probabilities - delta[:, None]) * scale).to(Q.dtype.element_ty)
            weights = probabilities.to(DO.dtype.element_ty)
            for chunk in tl.static_range(0, N_CHUNKS):
                dims = chunk * CHUNK + lane
                query = tl.load(q_base + rows[:, None] * qss + dims[None, :], mask=in_rows[:, None], other=0.0)
                grad_output = tl.load(do_base + rows[:, None] * dos + dims[None, :], mask=in_rows[:, None], other=0.0)
                if chunk == 0:
                    grad_key0 = tl.dot(tl.trans(grad_scores), query, grad_key0, input_precision="ieee")
                    grad_value0 = tl.dot(tl.trans(weights), grad_output, grad_value0, input_precision="ieee")
                elif chunk == 1:
                    grad_key1 = tl.dot(tl.trans(grad_scores), query, grad_key1, input_precision="ieee")
                    grad_value1 = tl.dot(tl.trans(weights), grad_output, grad_value1, input_precision="ieee")
                elif chunk == 2:
                    grad_key2 = tl.dot(tl.trans(grad_scores), query, grad_key2, input_precision="ieee")
                    grad_value2 = tl.dot(tl.trans(weights), grad_output, grad_value2, input_precision="ieee")
                else:
                    grad_key3 = tl.dot(tl.trans(grad_scores), query, grad_key3, input_precision="ieee")
                    grad_value3 = tl.dot(tl.trans(weights), grad_output, grad_value3, input_precision="ieee")
    for chunk in tl.static_range(0, N_CHUNKS):
        if chunk == 0:
            grad_key, grad_value = grad_key0, grad_value0
        elif chunk == 1:
            grad_key, grad_value = grad_key1, grad_value1
        elif chunk == 2:
            grad_key, grad_value = grad_key2, grad_value2
        else:
            grad_key, grad_value = grad_key3, grad_value3
        dims = chunk * CHUNK + lane
        tl.store(
            dk_base + keys[:, None] * dks + dims[None, :],
            grad_key.to(DK.dtype.element_ty),
            mask=in_keys[:, None],
        )
        tl.store(
            dv_base + keys[:, None] * dvs + dims[None, :],
            grad_value.to(DV.dtype.element_ty),
            mask=in_keys[:, None],
        )


def _note_variant(variant: tuple) -> None:
    warn_once(
        logger,
        _compiled_variants,
        variant,
        "the wide-head causal kernel compiles variant %s, which load-time warm-up did not cover; this rank compiles it "
        "now and stalls its peers at the next collective.",
        variant,
    )


def _variant_key(dtype, device, head_dim, group, config: LaunchConfig, *, masked: bool) -> tuple:
    return (
        dtype,
        device,
        head_dim,
        chunk_width(head_dim),
        group,
        config.rows,
        config.keys,
        config.warps,
        config.stages,
        masked,
    )


def _aligned(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``, or a contiguous copy where its pointer or a stride is off the 16-element alignment Triton
    specializes on, which would compile a second binary."""
    aligned = tensor.stride(-1) == 1 and all(stride % MIN_CHUNK == 0 for stride in tensor.stride()[:-1])
    if aligned and tensor.data_ptr() % (MIN_CHUNK * tensor.element_size()) == 0:
        return tensor
    return tensor.contiguous()


class _WideHeadCausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, attention_mask, scale):
        batch, heads, tokens, head_dim = query.shape
        kv_heads = key.shape[1]
        query, key, value = (_aligned(t) for t in (query, key, value))
        attention_mask = None if attention_mask is None else _aligned(attention_mask)
        output = torch.empty(batch, tokens, heads, head_dim, dtype=query.dtype, device=query.device)
        lse = torch.empty(batch, heads, tokens, dtype=torch.float32, device=query.device)
        config = launch_config(query.device)
        masked = attention_mask is not None
        mask_strides = (attention_mask.stride(0), attention_mask.stride(2)) if masked else (0, 0)
        _note_variant(_variant_key(query.dtype, query.device, head_dim, heads // kv_heads, config, masked=masked))
        if tokens:
            _forward_kernel[(triton.cdiv(tokens, config.rows), heads, batch)](
                query,
                key,
                value,
                output,
                lse,
                # Never dereferenced on a causal call.
                attention_mask if masked else lse,
                scale * _LOG2_E,
                tokens,
                *query.stride()[:3],
                *key.stride()[:3],
                *value.stride()[:3],
                output.stride(0),
                output.stride(2),
                output.stride(1),
                *mask_strides,
                GROUP=heads // kv_heads,
                D=head_dim,
                CHUNK=chunk_width(head_dim),
                BM=config.rows,
                BN=config.keys,
                HAS_MASK=masked,
                num_warps=config.warps,
                num_stages=config.stages,
            )  # fmt: skip
        ctx.save_for_backward(query, key, value, output, lse, attention_mask)
        ctx.scale = scale
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value, output, lse, attention_mask = ctx.saved_tensors
        batch, heads, tokens, head_dim = query.shape
        kv_heads = key.shape[1]
        grad_output = _aligned(grad_output)
        grad_query = torch.empty(batch, heads, tokens, head_dim, dtype=query.dtype, device=query.device)
        grad_key = torch.empty(key.shape, dtype=key.dtype, device=key.device)
        grad_value = torch.empty(value.shape, dtype=value.dtype, device=value.device)
        # The query pass reads the output's dot with its gradient once and publishes it, so the key pass reads two
        # floats a row instead of the whole head's output and its gradient.
        delta = torch.empty(batch, heads, tokens, dtype=torch.float32, device=query.device)
        config = launch_config(query.device)
        tile = backward_config(config)
        masked = attention_mask is not None
        mask_strides = (attention_mask.stride(0), attention_mask.stride(2)) if masked else (0, 0)
        if tokens:
            qk_scale = ctx.scale * _LOG2_E
            # The key pass reads ``delta``, so the query pass runs first.
            _backward_query_kernel[(triton.cdiv(tokens, tile.rows), heads, batch)](
                query,
                key,
                value,
                output,
                lse,
                attention_mask if masked else lse,
                grad_output,
                grad_query,
                delta,
                ctx.scale,
                qk_scale,
                tokens,
                *query.stride()[:3],
                *key.stride()[:3],
                *value.stride()[:3],
                output.stride(0),
                output.stride(2),
                output.stride(1),
                grad_output.stride(0),
                grad_output.stride(2),
                grad_output.stride(1),
                *grad_query.stride()[:3],
                *mask_strides,
                GROUP=heads // kv_heads,
                D=head_dim,
                CHUNK=chunk_width(head_dim),
                BM=tile.rows,
                BN=tile.keys,
                HAS_MASK=masked,
                num_warps=tile.warps,
                num_stages=tile.stages,
            )  # fmt: skip
            _backward_key_value_kernel[(triton.cdiv(tokens, tile.keys), kv_heads, batch)](
                query,
                key,
                value,
                lse,
                attention_mask if masked else lse,
                grad_output,
                delta,
                grad_key,
                grad_value,
                ctx.scale,
                qk_scale,
                tokens,
                *query.stride()[:3],
                *key.stride()[:3],
                *value.stride()[:3],
                grad_output.stride(0),
                grad_output.stride(2),
                grad_output.stride(1),
                *grad_key.stride()[:3],
                *grad_value.stride()[:3],
                *mask_strides,
                GROUP=heads // kv_heads,
                D=head_dim,
                CHUNK=chunk_width(head_dim),
                BM=tile.rows,
                BN=tile.keys,
                HAS_MASK=masked,
                num_warps=tile.warps,
                num_stages=tile.stages,
            )  # fmt: skip
        return grad_query, grad_key, grad_value, None, None


def wide_head_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """``[batch, tokens, heads, head_dim]`` output for a causal ``[batch, heads, tokens, head_dim]`` query, a ``key``
    and ``value`` of ``[batch, kv_heads, tokens, head_dim]`` read in place (no ``repeat_kv`` copy) and an optional bool
    ``[batch, 1, tokens, tokens]`` mask stating which keys each query sees. Raises ``ValueError`` where
    :func:`wide_head_flash_decline_reason` gives a reason. Every output and gradient repeats bit for bit."""
    reason = wide_head_flash_decline_reason(query, key, value, attention_mask, causal=True)
    if reason is not None:
        raise ValueError(f"wide-head causal attention cannot serve this call: {reason}")
    return _WideHeadCausalAttention.apply(query, key, value, attention_mask, scale)


def warm_wide_head_causal_kernels(
    device: torch.device, dtype: torch.dtype, heads: int, kv_heads: int, head_dim: int
) -> None:
    """Compile the forward and backward for this geometry, causal and masked alike, so no rank compiles one mid-run.
    Rank-local; the caller fences it. Raises where the call's geometry is one the kernel declines."""
    reason = wide_head_geometry_reason(heads, kv_heads, head_dim)
    if reason is not None:
        raise ValueError(f"wide-head causal attention cannot serve this geometry: {reason}")
    config = launch_config(device)
    tokens = 2 * config.keys  # past one key tile, so the loop's second pass and the padded rows both run
    shapes = ((1, heads, tokens, head_dim), (1, kv_heads, tokens, head_dim))
    mask = torch.ones(1, 1, tokens, tokens, dtype=torch.bool, device=device).tril()
    for masked in (False, True):
        _compiled_variants.add(_variant_key(dtype, device, head_dim, heads // kv_heads, config, masked=masked))
        query, key, value = (
            torch.zeros(shape, dtype=dtype, device=device, requires_grad=True)
            for shape in (shapes[0], shapes[1], shapes[1])
        )
        wide_head_causal_attention(query, key, value, mask if masked else None, head_dim**-0.5).sum().backward()
    torch.cuda.synchronize(device)
