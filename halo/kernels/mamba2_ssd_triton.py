"""A fused Triton Mamba-2 SSD scan for CUDA, off by default and not validated on the target hardware. With
``HALO_MAMBA2_SSD_TRITON`` set and the call's layout warmed, five forward launches and eight backward ones replace the
PyTorch scan's materialized intermediates; every other call runs :func:`halo.kernels.mamba2_ssd.chunk_scan`. The one
fp32 tile a step carries per layer is the decayed ``dt``: the per-chunk cumulated decays and totals are arithmetic on
it, so the backward's first launch rebuilds them instead of the node holding them. No B300 has run this: both passes
were checked in bf16 and fp32 on one Ampere card, and in float64 by ``tests/cpu``, against
:mod:`tests.common.mamba2_ssd_reference`, the same launches in the same order.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.mamba2_ssd import chunk_scan as _pytorch_chunk_scan

logger = logging.getLogger(__name__)

# One program's rows of a chunk, source positions, head_dim lanes and state lanes. ``tl.dot`` takes 16 or more of each,
# and a program holds one tile of each in registers; no product of these sizes reaches global memory.
_BLOCK_L = 64
_BLOCK_S = 32
_BLOCK_P = 64
_BLOCK_N = 64
_MIN_EXTENT = 16
_MAX_CHUNK = 128
# What a masked decayed gap is floored at: ``exp`` of it is zero in fp32, where the gap above the diagonal -- a whole
# chunk's total decay, positive -- exponentiated as it stands is an infinity.
_MASKED_GAP = tl.constexpr(-1.0e30)
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# The (device index, dtype, head_dim, state_size, chunk_size, heads_per_group) of every binary compiled or warmed.
_compiled_variants: set[tuple] = set()
# Each reason a call takes the PyTorch path, logged once.
_reported_fallbacks: set[str] = set()


def fused_scan_enabled() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MAMBA2_SSD_TRITON", False)


def variant_key(
    device: torch.device, dtype: torch.dtype, head_dim: int, state_size: int, chunk_size: int, heads_per_group: int
) -> tuple:
    return (device.index, dtype, head_dim, state_size, chunk_size, heads_per_group)


def compiled_variants() -> frozenset[tuple]:
    return frozenset(_compiled_variants)


def fused_scan_unsupported(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
) -> str | None:
    """Why the fused scan cannot run this call, else ``None``: the knob, the device, the dtypes, the layout the kernels
    index, and the warm-up, since a binary compiled inside a step would stall the dispatch around it."""
    if not fused_scan_enabled():
        return "HALO_MAMBA2_SSD_TRITON is off"
    device = hidden_states.device
    if device.type != "cuda" or not torch.cuda.is_available():
        return f"the fused scan needs a CUDA device, got {device}"
    if any(
        tensor is not None and tensor.dtype != torch.float32 for tensor in (dt, A, B, C, D, dt_bias, initial_states)
    ):
        return "the fused scan takes fp32 dt, A, B, C, D, dt_bias and initial_states"
    if not dt_softplus or tuple(dt_limit) != (0.0, float("inf")):
        return f"the fused scan applies softplus and clamps at (0, inf), got {dt_softplus} and {dt_limit}"
    head_dim, state_size = hidden_states.shape[3], B.shape[3]
    heads, groups = hidden_states.shape[2], B.shape[2]
    reason = layout_reason(
        hidden_states.dtype, heads, groups, head_dim, state_size, chunk_size, hidden_states.shape[1]
    )
    if reason is not None:
        return reason
    if variant_key(device, hidden_states.dtype, head_dim, state_size, chunk_size, heads // groups) not in (
        _compiled_variants
    ):
        return "the fused scan is not warmed for this layout"
    return None


def layout_reason(
    dtype: torch.dtype,
    heads: int,
    groups: int,
    head_dim: int,
    state_size: int,
    chunk_size: int,
    length: int,
) -> str | None:
    """Why the kernels cannot index this layout, else ``None``: what the tiles and the arithmetic they compute need, with
    no device among it, so a warming call can refuse a layout before it allocates anything on one."""
    if dtype not in SUPPORTED_DTYPES:
        return f"the fused scan takes bf16, fp16 or fp32 hidden states, got {dtype}"
    if not 0 < chunk_size <= _MAX_CHUNK or chunk_size & (chunk_size - 1) or chunk_size % _BLOCK_S:
        return (
            f"the fused scan needs a power-of-two chunk_size up to {_MAX_CHUNK} tiling by {_BLOCK_S}, got {chunk_size}"
        )
    for name, extent in (("head_dim", head_dim), ("state_size", state_size)):
        if extent < _MIN_EXTENT or extent & (extent - 1):
            return f"the fused scan needs a power-of-two {name} of at least {_MIN_EXTENT}, got {extent}"
    if groups < 1 or heads % groups:
        return f"{heads} heads do not group over {groups} groups"
    if length % chunk_size:
        return f"the fused scan needs a length on the chunk grid, got {length} with chunk_size {chunk_size}"
    return None


def _decayed(dt: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """``A * dt``, the per-position decay the scan accumulates."""
    return (A.to(dt.dtype) * dt).contiguous()


def _decay_tiles(a: torch.Tensor, chunk_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each position's cumulated decay within its chunk, and each chunk's total.

    Both are arithmetic on ``a`` alone, so the backward rebuilds them from the decayed ``dt`` it already holds rather
    than keeping them alive across the whole network: one launch against ``batch * length * heads`` fp32 the step
    would otherwise carry per layer.
    """
    batch, length, heads = a.shape
    chunks = length // chunk_size
    cumsum = torch.empty((batch, length, heads), dtype=torch.float32, device=a.device)
    totals = torch.empty((batch, chunks, heads), dtype=torch.float32, device=a.device)
    _decay_kernel[(batch * chunks, heads)](a, cumsum, totals, chunks, heads, CHUNK=chunk_size, BLOCK=_BLOCK_L)
    return cumsum, totals


@triton.jit(do_not_specialize=["n_chunks", "heads"])
def _decay_kernel(a_ptr, cumsum_ptr, totals_ptr, n_chunks, heads, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    """Each chunk's cumulated decay over its positions, and the total the chunk folds into the next one's start state."""
    lane = tl.program_id(0)
    head = tl.program_id(1)
    batch = lane // n_chunks
    chunk = lane % n_chunks
    base = (batch * n_chunks + chunk) * CHUNK * heads + head
    positions = tl.arange(0, BLOCK)
    running = 0.0
    total = 0.0
    for start in tl.static_range(0, CHUNK, BLOCK):
        offset = start + positions
        mask = offset < CHUNK
        decay = tl.load(a_ptr + base + offset * heads, mask=mask, other=0.0)
        cumulated = tl.cumsum(decay, axis=0) + running
        tl.store(cumsum_ptr + base + offset * heads, cumulated, mask=mask)
        # The chunk's total is the cumsum's last element, as the PyTorch path reads it.
        total += tl.sum(tl.where(offset == CHUNK - 1, cumulated, 0.0), axis=0)
        running += tl.sum(decay, axis=0)
    tl.store(totals_ptr + lane * heads + head, total)


@triton.jit(do_not_specialize=["n_chunks", "heads", "groups"])
def _intra_chunk_kernel(
    hidden_ptr,
    dt_ptr,
    cumsum_ptr,
    b_ptr,
    c_ptr,
    y_ptr,
    n_chunks,
    heads,
    groups,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """One tile of a chunk's query rows: ``sum_{s<=l} (C[l] . B[s]) exp(cumsum[l] - cumsum[s]) x[s]`` summed over every
    source tile, each ``[rows, sources]`` score tile held in registers."""
    lane = tl.program_id(0)
    rows_of_chunk = tl.program_id(1)
    head = tl.program_id(2)
    batch = lane // n_chunks
    chunk = lane % n_chunks
    group = head // (heads // groups)
    length = n_chunks * CHUNK
    hidden_base = (batch * length + chunk * CHUNK) * heads * HEAD_DIM + head * HEAD_DIM
    decay_base = (batch * length + chunk * CHUNK) * heads + head
    group_base = (batch * length + chunk * CHUNK) * groups * STATE + group * STATE
    rows = rows_of_chunk * BLOCK_L + tl.arange(0, BLOCK_L)
    p = tl.arange(0, BLOCK_P)
    in_rows = rows < CHUNK
    in_lanes = p < HEAD_DIM
    cumsum_l = tl.load(cumsum_ptr + decay_base + rows * heads, mask=in_rows, other=0.0)
    keys = tl.load(
        c_ptr + group_base + rows[:, None] * groups * STATE + tl.arange(0, STATE)[None, :],
        mask=in_rows[:, None],
        other=0.0,
    )
    y = tl.zeros((BLOCK_L, BLOCK_P), dtype=tl.float32)
    for start in tl.static_range(0, CHUNK, BLOCK_S):
        s = start + tl.arange(0, BLOCK_S)
        in_sources = s < CHUNK
        cumsum_s = tl.load(cumsum_ptr + decay_base + s * heads, mask=in_sources, other=0.0)
        # The decayed gap, floored where upstream's mask applies -inf. The floor goes on the gap rather than on the
        # exponential: above the diagonal the gap is positive and reaches a chunk's whole total decay, which `exp`
        # turns into an infinity before the select could discard it.
        decay = tl.exp(
            tl.where(
                (s[None, :] <= rows[:, None]) & in_sources[None, :] & in_rows[:, None],
                cumsum_l[:, None] - cumsum_s[None, :],
                _MASKED_GAP,
            )
        )
        queries = tl.load(
            b_ptr + group_base + s[:, None] * groups * STATE + tl.arange(0, STATE)[None, :],
            mask=in_sources[:, None],
            other=0.0,
        )
        # [rows, state] . [state, sources]: one row's score against every source position.
        scores = tl.dot(keys, tl.trans(queries), input_precision="ieee")
        values = (
            tl.load(
                hidden_ptr + hidden_base + s[:, None] * heads * HEAD_DIM + p[None, :],
                mask=in_sources[:, None] & in_lanes[None, :],
                other=0.0,
            ).to(tl.float32)
            * tl.load(dt_ptr + decay_base + s * heads, mask=in_sources, other=0.0)[:, None]
        )
        y += tl.dot(scores * decay, values, input_precision="ieee")
    tl.store(
        y_ptr + hidden_base + rows[:, None] * heads * HEAD_DIM + p[None, :],
        y,
        mask=in_rows[:, None] & in_lanes[None, :],
    )


@triton.jit(do_not_specialize=["n_chunks", "heads", "groups"])
def _chunk_states_kernel(
    hidden_ptr,
    dt_ptr,
    cumsum_ptr,
    totals_ptr,
    b_ptr,
    states_ptr,
    n_chunks,
    heads,
    groups,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One ``[head_dim, state]`` tile of a chunk's state, ``sum_l exp(total - cumsum[l]) x[l] dt[l] (x) B[l]``."""
    lane = tl.program_id(0)
    rows_of_head_dim = tl.program_id(1)
    head = tl.program_id(2)
    batch = lane // n_chunks
    chunk = lane % n_chunks
    group = head // (heads // groups)
    length = n_chunks * CHUNK
    hidden_base = (batch * length + chunk * CHUNK) * heads * HEAD_DIM + head * HEAD_DIM
    decay_base = (batch * length + chunk * CHUNK) * heads + head
    group_base = (batch * length + chunk * CHUNK) * groups * STATE + group * STATE
    total = tl.load(totals_ptr + lane * heads + head)
    p = tl.arange(0, BLOCK_P)
    n = rows_of_head_dim * BLOCK_N + tl.arange(0, BLOCK_N)
    in_lanes = p < HEAD_DIM
    in_states = n < STATE
    state = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for start in tl.static_range(0, CHUNK, BLOCK_L):
        positions = start + tl.arange(0, BLOCK_L)
        in_rows = positions < CHUNK
        decay = tl.where(
            in_rows, tl.exp(total - tl.load(cumsum_ptr + decay_base + positions * heads, mask=in_rows, other=0.0)), 0.0
        )
        values = (
            tl.load(
                hidden_ptr + hidden_base + positions[:, None] * heads * HEAD_DIM + p[None, :],
                mask=in_rows[:, None] & in_lanes[None, :],
                other=0.0,
            ).to(tl.float32)
            * (decay * tl.load(dt_ptr + decay_base + positions * heads, mask=in_rows, other=0.0))[:, None]
        )
        keys = tl.load(
            b_ptr + group_base + positions[:, None] * groups * STATE + n[None, :],
            mask=in_rows[:, None] & in_states[None, :],
            other=0.0,
        )
        state += tl.dot(tl.trans(values), keys, input_precision="ieee")
    tl.store(
        states_ptr + lane * heads * HEAD_DIM * STATE + head * HEAD_DIM * STATE + p[:, None] * STATE + n[None, :],
        state,
        mask=in_lanes[:, None] & in_states[None, :],
    )


@triton.jit(do_not_specialize=["n_chunks", "heads"])
def _state_scan_kernel(
    states_ptr,
    totals_ptr,
    initial_ptr,
    starts_ptr,
    final_ptr,
    n_chunks,
    heads,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """The inter-chunk recurrence over one ``[head_dim, state]`` tile of one head: each chunk's start state is the
    running one, and the running one folds the chunk's own state in through ``exp`` of its total decay."""
    batch = tl.program_id(0)
    head = tl.program_id(1)
    tile = tl.program_id(2)
    state_tiles = tl.cdiv(STATE, BLOCK_N)
    p = (tile // state_tiles) * BLOCK_P + tl.arange(0, BLOCK_P)
    n = (tile % state_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (p < HEAD_DIM)[:, None] & (n < STATE)[None, :]
    plane = p[:, None] * STATE + n[None, :]
    head_plane = head * HEAD_DIM * STATE
    running = tl.load(initial_ptr + (batch * heads + head) * HEAD_DIM * STATE + plane, mask=mask, other=0.0)
    for step in range(0, n_chunks):
        current = (batch * n_chunks + step) * heads * HEAD_DIM * STATE + head_plane
        tl.store(starts_ptr + current + plane, running, mask=mask)
        running = running * tl.exp(tl.load(totals_ptr + (batch * n_chunks + step) * heads + head)) + tl.load(
            states_ptr + current + plane, mask=mask, other=0.0
        )
    tl.store(final_ptr + (batch * heads + head) * HEAD_DIM * STATE + plane, running, mask=mask)


@triton.jit(do_not_specialize=["n_chunks", "heads", "groups"])
def _output_kernel(
    y_ptr,
    hidden_ptr,
    cumsum_ptr,
    c_ptr,
    starts_ptr,
    d_ptr,
    n_chunks,
    heads,
    groups,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """One tile of a chunk's query rows: the intra-chunk term, the state the chunk starts in projected through ``C`` and
    the row's own decay, and the ``D`` residual, in the order upstream adds them."""
    lane = tl.program_id(0)
    rows_of_chunk = tl.program_id(1)
    head = tl.program_id(2)
    batch = lane // n_chunks
    chunk = lane % n_chunks
    group = head // (heads // groups)
    length = n_chunks * CHUNK
    hidden_base = (batch * length + chunk * CHUNK) * heads * HEAD_DIM + head * HEAD_DIM
    decay_base = (batch * length + chunk * CHUNK) * heads + head
    group_base = (batch * length + chunk * CHUNK) * groups * STATE + group * STATE
    state_base = lane * heads * HEAD_DIM * STATE + head * HEAD_DIM * STATE
    rows = rows_of_chunk * BLOCK_L + tl.arange(0, BLOCK_L)
    p = tl.arange(0, BLOCK_P)
    in_rows = rows < CHUNK
    in_lanes = p < HEAD_DIM
    at = hidden_base + rows[:, None] * heads * HEAD_DIM + p[None, :]
    mask = in_rows[:, None] & in_lanes[None, :]
    intra = tl.load(y_ptr + at, mask=mask, other=0.0)
    keys = tl.load(
        c_ptr + group_base + rows[:, None] * groups * STATE + tl.arange(0, STATE)[None, :],
        mask=in_rows[:, None],
        other=0.0,
    )
    # The state is laid out [head_dim, state] and its contraction reads it [state, head_dim], so the lanes are the slow
    # axis of the load and the transpose stays in registers.
    state = tl.load(
        starts_ptr + state_base + p[:, None] * STATE + tl.arange(0, STATE)[None, :],
        mask=in_lanes[:, None],
        other=0.0,
    )
    decay = tl.exp(tl.load(cumsum_ptr + decay_base + rows * heads, mask=in_rows, other=0.0))
    off = tl.dot(keys, tl.trans(state), input_precision="ieee") * decay[:, None]
    # ``D`` is one value per head, as upstream's mixer applies it, not one per head_dim lane.
    residual = tl.load(hidden_ptr + at, mask=mask, other=0.0).to(tl.float32) * tl.load(d_ptr + head)
    tl.store(y_ptr + at, (intra + off) + residual, mask=mask)


class _Forward(NamedTuple):
    """One launch's output, the state past the last chunk, and the tiles its backward reads: the decayed ``dt``, each
    position's cumulated decay, each chunk's total, the per-chunk states and each chunk's start state."""

    output: torch.Tensor
    final_state: torch.Tensor
    dt: torch.Tensor
    cumsum: torch.Tensor
    totals: torch.Tensor
    states: torch.Tensor
    starts: torch.Tensor


def _launch(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
) -> _Forward:
    """The scan itself, five launches: the cumulated decays, the intra-chunk term, the per-chunk states, the inter-chunk
    recurrence, then the state-to-output projection with the residual."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    chunks = length // chunk_size
    device = hidden_states.device
    if dt_bias is not None:
        dt = dt + dt_bias.to(dt.dtype)
    dt = F.softplus(dt).float()
    a = _decayed(dt, A)
    hidden_states, dt, a, B, C = (tensor.contiguous() for tensor in (hidden_states, dt, a, B, C))
    y = torch.empty((batch, length, heads, head_dim), dtype=torch.float32, device=device)
    states = torch.empty((batch, chunks, heads, head_dim, state_size), dtype=torch.float32, device=device)
    starts = torch.empty_like(states)
    final_state = torch.empty((batch, heads, head_dim, state_size), dtype=torch.float32, device=device)
    initial = torch.zeros_like(final_state) if initial_states is None else initial_states.float().contiguous()
    residual = torch.zeros(heads, dtype=torch.float32, device=device) if D is None else D.float().contiguous()
    rows = triton.cdiv(chunk_size, _BLOCK_L)
    cumsum, totals = _decay_tiles(a, chunk_size)
    _intra_chunk_kernel[(batch * chunks, rows, heads)](
        hidden_states,
        dt,
        cumsum,
        B,
        C,
        y,
        chunks,
        heads,
        groups,
        CHUNK=chunk_size,
        HEAD_DIM=head_dim,
        STATE=state_size,
        BLOCK_L=_BLOCK_L,
        BLOCK_S=_BLOCK_S,
        BLOCK_P=_BLOCK_P,
    )
    _chunk_states_kernel[(batch * chunks, triton.cdiv(state_size, _BLOCK_N), heads)](
        hidden_states,
        dt,
        cumsum,
        totals,
        B,
        states,
        chunks,
        heads,
        groups,
        CHUNK=chunk_size,
        HEAD_DIM=head_dim,
        STATE=state_size,
        BLOCK_L=_BLOCK_L,
        BLOCK_P=_BLOCK_P,
        BLOCK_N=_BLOCK_N,
    )
    _state_scan_kernel[(batch, heads, triton.cdiv(head_dim, _BLOCK_P) * triton.cdiv(state_size, _BLOCK_N))](
        states,
        totals,
        initial,
        starts,
        final_state,
        chunks,
        heads,
        HEAD_DIM=head_dim,
        STATE=state_size,
        BLOCK_P=_BLOCK_P,
        BLOCK_N=_BLOCK_N,
    )
    _output_kernel[(batch * chunks, rows, heads)](
        y,
        hidden_states,
        cumsum,
        C,
        starts,
        residual,
        chunks,
        heads,
        groups,
        CHUNK=chunk_size,
        HEAD_DIM=head_dim,
        STATE=state_size,
        BLOCK_L=_BLOCK_L,
        BLOCK_P=_BLOCK_P,
    )
    return _Forward(y, final_state, dt, cumsum, totals, states, starts)


@triton.jit(do_not_specialize=["n_chunks", "heads", "groups"])
def _start_grad_kernel(
    grad_ptr,
    cumsum_ptr,
    c_ptr,
    start_grad_ptr,
    n_chunks,
    heads,
    groups,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One ``[head_dim, state]`` tile of a chunk's start-state gradient, ``sum_l exp(cumsum[l]) dg[l, p] C[l, n]``: what
    the output term asks of the state the chunk starts in, before the carried state's walk folds it in."""
    lane = tl.program_id(0)
    tile = tl.program_id(1)
    head = tl.program_id(2)
    batch = lane // n_chunks
    chunk = lane % n_chunks
    group = head // (heads // groups)
    length = n_chunks * CHUNK
    grad_base = (batch * length + chunk * CHUNK) * heads * HEAD_DIM + head * HEAD_DIM
    decay_base = (batch * length + chunk * CHUNK) * heads + head
    group_base = (batch * length + chunk * CHUNK) * groups * STATE + group * STATE
    lanes = tl.arange(0, HEAD_DIM)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    in_states = n < STATE
    start_grad = tl.zeros((HEAD_DIM, BLOCK_N), dtype=tl.float32)
    for start in tl.static_range(0, CHUNK, BLOCK_L):
        rows = start + tl.arange(0, BLOCK_L)
        in_rows = rows < CHUNK
        decayed = (
            tl.load(
                grad_ptr + grad_base + rows[:, None] * heads * HEAD_DIM + lanes[None, :],
                mask=in_rows[:, None],
                other=0.0,
            ).to(tl.float32)
            * tl.exp(tl.load(cumsum_ptr + decay_base + rows * heads, mask=in_rows, other=0.0))[:, None]
        )
        queries = tl.load(
            c_ptr + group_base + rows[:, None] * groups * STATE + n[None, :],
            mask=in_rows[:, None] & in_states[None, :],
            other=0.0,
        )
        start_grad += tl.dot(tl.trans(decayed), queries, input_precision="ieee")
    base = lane * heads * HEAD_DIM * STATE + head * HEAD_DIM * STATE
    tl.store(start_grad_ptr + base + lanes[:, None] * STATE + n[None, :], start_grad, mask=in_states[None, :])


@triton.jit(do_not_specialize=["n_chunks", "heads", "tiles"])
def _state_scan_backward_kernel(
    start_grad_ptr,
    started_ptr,
    totals_ptr,
    carried_ptr,
    total_grad_ptr,
    initial_ptr,
    n_chunks,
    heads,
    tiles,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WRITE_INITIAL: tl.constexpr,
):
    """The carried state walked back over one tile: a chunk's state gradient is the carried one, that buffer's own value
    there is the chunk's start-state gradient and folds into the carried one through the chunk's total decay, and each
    step's share of that total's gradient is kept per tile for a sum across them."""
    batch = tl.program_id(0)
    head = tl.program_id(1)
    tile = tl.program_id(2)
    state_tiles = tl.cdiv(STATE, BLOCK_N)
    lanes = tl.arange(0, HEAD_DIM)
    n = (tile % state_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (n < STATE)[None, :]
    plane = lanes[:, None] * STATE + n[None, :]
    head_plane = head * HEAD_DIM * STATE
    carried = tl.load(carried_ptr + (batch * heads + head) * HEAD_DIM * STATE + plane, mask=mask, other=0.0)
    for step in range(n_chunks - 1, -1, -1):
        current = (batch * n_chunks + step) * heads * HEAD_DIM * STATE + head_plane
        own = tl.load(start_grad_ptr + current + plane, mask=mask, other=0.0)
        tl.store(start_grad_ptr + current + plane, carried, mask=mask)
        share = tl.sum(carried * tl.load(started_ptr + current + plane, mask=mask, other=0.0))
        tl.store(total_grad_ptr + ((batch * heads + head) * tiles + tile) * n_chunks + step, share)
        carried = carried * tl.exp(tl.load(totals_ptr + (batch * n_chunks + step) * heads + head)) + own
    if WRITE_INITIAL:
        tl.store(initial_ptr + (batch * heads + head) * HEAD_DIM * STATE + plane, carried, mask=mask)


@triton.jit(do_not_specialize=["n_chunks", "heads", "groups"])
def _output_backward_kernel(
    grad_ptr,
    cumsum_ptr,
    c_ptr,
    started_ptr,
    decay_grad_ptr,
    n_chunks,
    heads,
    groups,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One tile of a chunk's rows: the start state read through ``C`` against the row's own gradient, which is what the
    decay scaling that projection carries asks of the cumulated decay."""
    lane = tl.program_id(0)
    rows_of_chunk = tl.program_id(1)
    head = tl.program_id(2)
    batch = lane // n_chunks
    chunk = lane % n_chunks
    group = head // (heads // groups)
    length = n_chunks * CHUNK
    grad_base = (batch * length + chunk * CHUNK) * heads * HEAD_DIM + head * HEAD_DIM
    decay_base = (batch * length + chunk * CHUNK) * heads + head
    group_base = (batch * length + chunk * CHUNK) * groups * STATE + group * STATE
    state_base = lane * heads * HEAD_DIM * STATE + head * HEAD_DIM * STATE
    rows = rows_of_chunk * BLOCK_L + tl.arange(0, BLOCK_L)
    lanes = tl.arange(0, HEAD_DIM)
    in_rows = rows < CHUNK
    overlap = tl.zeros((BLOCK_L, HEAD_DIM), dtype=tl.float32)
    for start in tl.static_range(0, STATE, BLOCK_N):
        n = start + tl.arange(0, BLOCK_N)
        in_states = n < STATE
        queries = tl.load(
            c_ptr + group_base + rows[:, None] * groups * STATE + n[None, :],
            mask=in_rows[:, None] & in_states[None, :],
            other=0.0,
        )
        started = tl.load(
            started_ptr + state_base + lanes[:, None] * STATE + n[None, :], mask=in_states[None, :], other=0.0
        )
        overlap += tl.dot(queries, tl.trans(started), input_precision="ieee")
    grad_rows = tl.load(
        grad_ptr + grad_base + rows[:, None] * heads * HEAD_DIM + lanes[None, :], mask=in_rows[:, None], other=0.0
    ).to(tl.float32)
    added = tl.sum(overlap * grad_rows, axis=1) * tl.exp(
        tl.load(cumsum_ptr + decay_base + rows * heads, mask=in_rows, other=0.0)
    )
    tl.store(
        decay_grad_ptr + decay_base + rows * heads,
        tl.load(decay_grad_ptr + decay_base + rows * heads, mask=in_rows, other=0.0) + added,
        mask=in_rows,
    )


@triton.jit(do_not_specialize=["n_chunks", "heads", "groups"])
def _chunk_backward_kernel(
    hidden_ptr,
    dt_ptr,
    cumsum_ptr,
    totals_ptr,
    b_ptr,
    c_ptr,
    state_grad_ptr,
    grad_ptr,
    decayed_grad_ptr,
    decay_grad_ptr,
    n_chunks,
    heads,
    groups,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One head's whole chunk, source tile by source tile: the decayed inputs' gradient from the intra-chunk matrix and
    from the states' contraction, and the cumulated decay's gradient both ways through that matrix, plus the share the
    chunk's total decay takes from that contraction. A source tile owns its rows of both outputs, so no two programs add
    to the same element."""
    lane = tl.program_id(0)
    head = tl.program_id(1)
    batch = lane // n_chunks
    chunk = lane % n_chunks
    group = head // (heads // groups)
    length = n_chunks * CHUNK
    hidden_base = (batch * length + chunk * CHUNK) * heads * HEAD_DIM + head * HEAD_DIM
    decay_base = (batch * length + chunk * CHUNK) * heads + head
    group_base = (batch * length + chunk * CHUNK) * groups * STATE + group * STATE
    state_base = lane * heads * HEAD_DIM * STATE + head * HEAD_DIM * STATE
    lanes = tl.arange(0, HEAD_DIM)
    states = tl.arange(0, STATE)
    total = tl.load(totals_ptr + lane * heads + head)
    # The chunk's total decay is its last position's cumulated decay, so what the states' contraction asks of it is
    # summed here and lands on that position once, below.
    total_share = 0.0
    for source in tl.static_range(0, CHUNK, BLOCK_S):
        s = source + tl.arange(0, BLOCK_S)
        in_s = s < CHUNK
        cumsum_s = tl.load(cumsum_ptr + decay_base + s * heads, mask=in_s, other=0.0)
        decayed = (
            tl.load(
                hidden_ptr + hidden_base + s[:, None] * heads * HEAD_DIM + lanes[None, :],
                mask=in_s[:, None],
                other=0.0,
            ).to(tl.float32)
            * tl.load(dt_ptr + decay_base + s * heads, mask=in_s, other=0.0)[:, None]
        )
        values = tl.load(
            b_ptr + group_base + s[:, None] * groups * STATE + states[None, :], mask=in_s[:, None], other=0.0
        )
        backward = tl.zeros((BLOCK_S, HEAD_DIM), dtype=tl.float32)
        column = tl.zeros((BLOCK_S,), dtype=tl.float32)
        for rows_of_chunk in tl.static_range(0, CHUNK, BLOCK_L):
            row = rows_of_chunk + tl.arange(0, BLOCK_L)
            in_rows = row < CHUNK
            cumsum_l = tl.load(cumsum_ptr + decay_base + row * heads, mask=in_rows, other=0.0)
            # The decayed gap and every tile below are built on the source axis, the orientation the two consumers of
            # the score tile want, so no tile computed here is transposed inside these loops.
            decay = tl.exp(
                tl.where(
                    (s[:, None] <= row[None, :]) & in_s[:, None] & in_rows[None, :],
                    cumsum_l[None, :] - cumsum_s[:, None],
                    _MASKED_GAP,
                )
            )
            keys = tl.load(
                c_ptr + group_base + row[None, :] * groups * STATE + states[:, None], mask=in_rows[None, :], other=0.0
            )
            scores = tl.dot(values, keys, input_precision="ieee") * decay
            grad_rows = tl.load(
                grad_ptr + hidden_base + row[:, None] * heads * HEAD_DIM + lanes[None, :],
                mask=in_rows[:, None],
                other=0.0,
            ).to(tl.float32)
            backward += tl.dot(scores, grad_rows, input_precision="ieee")
            on_lanes = tl.load(
                grad_ptr + hidden_base + row[None, :] * heads * HEAD_DIM + lanes[:, None],
                mask=in_rows[None, :],
                other=0.0,
            ).to(tl.float32)
            pair = scores * tl.dot(decayed, on_lanes, input_precision="ieee")
            tl.store(
                decay_grad_ptr + decay_base + row * heads,
                tl.load(decay_grad_ptr + decay_base + row * heads, mask=in_rows, other=0.0) + tl.sum(pair, axis=0),
                mask=in_rows,
            )
            # The same matrix read from the source side, where the decay it carries is subtracted rather than added.
            column -= tl.sum(pair, axis=1)
        per_position = tl.exp(total - cumsum_s)
        contraction = tl.zeros((BLOCK_S, HEAD_DIM), dtype=tl.float32)
        for start in tl.static_range(0, STATE, BLOCK_N):
            n = start + tl.arange(0, BLOCK_N)
            in_states = n < STATE
            grad_state = tl.load(
                state_grad_ptr + state_base + lanes[None, :] * STATE + n[:, None],
                mask=in_states[:, None],
                other=0.0,
            )
            carried = tl.load(
                b_ptr + group_base + s[:, None] * groups * STATE + n[None, :],
                mask=in_s[:, None] & in_states[None, :],
                other=0.0,
            )
            contraction += tl.dot(carried, grad_state, input_precision="ieee")
        # The total decay's own share is the same product read once more: ``sum_{p,n} dstate[p,n] x[s,p] B[s,n]`` is
        # ``sum_p x[s,p]`` against the contraction above, which holds ``sum_n dstate[p,n] B[s,n]``.
        through_position = tl.sum(decayed * contraction, axis=1)
        tl.store(
            decayed_grad_ptr + hidden_base + s[:, None] * heads * HEAD_DIM + lanes[None, :],
            backward + per_position[:, None] * contraction,
            mask=in_s[:, None],
        )
        total_share += tl.sum(through_position * per_position, axis=0)
        tl.store(
            decay_grad_ptr + decay_base + s * heads,
            tl.load(decay_grad_ptr + decay_base + s * heads, mask=in_s, other=0.0)
            + column
            - through_position * per_position,
            mask=in_s,
        )
    tl.store(
        decay_grad_ptr + decay_base + (CHUNK - 1) * heads,
        tl.load(decay_grad_ptr + decay_base + (CHUNK - 1) * heads) + total_share,
    )


@triton.jit(do_not_specialize=["n_chunks", "heads", "groups"])
def _c_grad_kernel(
    hidden_ptr,
    dt_ptr,
    cumsum_ptr,
    grad_ptr,
    c_ptr,
    b_ptr,
    started_ptr,
    query_grad_ptr,
    n_chunks,
    heads,
    groups,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One group's ``C`` over a tile of the state axis, for every head that shares it: the projection of the start state,
    and the row side of the intra-chunk matrix whose ``CB`` product ``C`` is."""
    lane = tl.program_id(0)
    group = tl.program_id(1)
    tile = tl.program_id(2)
    batch = lane // n_chunks
    chunk = lane % n_chunks
    heads_per_group = heads // groups
    length = n_chunks * CHUNK
    hidden_base = (batch * length + chunk * CHUNK) * heads * HEAD_DIM
    decay_base = (batch * length + chunk * CHUNK) * heads
    group_base = (batch * length + chunk * CHUNK) * groups * STATE + group * STATE
    lanes = tl.arange(0, HEAD_DIM)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    in_states = n < STATE
    for rows_of_chunk in tl.static_range(0, CHUNK, BLOCK_L):
        row = rows_of_chunk + tl.arange(0, BLOCK_L)
        in_rows = row < CHUNK
        total = tl.zeros((BLOCK_L, BLOCK_N), dtype=tl.float32)
        # ``heads`` and ``groups`` are runtime, so a group's heads are walked by a loop rather than unrolled. The
        # cumulated decay is per head, so it is read inside that loop beside the head's own tiles.
        for within in range(heads_per_group):
            head = group * heads_per_group + within
            cumsum_l = tl.load(cumsum_ptr + decay_base + head + row * heads, mask=in_rows, other=0.0)
            grad_rows = tl.load(
                grad_ptr + hidden_base + head * HEAD_DIM + row[:, None] * heads * HEAD_DIM + lanes[None, :],
                mask=in_rows[:, None],
                other=0.0,
            ).to(tl.float32)
            started = tl.load(
                started_ptr + (lane * heads + head) * HEAD_DIM * STATE + lanes[:, None] * STATE + n[None, :],
                mask=in_states[None, :],
                other=0.0,
            )
            total += tl.dot(grad_rows * tl.exp(cumsum_l)[:, None], started, input_precision="ieee")
            for source in tl.static_range(0, CHUNK, BLOCK_S):
                s = source + tl.arange(0, BLOCK_S)
                in_s = s < CHUNK
                cumsum_s = tl.load(cumsum_ptr + decay_base + head + s * heads, mask=in_s, other=0.0)
                decay = tl.where(
                    (s[None, :] <= row[:, None]) & in_rows[:, None] & in_s[None, :],
                    tl.exp(cumsum_l[:, None] - cumsum_s[None, :]),
                    0.0,
                )
                decayed = (
                    tl.load(
                        hidden_ptr + hidden_base + head * HEAD_DIM + s[:, None] * heads * HEAD_DIM + lanes[None, :],
                        mask=in_s[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    * tl.load(dt_ptr + decay_base + head + s * heads, mask=in_s, other=0.0)[:, None]
                )
                keys = tl.load(
                    b_ptr + group_base + s[:, None] * groups * STATE + n[None, :],
                    mask=in_s[:, None] & in_states[None, :],
                    other=0.0,
                )
                pair = tl.dot(grad_rows, tl.trans(decayed), input_precision="ieee") * decay
                total += tl.dot(pair, keys, input_precision="ieee")
        tl.store(
            query_grad_ptr + group_base + row[:, None] * groups * STATE + n[None, :],
            total,
            mask=in_rows[:, None] & in_states[None, :],
        )


@triton.jit(do_not_specialize=["n_chunks", "heads", "groups"])
def _b_grad_kernel(
    hidden_ptr,
    dt_ptr,
    cumsum_ptr,
    totals_ptr,
    grad_ptr,
    c_ptr,
    state_grad_ptr,
    key_grad_ptr,
    n_chunks,
    heads,
    groups,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One group's ``B`` over a tile of the state axis, for every head that shares it: the source side of the intra-chunk
    matrix, and the contraction each chunk's state makes with its own decayed inputs. ``B`` itself is on neither side."""
    lane = tl.program_id(0)
    group = tl.program_id(1)
    tile = tl.program_id(2)
    batch = lane // n_chunks
    chunk = lane % n_chunks
    heads_per_group = heads // groups
    length = n_chunks * CHUNK
    hidden_base = (batch * length + chunk * CHUNK) * heads * HEAD_DIM
    decay_base = (batch * length + chunk * CHUNK) * heads
    group_base = (batch * length + chunk * CHUNK) * groups * STATE + group * STATE
    lanes = tl.arange(0, HEAD_DIM)
    n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    in_states = n < STATE
    for source in tl.static_range(0, CHUNK, BLOCK_S):
        s = source + tl.arange(0, BLOCK_S)
        in_s = s < CHUNK
        total = tl.zeros((BLOCK_S, BLOCK_N), dtype=tl.float32)
        # ``heads`` and ``groups`` are runtime, so a group's heads are walked by a loop rather than unrolled. The
        # cumulated decay is per head, so it is read inside that loop beside the head's own tiles.
        for within in range(heads_per_group):
            head = group * heads_per_group + within
            cumsum_s = tl.load(cumsum_ptr + decay_base + head + s * heads, mask=in_s, other=0.0)
            decayed = (
                tl.load(
                    hidden_ptr + hidden_base + head * HEAD_DIM + s[:, None] * heads * HEAD_DIM + lanes[None, :],
                    mask=in_s[:, None],
                    other=0.0,
                ).to(tl.float32)
                * tl.load(dt_ptr + decay_base + head + s * heads, mask=in_s, other=0.0)[:, None]
            )
            per_position = tl.exp(tl.load(totals_ptr + lane * heads + head) - cumsum_s)
            grad_state = tl.load(
                state_grad_ptr + (lane * heads + head) * HEAD_DIM * STATE + lanes[:, None] * STATE + n[None, :],
                mask=in_states[None, :],
                other=0.0,
            )
            total += per_position[:, None] * tl.dot(decayed, grad_state, input_precision="ieee")
            for rows_of_chunk in tl.static_range(0, CHUNK, BLOCK_L):
                row = rows_of_chunk + tl.arange(0, BLOCK_L)
                in_rows = row < CHUNK
                cumsum_l = tl.load(cumsum_ptr + decay_base + head + row * heads, mask=in_rows, other=0.0)
                # The rows' gradient is read already on the lane axis, [head_dim, rows], so the pair tile below comes
                # out on the source axis the store is on and no live tile is transposed inside these loops.
                grad_rows = tl.load(
                    grad_ptr + hidden_base + head * HEAD_DIM + row[None, :] * heads * HEAD_DIM + lanes[:, None],
                    mask=in_rows[None, :],
                    other=0.0,
                ).to(tl.float32)
                decay = tl.where(
                    (s[:, None] <= row[None, :]) & in_s[:, None] & in_rows[None, :],
                    tl.exp(cumsum_l[None, :] - cumsum_s[:, None]),
                    0.0,
                )
                queries = tl.load(
                    c_ptr + group_base + row[:, None] * groups * STATE + n[None, :],
                    mask=in_rows[:, None] & in_states[None, :],
                    other=0.0,
                )
                pair = tl.dot(decayed, grad_rows, input_precision="ieee") * decay
                total += tl.dot(pair, queries, input_precision="ieee")
        tl.store(
            key_grad_ptr + group_base + s[:, None] * groups * STATE + n[None, :],
            total,
            mask=in_s[:, None] & in_states[None, :],
        )


@triton.jit(do_not_specialize=["n_chunks", "heads"])
def _position_backward_kernel(
    decay_grad_ptr,
    total_grad_ptr,
    stepped_ptr,
    n_chunks,
    heads,
    CHUNK: tl.constexpr,
):
    """One chunk's cumulated decay walked back to each position's own decay: a position's gradient is the sum of every
    later position's, the chunk's total decay putting its own at the last position first."""
    lane = tl.program_id(0)
    head = tl.program_id(1)
    base = lane * CHUNK * heads + head
    offsets = tl.arange(0, CHUNK)
    reach = tl.load(total_grad_ptr + lane * heads + head)
    # Read reversed, so one cumsum over the tile is the walk back from the chunk's last position.
    walked = tl.load(decay_grad_ptr + base + (CHUNK - 1 - offsets) * heads) + tl.where(offsets == 0, reach, 0.0)
    tl.store(stepped_ptr + base + (CHUNK - 1 - offsets) * heads, tl.cumsum(walked, axis=0))


def _launch_backward(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    cumsum: torch.Tensor,
    totals: torch.Tensor,
    started: torch.Tensor,
    states: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    grad_output: torch.Tensor,
    grad_final: torch.Tensor | None,
) -> tuple:
    """The backward's launches, the forward's order reversed: the start state's gradient, the carried state walked back
    over that buffer in place, the decayed inputs with their intra-chunk matrix, ``C``'s and ``B``'s own, then the walk
    back from each chunk's total to every position's decay. Returns the gradient of every input of the scan."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    chunks = length // chunk_size
    options = {"dtype": torch.float32, "device": hidden_states.device}
    tiles = triton.cdiv(state_size, _BLOCK_N)
    state_grad = torch.empty_like(states)
    totals_per_tile = torch.empty((batch, heads, tiles, chunks), **options)
    decay_grad = torch.zeros((batch, length, heads), **options)
    decayed_grad = torch.empty((batch, length, heads, head_dim), **options)
    query_grad = torch.empty((batch, length, groups, state_size), **options)
    key_grad = torch.empty((batch, length, groups, state_size), **options)
    stepped = torch.empty((batch, length, heads), **options)
    initial_grad = torch.empty((batch, heads, head_dim, state_size), **options)
    # The incoming state gradient is indexed as a dense tile, and autograd hands it over as a broadcast view of the
    # output's shape, so it is made contiguous the same way ``grad_output`` is.
    carried = (
        torch.zeros((batch, heads, head_dim, state_size), **options)
        if grad_final is None
        else grad_final.float().contiguous()
    )
    grad_output = grad_output.float().contiguous()
    aimed = {"CHUNK": chunk_size, "HEAD_DIM": head_dim, "STATE": state_size, "BLOCK_L": _BLOCK_L, "BLOCK_N": _BLOCK_N}
    # The kernels that walk the source positions read their tile too, and the two that only project rows or state lanes
    # do not declare it.
    sources = {"BLOCK_S": _BLOCK_S}
    _start_grad_kernel[(batch * chunks, tiles, heads)](
        grad_output, cumsum, C, state_grad, chunks, heads, groups, **aimed
    )
    _state_scan_backward_kernel[(batch, heads, tiles)](
        state_grad,
        started,
        totals,
        carried,
        totals_per_tile,
        initial_grad,
        chunks,
        heads,
        tiles,
        HEAD_DIM=head_dim,
        STATE=state_size,
        BLOCK_N=_BLOCK_N,
        WRITE_INITIAL=initial_states is not None,
    )
    _output_backward_kernel[(batch * chunks, triton.cdiv(chunk_size, _BLOCK_L), heads)](
        grad_output, cumsum, C, started, decay_grad, chunks, heads, groups, **aimed
    )
    _chunk_backward_kernel[(batch * chunks, heads)](
        hidden_states,
        dt,
        cumsum,
        totals,
        B,
        C,
        state_grad,
        grad_output,
        decayed_grad,
        decay_grad,
        chunks,
        heads,
        groups,
        **aimed,
        **sources,
    )
    # One stage: this program walks a group's heads and two axes of tiles at once, and the pipelined copies of its
    # operands ask for more shared memory than a 100 KB card has.
    _c_grad_kernel[(batch * chunks, groups, tiles)](
        hidden_states,
        dt,
        cumsum,
        grad_output,
        C,
        B,
        started,
        query_grad,
        chunks,
        heads,
        groups,
        num_stages=1,
        **aimed,
        **sources,
    )
    _b_grad_kernel[(batch * chunks, groups, tiles)](
        hidden_states,
        dt,
        cumsum,
        totals,
        grad_output,
        C,
        state_grad,
        key_grad,
        chunks,
        heads,
        groups,
        num_stages=1,
        **aimed,
        **sources,
    )
    # The carried state's share of a chunk's total decay, from the walk back, and the states' contraction's share.
    totals_grad = totals_per_tile.sum(-2).transpose(1, 2) * torch.exp(totals)
    _position_backward_kernel[(batch * chunks, heads)](
        decay_grad, totals_grad.contiguous(), stepped, chunks, heads, CHUNK=chunk_size
    )

    hidden = hidden_states.float()
    d_hidden = decayed_grad * dt[..., None]
    if D is not None:
        d_hidden = d_hidden + D.float().reshape(1, 1, -1, 1) * grad_output
    # ``dt`` is the value past the bias, the softplus and the clamp, so the clamp's derivative is the softplus's own
    # read back off it: ``sigmoid(dt + dt_bias)`` is ``1 - exp(-softplus(dt + dt_bias))``.
    d_dt = ((decayed_grad * hidden).sum(-1) + stepped * A.float()[None, None, :]) * -torch.expm1(-dt)
    return (
        d_hidden.to(hidden_states.dtype),
        d_dt.to(dt.dtype),
        (stepped * dt).sum((0, 1)).to(A.dtype),
        key_grad.to(B.dtype),
        query_grad.to(C.dtype),
        None if D is None else (grad_output * hidden).sum((0, 1, 3)).to(D.dtype),
        None if dt_bias is None else d_dt.sum((0, 1)).to(dt_bias.dtype),
        None if initial_states is None else initial_grad.to(initial_states.dtype),
    )


class _Mamba2SSDTritonFn(torch.autograd.Function):
    """The fused scan as one autograd node: :func:`_launch` forward, :func:`_launch_backward` backward. The gate has
    already refused a device, dtype or layout the kernels do not declare, so nothing here re-checks them."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        chunk_size: int,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
    ):
        held = _launch(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states)
        ctx.save_for_backward(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            initial_states,
            held.dt,
            held.states,
            held.starts,
        )
        ctx.chunk_size = chunk_size
        return held.output, held.final_state

    @staticmethod
    def backward(ctx, grad_output, grad_final):
        saved = ctx.saved_tensors
        hidden_states, dt, A, B, C, D, dt_bias, initial_states = saved[:8]
        decayed, states, starts = saved[8:]
        # The two tiles the forward publishes but the step does not carry: rebuilt from the decayed ``dt`` by the same
        # two helpers the forward used, so they are the forward's own values bit for bit.
        cumsum, totals = _decay_tiles(_decayed(decayed, A), ctx.chunk_size)
        grads = _launch_backward(
            hidden_states,
            decayed,
            cumsum,
            totals,
            starts,
            states,
            A,
            B,
            C,
            ctx.chunk_size,
            D,
            dt_bias,
            initial_states,
            grad_output,
            grad_final,
        )
        # ``chunk_size`` sits between ``C`` and ``D`` in the forward's arguments and is no tensor, so its slot is None.
        d_hidden, d_dt, d_A, d_B, d_C, d_D, d_dt_bias, d_initial = grads
        return d_hidden, d_dt, d_A, d_B, d_C, None, d_D, d_dt_bias, d_initial


def chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
):
    """The fused scan where :func:`fused_scan_unsupported` allows it, else
    :func:`halo.kernels.mamba2_ssd.chunk_scan` with the same arguments.

    **Not validated on the target hardware.** Nothing here has run on B300. The gate refuses every call until
    ``HALO_MAMBA2_SSD_TRITON=1``, the call's device, dtypes and shapes are ones the kernels declare, and
    :func:`warm_fused_scan_kernels` has compiled them for that layout. Two things differ from the PyTorch path's
    arithmetic by construction, so a comparison is a tolerance rather than a bitwise equality: the intra-chunk decay is
    the difference of two cumsums where the PyTorch path sums the masked decays directly, and the inter-chunk
    recurrence is the sequential fold where the PyTorch path multiplies a decay-chunk matrix by every state at once.
    The full footprint of the masked decayed CB matrix the PyTorch path materializes, and this path never does, is
    ``chunk_size * heads * chunk_size * 4`` bytes a chunk: on the release config's own geometry (64 heads, head_dim 64,
    8 groups, state 128, ``chunk_size`` 128) 256 MiB per Mamba layer at 8k tokens and 512 MiB at 16k.
    """
    reason = fused_scan_unsupported(
        hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit
    )
    if reason is not None:
        if reason not in _reported_fallbacks:
            _reported_fallbacks.add(reason)
            logger.info(f"Mamba-2 SSD scan runs its PyTorch path: {reason}")
        return _pytorch_chunk_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            dt_bias=dt_bias,
            initial_states=initial_states,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            return_final_states=return_final_states,
        )
    output, final_state = _Mamba2SSDTritonFn.apply(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states)
    return (output, final_state) if return_final_states else output


def warm_fused_scan_kernels(
    device: torch.device, dtype: torch.dtype, heads: int, head_dim: int, state_size: int, groups: int, chunk_size: int
) -> None:
    """Run one scan of two chunks forward and backward with every input carrying a gradient, so no step compiles a binary
    between the layers around it. A layout the kernels refuse raises rather than leaving the scan unwarmed. Rank-local;
    the caller fences it. The first warm of a layout builds eleven kernels, which is minutes on one card; later calls of
    that layout read Triton's binary cache and take under a second."""
    if not fused_scan_enabled():
        return
    reason = layout_reason(dtype, heads, groups, head_dim, state_size, chunk_size, 2 * chunk_size)
    if reason is not None:
        raise ValueError(reason)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError(f"warming the fused scan needs a CUDA device, got {device}")
    length = 2 * chunk_size
    options = {"device": device, "dtype": torch.float32, "requires_grad": True}
    hidden = torch.zeros(1, length, heads, head_dim, dtype=dtype, device=device, requires_grad=True)
    dt = torch.zeros(1, length, heads, **options)
    a = -torch.ones(heads, **options)
    B = torch.zeros(1, length, groups, state_size, **options)
    C = torch.zeros(1, length, groups, state_size, **options)
    initial = torch.zeros(1, heads, head_dim, state_size, **options)
    output, final_state = _Mamba2SSDTritonFn.apply(
        hidden, dt, a, B, C, chunk_size, torch.ones(heads, **options), None, initial
    )
    torch.autograd.grad(output.sum() + final_state.sum(), [hidden, dt, a, B, C, initial])
    torch.cuda.synchronize(device)
    # Keyed off the device the probe landed on: ``torch.device("cuda")`` carries no index, and the call this warms
    # for is served under its tensors' own ``cuda:0``.
    _compiled_variants.add(variant_key(hidden.device, dtype, head_dim, state_size, chunk_size, heads // groups))
