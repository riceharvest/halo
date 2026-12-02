"""A fused Triton Mamba-2 SSD scan for CUDA, off by default and not validated on a GPU. With ``HALO_MAMBA2_SSD_TRITON``
set and the call's layout warmed, five tile-local launches replace the PyTorch scan's materialized intermediates; every
other call, and every call needing a gradient, runs :func:`halo.kernels.mamba2_ssd.chunk_scan`.
"""

from __future__ import annotations

import logging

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
    """Why the fused scan cannot run this call, else ``None``: the knob, the device, the dtypes, the gradient, the layout
    the kernels index, and the warm-up, since a binary compiled inside a step would stall the dispatch around it."""
    if not fused_scan_enabled():
        return "HALO_MAMBA2_SSD_TRITON is off"
    device = hidden_states.device
    if device.type != "cuda" or not torch.cuda.is_available():
        return f"the fused scan needs a CUDA device, got {device}"
    if any(
        tensor is not None and tensor.requires_grad for tensor in (hidden_states, dt, B, C, D, dt_bias, initial_states)
    ):
        return "the fused scan has no backward"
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
        # exp of the decayed gap, its upper triangle zeroed: the masks upstream applies with -inf.
        decay = tl.where(
            (s[None, :] <= rows[:, None]) & in_sources[None, :] & in_rows[:, None],
            tl.exp(cumsum_l[:, None] - cumsum_s[None, :]),
            0.0,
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
    # [rows, state] against the state laid out [state, lanes], so no transpose of a buffer is needed.
    state = tl.load(
        starts_ptr + state_base + tl.arange(0, STATE)[:, None] * HEAD_DIM + p[None, :],
        mask=in_lanes[None, :],
        other=0.0,
    )
    decay = tl.exp(tl.load(cumsum_ptr + decay_base + rows * heads, mask=in_rows, other=0.0))
    off = tl.dot(keys, state, input_precision="ieee") * decay[:, None]
    residual = (
        tl.load(hidden_ptr + at, mask=mask, other=0.0).to(tl.float32)
        * tl.load(d_ptr + p, mask=in_lanes, other=0.0)[None, :]
    )
    tl.store(y_ptr + at, (intra + off) + residual, mask=mask)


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """The scan itself, five launches: the cumulated decays, the intra-chunk term, the per-chunk states, the inter-chunk
    recurrence, then the state-to-output projection with the residual."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    chunks = length // chunk_size
    device = hidden_states.device
    if dt_bias is not None:
        dt = dt + dt_bias.to(dt.dtype)
    dt = F.softplus(dt).float()
    a = A.to(dt.dtype) * dt
    hidden_states, dt, a, B, C = (tensor.contiguous() for tensor in (hidden_states, dt, a, B, C))
    y = torch.empty((batch, length, heads, head_dim), dtype=torch.float32, device=device)
    cumsum = torch.empty((batch, length, heads), dtype=torch.float32, device=device)
    totals = torch.empty((batch, chunks, heads), dtype=torch.float32, device=device)
    states = torch.empty((batch, chunks, heads, head_dim, state_size), dtype=torch.float32, device=device)
    starts = torch.empty_like(states)
    final_state = torch.empty((batch, heads, head_dim, state_size), dtype=torch.float32, device=device)
    initial = torch.zeros_like(final_state) if initial_states is None else initial_states.float().contiguous()
    residual = torch.zeros(head_dim, dtype=torch.float32, device=device) if D is None else D.float().contiguous()
    rows = triton.cdiv(chunk_size, _BLOCK_L)
    _decay_kernel[(batch * chunks, heads)](a, cumsum, totals, chunks, heads, CHUNK=chunk_size, BLOCK=_BLOCK_L)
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
    return y, final_state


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
    :func:`halo.kernels.mamba2_ssd.chunk_scan` with the same arguments, which is the path every call takes today.

    **Not validated.** Nothing here has run on a GPU. The gate refuses every call until ``HALO_MAMBA2_SSD_TRITON=1``, the
    call's device, dtypes and shapes are ones the kernels declare, and :func:`warm_fused_scan_kernels` has compiled them
    for that layout; every other call, and every call whose inputs carry a gradient, runs the PyTorch path instead. Two
    things differ from that path's arithmetic by construction: the intra-chunk decay is the difference of two cumsums
    where the PyTorch path sums the masked decays directly, and the inter-chunk recurrence is the sequential fold (a
    chunk's start state decays the previous one and adds that chunk's state) where the PyTorch path multiplies a
    decay-chunk matrix by every state at once. There is no backward, so a training step keeps the PyTorch path, whose
    gradients are exact.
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
    y, final_state = _launch(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states)
    return (y, final_state) if return_final_states else y


def warm_fused_scan_kernels(
    device: torch.device, dtype: torch.dtype, heads: int, head_dim: int, state_size: int, groups: int, chunk_size: int
) -> None:
    """Compile the five launches for this layout, so no step compiles a binary between the layers around the scan. A
    layout the kernels refuse raises rather than leaving the scan unwarmed. Rank-local; the caller fences it."""
    if not fused_scan_enabled():
        return
    reason = layout_reason(dtype, heads, groups, head_dim, state_size, chunk_size, 2 * chunk_size)
    if reason is not None:
        raise ValueError(reason)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError(f"warming the fused scan needs a CUDA device, got {device}")
    length = 2 * chunk_size
    options = {"device": device, "dtype": torch.float32}
    hidden = torch.zeros(1, length, heads, head_dim, dtype=dtype, device=device)
    dt = torch.zeros(1, length, heads, **options)
    a = -torch.ones(heads, **options)
    B = torch.zeros(1, length, groups, state_size, **options)
    C = torch.zeros(1, length, groups, state_size, **options)
    D = torch.ones(heads, **options)
    _launch(hidden, dt, a, B, C, chunk_size, D, None, None)
    _compiled_variants.add(variant_key(device, dtype, head_dim, state_size, chunk_size, heads // groups))
    torch.cuda.synchronize(device)
