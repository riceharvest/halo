"""The Mamba-2 SSD chunk scan over a bounded number of chunks at a time: the same output and carried state as
:func:`halo.models.families.nemotron_h._grouped_chunk_scan`, holding one slice of the masked decayed CB matrix rather
than every chunk's. :func:`chunk_scan` states the mechanism and the shape that makes it matter.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)

# Elements of one slice's masked decayed CB matrix. A slice holds that matrix, the ``L`` beside it and segment_sum's own
# temporaries, so this bounds the scan's live intermediates to a few times this many fp32 elements whatever the length.
_SLICE_ELEMENTS = 1 << 24
# The plans already reported, so a step logs its slicing once rather than once per Mamba layer.
_reported_plans: set[tuple[int, ...]] = set()


def _pad_along_sequence(tensor: torch.Tensor, pad_size: int) -> torch.Tensor:
    """Zero-padded on the sequence axis, ``[batch, length, ...]`` to ``[batch, length + pad_size, ...]``."""
    if pad_size == 0:
        return tensor
    tails = (0, 0, 0, 0, 0, pad_size, 0, 0) if tensor.dim() == 4 else (0, 0, 0, pad_size, 0, 0)
    return F.pad(tensor, tails, mode="constant", value=0)


def _into_chunks(tensor: torch.Tensor, pad_size: int, chunk_size: int) -> torch.Tensor:
    """``[batch, length, ...]`` to ``[batch, chunks, chunk_size, ...]``, the sequence zero-padded to a whole chunk. A
    sequence already on the chunk grid reads through a view of the tensor the caller passed."""
    padded = _pad_along_sequence(tensor, pad_size)
    return padded.reshape(padded.shape[0], -1, chunk_size, *padded.shape[2:])


def _segment_sum(tensor: torch.Tensor) -> torch.Tensor:
    """``sum_{k=s+1}^{l} tensor[..., k]`` for every pair of positions ``l >= s`` of the last axis, ``-inf`` above the
    diagonal. Upstream's masked cumsum rather than a difference of cumsums, so a long run of decays keeps its precision."""
    chunk_size = tensor.shape[-1]
    expanded = tensor[..., None].expand(*tensor.shape, chunk_size)
    strict = torch.tril(torch.ones(chunk_size, chunk_size, device=tensor.device, dtype=torch.bool), diagonal=-1)
    cumulative = torch.cumsum(expanded.masked_fill(~strict, 0), dim=-2)
    at_or_below = torch.tril(torch.ones(chunk_size, chunk_size, device=tensor.device, dtype=torch.bool), diagonal=0)
    return cumulative.masked_fill(~at_or_below, -torch.inf)


def _slice_chunks(batch: int, heads: int, chunk_size: int, chunks: int, slice_elements: int | None) -> int:
    """Chunks per slice whose masked decayed CB matrix holds at most ``slice_elements``; ``None`` takes one slice."""
    if slice_elements is None:
        return chunks
    if slice_elements < 1:
        raise ValueError(f"slice_elements={slice_elements} holds no element of a {batch}x{heads}x{chunk_size} matrix")
    return max(1, min(chunks, slice_elements // (batch * heads * chunk_size * chunk_size)))


def _report_plan(batch: int, chunks: int, heads: int, chunk_size: int, block: int) -> None:
    """Name the slicing this shape takes, once: a scan that cannot slice is a plan worth seeing in the log."""
    plan = (batch, chunks, heads, chunk_size, block)
    if plan in _reported_plans:
        return
    _reported_plans.add(plan)
    logger.info(
        f"Mamba-2 SSD scan of {batch}x{chunks} chunks: {block} chunk(s) per slice, "
        f"{batch * block * heads * chunk_size**2} fp32 elements in one masked decayed CB matrix"
    )


def _block(tensor: torch.Tensor, start: int, stop: int, chunk_size: int) -> torch.Tensor:
    """Tokens ``[start, stop)`` of ``tensor`` as ``[batch, chunks, chunk_size, ...]``, its tail zero-padded when the
    sequence ends inside the block."""
    piece = tensor[:, start:stop]
    return _into_chunks(piece, stop - start - piece.shape[1], chunk_size)


def _intra_chunk_terms(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    start: int,
    stop: int,
    chunk_size: int,
    heads_per_group: int,
    head_dim: int,
    state_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One slice of chunks: its intra-chunk output, its per-chunk states flattened head-major, the ``exp(A_cumsum)`` the
    state output scales by, and each chunk's cumulated decay.

    ``hidden_states`` is ``[batch, length, heads, p]``, ``dt`` and ``A`` ``[batch, length, heads]``, ``B`` and ``C``
    ``[batch, length, groups, n]``."""
    batch = hidden_states.shape[0]
    groups = B.shape[2]
    x = _block(hidden_states, start, stop, chunk_size).float() * _block(dt, start, stop, chunk_size)[..., None]
    A, B, C = (_block(tensor, start, stop, chunk_size).float() for tensor in (A, B, C))
    # The head and position axes ahead of the chunk axis, so every contraction is one batched GEMM over a slice, with no
    # einsum transpose and no materialized repeat_interleave of a group's B and C across its heads.
    x, A, B, C = (tensor.transpose(2, 3) for tensor in (x, A, B, C))
    chunks = x.shape[1]
    A_cumsum = torch.cumsum(A, dim=-1)
    L = torch.exp(_segment_sum(A))
    G = torch.matmul(C, B.transpose(-1, -2))
    M = (G.unsqueeze(3) * L.view(batch, chunks, groups, heads_per_group, chunk_size, chunk_size)).view(
        batch, chunks, -1, chunk_size, chunk_size
    )
    y_diag = torch.matmul(M, x)
    decay = torch.exp(A_cumsum[..., -1:] - A_cumsum)
    x_decay = (
        (x * decay.unsqueeze(-1))
        .view(batch, chunks, groups, heads_per_group, chunk_size, head_dim)
        .transpose(-1, -2)
        .reshape(batch, chunks, groups, heads_per_group * head_dim, chunk_size)
    )
    states = (
        torch.matmul(x_decay, B)
        .view(batch, chunks, -1, head_dim, state_size)
        .transpose(1, 2)
        .reshape(batch, -1, chunks, head_dim * state_size)
    )
    return y_diag.transpose(2, 3), states, torch.exp(A_cumsum), A_cumsum[..., -1]


def _chunk_output(
    y_diag: torch.Tensor,
    start_states: torch.Tensor,
    C: torch.Tensor,
    decay: torch.Tensor,
    hidden_states: torch.Tensor,
    D: torch.Tensor | None,
    start: int,
    stop: int,
    chunk_size: int,
    head_dim: int,
    state_size: int,
) -> torch.Tensor:
    """One slice's output on the chunk axis: its intra-chunk term, the off-diagonal term its start states carry, and the
    ``D`` residual, in that order, as upstream adds them.

    ``y_diag`` is ``[batch, chunks, chunk_size, heads, p]``, ``start_states`` ``[batch, heads, chunks, p, n]``, ``C``
    ``[batch, length, groups, n]`` and ``decay`` ``[batch, chunks, heads, chunk_size]``."""
    batch, heads, chunks = start_states.shape[:3]
    groups = C.shape[2]
    grouped_states = start_states.transpose(1, 2).reshape(batch, chunks, groups, -1, state_size)
    state_keys = _block(C, start, stop, chunk_size).float().transpose(2, 3)
    y_off = torch.matmul(grouped_states, state_keys.transpose(-1, -2)).view(
        batch, chunks, heads, head_dim, chunk_size
    ).transpose(-1, -2) * decay.unsqueeze(-1)
    total = y_diag + y_off.transpose(2, 3)
    if D is not None:
        total = total + D[..., None] * _block(hidden_states, start, stop, chunk_size).float()
    return total


def _maybe_recompute(function, args: tuple, recompute: bool):
    """``function`` of ``args``, rerun in the backward rather than keeping what it saved when ``recompute``."""
    if not recompute or not any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        return function(*args)
    return checkpoint(function, *args, use_reentrant=False)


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
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    slice_elements: int | None = _SLICE_ELEMENTS,
    recompute: bool = True,
):
    """``hidden_states`` ``[batch, length, heads, head_dim]`` scanned as Mamba-2's chunked SSD: the output and the state
    carried past the last chunk, from the same arguments as
    :func:`halo.models.families.nemotron_h._grouped_chunk_scan`, holding at most :func:`_slice_chunks` chunks of the
    masked decayed CB matrix, of ``L`` and of their temporaries at once.

    That path holds every chunk's matrix at once, ``[batch, chunks, heads, chunk_size, chunk_size]`` in fp32 beside the
    ``L`` it masks with: at Nemotron-3.5-Lightning's 128 heads of chunk 128 that is 1 GiB per matrix per Mamba layer at
    16k tokens and 2 GiB at 32k. The contractions are that path's grouped head-first ones -- ``A`` cumulated inside each
    chunk, the intra-chunk term one batched GEMM per slice over a group's shared ``B`` and ``C``, the per-chunk states a
    second one, and the inter-chunk recurrence its own dense decay-chunk matmul, whose operands are
    ``[batch, heads, chunks + 1, head_dim * state_size]`` and so bounded by the chunk count rather than by its square.
    Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state, g a group and q a head
    within it.

    ``slice_elements`` bounds the elements of one slice's ``[batch, slice, heads, chunk_size, chunk_size]`` matrix;
    ``None`` scans every chunk in one slice. ``recompute`` reruns a slice's forward in the backward instead of keeping
    what it saved, which bounds the backward's retention per slice at the cost of a second forward.
    """
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]

    if dt_bias is not None:
        dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()
    # fp32 throughout, as upstream's: the offsets and the states accumulate, so a bf16 run's scan keeps its range.
    A = A.to(dt.dtype) * dt

    pad_size = (chunk_size - length % chunk_size) % chunk_size
    chunks = (length + pad_size) // chunk_size
    heads_per_group = heads // groups
    block = _slice_chunks(batch, heads, chunk_size, chunks, slice_elements)
    _report_plan(batch, chunks, heads, chunk_size, block)

    output: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    decays: list[torch.Tensor] = []
    chunk_totals: list[torch.Tensor] = []
    blocks = range(0, chunks, block)
    for start in blocks:
        stop = min(start + block, chunks)
        y_diag, block_states, block_decay, block_total = _maybe_recompute(
            _intra_chunk_terms,
            (
                hidden_states,
                dt,
                A,
                B,
                C,
                start * chunk_size,
                stop * chunk_size,
                chunk_size,
                heads_per_group,
                head_dim,
                state_size,
            ),
            recompute,
        )
        output.append(y_diag)
        states.append(block_states)
        decays.append(block_decay)
        chunk_totals.append(block_total)

    # The inter-chunk recurrence as the reference's dense decay-chunk matmul over every chunk's state: its operands are
    # [batch, heads, chunks + 1, head_dim * state_size], so they grow with the chunk count rather than with the square of
    # the chunk size as the matrices above do, and it stays exact including the carried initial state.
    states_flat = torch.cat(states, dim=2)
    del states
    previous = (
        torch.zeros_like(states_flat[:, :, :1])
        if initial_states is None
        else initial_states.to(dtype=states_flat.dtype, device=states_flat.device).reshape(
            batch, heads, 1, head_dim * state_size
        )
    )
    decay_chunk = torch.exp(_segment_sum(F.pad(torch.cat(chunk_totals, dim=1).transpose(1, 2), (1, 0))))
    new_states = torch.matmul(decay_chunk, torch.cat([previous, states_flat], dim=2)).view(
        batch, heads, chunks + 1, head_dim, state_size
    )
    del decay_chunk, states_flat
    start_states, final_state = new_states[:, :, :-1], new_states[:, :, -1]

    decays_all = torch.cat(decays, dim=1)
    del decays
    for index, start in enumerate(blocks):
        stop = min(start + block, chunks)
        output[index] = _maybe_recompute(
            _chunk_output,
            (
                output[index],
                start_states[:, :, start:stop],
                C,
                decays_all[:, start:stop],
                hidden_states,
                D,
                start * chunk_size,
                stop * chunk_size,
                chunk_size,
                head_dim,
                state_size,
            ),
            recompute,
        )
    del start_states, new_states, decays_all
    output = torch.cat(output, dim=1).reshape(batch, chunks * chunk_size, heads, head_dim)
    if pad_size > 0:
        output = output[:, :length]
    output = output if output.is_contiguous() else output.contiguous()
    return (output, final_state) if return_final_states else output


def warm_chunk_scan(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    head_dim: int,
    state_size: int,
    groups: int,
    chunk_size: int,
) -> None:
    """Run one scan of two chunks and a tail forward and backward with every input carrying a gradient, so a first step
    pays no lazy allocation of the slice buffers for this shape. Rank-local; the caller fences it."""
    length = 2 * chunk_size + 1
    options = {"device": device, "dtype": dtype, "requires_grad": True}
    hidden_states = torch.zeros(1, length, heads, head_dim, **options)
    dt = torch.zeros(1, length, heads, **options)
    B = torch.zeros(1, length, groups, state_size, **options)
    C = torch.zeros(1, length, groups, state_size, **options)
    output, _ = chunk_scan(
        hidden_states,
        dt,
        -torch.ones(heads, **options),
        B,
        C,
        chunk_size,
        D=torch.ones(heads, **options),
        dt_bias=torch.zeros(heads, **options),
        initial_states=torch.zeros(1, heads, head_dim, state_size, **options),
        dt_softplus=True,
        return_final_states=True,
    )
    torch.autograd.grad(output.sum(), [hidden_states, dt, B, C], allow_unused=True)
