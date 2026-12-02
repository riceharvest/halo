"""The Mamba-2 SSD chunk scan's tiled algebra in PyTorch, forward and backward: the oracle the fused kernels' backward
is checked against, and the derivation to hold beside those kernels tile by tile. Chunk-local and head-major, in the
order :mod:`halo.kernels.mamba2_ssd_triton` launches, casting nothing of its own so it runs under
``torch.autograd.gradcheck`` in float64.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_INFINITY = float("inf")
_DEFAULT_LIMIT = (0.0, _INFINITY)


def _chunked(tensor: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """``[batch, length, ...]`` to ``[batch, chunks, chunk, ...]``, which needs a length already on the chunk grid."""
    return tensor.reshape(tensor.shape[0], -1, chunk_size, *tensor.shape[2:])


def _by_length(tensor: torch.Tensor, heads: int) -> torch.Tensor:
    """``[batch, chunks, heads, chunk]``, with an optional last axis, to ``[batch, length, heads]`` and that axis."""
    return tensor.transpose(2, 3).reshape(tensor.shape[0], -1, heads, *tensor.shape[4:])


def _promoted(*tensors: torch.Tensor | None) -> torch.dtype:
    """The dtype the arithmetic runs in: the widest of the inputs', and fp32 when every one of them is narrower."""
    dtype = torch.float32
    for tensor in tensors:
        if tensor is not None and tensor.is_floating_point():
            dtype = torch.promote_types(dtype, tensor.dtype)
    return dtype


def post_bias(dt, dt_bias, dt_softplus=True, dt_limit=_DEFAULT_LIMIT) -> torch.Tensor:
    """``dt`` through the bias, the softplus and the clamp: the value ``A`` multiplies, one per position and head. The
    dispatcher admits only the softplus and the ``(0, inf)`` clamp, where the clamp is the identity."""
    total = dt if dt_bias is None else dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        total = F.softplus(total)
    return torch.clamp(total, min=dt_limit[0], max=dt_limit[1])


def passed(dt, dt_bias, dt_softplus=True) -> torch.Tensor:
    """The derivative of :func:`post_bias` with respect to ``dt``, the clamp's being one where it is the identity."""
    total = dt if dt_bias is None else dt + dt_bias.to(dt.dtype)
    return torch.sigmoid(total) if dt_softplus else torch.ones_like(dt)


def tiles(hidden_states, dt, A, B, C, chunk_size, D, initial_states) -> dict:
    """What the scan holds per chunk, head-major: the decayed inputs ``x`` with their cumulated decay, the masked decayed
    ``CB`` matrix, the per-chunk ``states`` and each chunk's ``start`` state. ``dt`` is this module's own, past the bias,
    the softplus and the clamp."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups
    dtype = _promoted(hidden_states, dt, A, B, C, D, initial_states)

    x = _chunked(hidden_states.to(dtype) * dt[..., None].to(dtype), chunk_size).transpose(2, 3)
    cumsum = _chunked(A.to(dtype) * dt.to(dtype), chunk_size).transpose(2, 3).cumsum(-1)
    # A group's B and C read once per head that shares them, which is the copy the grouped scan never makes either.
    keys = _chunked(B.to(dtype), chunk_size).transpose(2, 3)
    queries = _chunked(C.to(dtype), chunk_size).transpose(2, 3)
    keys = keys.unsqueeze(3).expand(-1, -1, -1, heads_per_group, -1, -1).flatten(2, 3)
    queries = queries.unsqueeze(3).expand(-1, -1, -1, heads_per_group, -1, -1).flatten(2, 3)

    positions = torch.arange(chunk_size)
    decay = torch.where(
        positions[None, :] <= positions[:, None],
        torch.exp(cumsum.unsqueeze(-1) - cumsum.unsqueeze(-2)),
        torch.zeros((), dtype=dtype),
    )
    totals = cumsum[..., -1]
    scores = (queries @ keys.transpose(-1, -2)) * decay
    per_position = torch.exp(totals.unsqueeze(-1) - cumsum)
    states = torch.einsum("bchlp,bchln->bchpn", x * per_position.unsqueeze(-1), keys)

    previous = (
        torch.zeros(batch, heads, head_dim, state_size, dtype=dtype)
        if initial_states is None
        else initial_states.to(dtype)
    )
    carried = torch.exp(totals)
    started = []
    for index in range(x.shape[1]):
        started.append(previous)
        previous = previous * carried[:, index, :, None, None] + states[:, index]
    return {
        "x": x,
        "cumsum": cumsum,
        "totals": totals,
        "carried": carried,
        "per_position": per_position,
        "keys": keys,
        "queries": queries,
        "decay": decay,
        "scores": scores,
        "states": states,
        "start": torch.stack(started, dim=1),
        "final": previous,
        "heads": heads,
        "head_dim": head_dim,
        "state_size": state_size,
        "groups": groups,
        "chunk_size": chunk_size,
    }


def forward(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D=None,
    dt_bias=None,
    initial_states=None,
    dt_softplus=True,
    dt_limit=_DEFAULT_LIMIT,
    return_final_states=False,
):
    """The scan: each chunk's intra-chunk term, the state it starts in projected through ``C`` and the ``D`` residual,
    in the order upstream adds them. Returns what the flag asks for, and the tiles :func:`backward` reads."""
    dtype = _promoted(hidden_states, dt, A, B, C, D, dt_bias, initial_states)
    held = tiles(hidden_states, post_bias(dt, dt_bias, dt_softplus, dt_limit), A, B, C, chunk_size, D, initial_states)
    heads, head_dim = hidden_states.shape[2:]
    output = torch.einsum("bchls,bchsp->bchlp", held["scores"], held["x"])
    output = output + torch.exp(held["cumsum"]).unsqueeze(-1) * torch.einsum(
        "bchln,bchpn->bchlp", held["queries"], held["start"]
    )
    output = _by_length(output, heads)
    if D is not None:
        output = output + D.to(dtype)[..., None] * hidden_states.to(dtype)
    return (output, held["final"]) if return_final_states else output, held


def backward(
    held: dict,
    hidden_states,
    dt,
    A,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    grad_output,
    grad_final,
):
    """Every input's gradient from the tiles ``held``, in the order the kernels run: the state each chunk starts in, the
    reverse walk of the carried state, the decayed inputs with their intra-chunk matrix, then the decay itself.
    Returns ``(d_hidden_states, d_dt, d_A, d_B, d_C, d_D, d_dt_bias, d_initial_states)``."""
    dtype = held["x"].dtype
    heads = held["heads"]
    groups = held["groups"]
    heads_per_group = heads // groups
    chunks, chunk_size = held["x"].shape[1], held["chunk_size"]
    exp_cumsum = torch.exp(held["cumsum"])
    grad_output = _chunked(grad_output.to(dtype), chunk_size).transpose(2, 3)
    decayed_inputs = _chunked(hidden_states.to(dtype), chunk_size).transpose(2, 3)

    # What each chunk's start state is asked for: its projection through C, and the decay that scales it.
    overlap = torch.einsum("bchln,bchpn->bchlp", held["queries"], held["start"])
    d_start = torch.einsum("bchl,bchlp,bchln->bchpn", exp_cumsum, grad_output, held["queries"])
    d_cumsum = (grad_output * (exp_cumsum.unsqueeze(-1) * overlap)).sum(-1)

    # The carried state walked backwards: a chunk's state gradient is the carried one, which then adds that chunk's own
    # start state's gradient.
    walked = []
    totals_grad = []
    carried_grad = torch.zeros_like(held["final"]) if grad_final is None else grad_final.to(dtype)
    for index in reversed(range(chunks)):
        walked.append(carried_grad)
        totals_grad.append((carried_grad * held["start"][:, index]).sum((-2, -1)) * held["carried"][:, index])
        carried_grad = carried_grad * held["carried"][:, index, :, None, None] + d_start[:, index]
    d_state = torch.stack(walked[::-1], dim=1)
    d_totals = torch.stack(totals_grad[::-1], dim=1)
    d_initial = carried_grad if initial_states is not None else None

    # The intra-chunk matrix against the decayed inputs, then the states' own contraction.
    d_scores = torch.einsum("bchlp,bchsp->bchls", grad_output, held["x"])
    d_x = torch.einsum("bchls,bchlp->bchsp", held["scores"], grad_output)
    through_decay = held["scores"] * d_scores
    d_cumsum = d_cumsum + through_decay.sum(-1) - through_decay.sum(-2)
    d_pair = d_scores * held["decay"]
    d_keys = torch.einsum("bchls,bchln->bchsn", d_pair, held["queries"])
    # C enters twice: the intra-chunk matrix, and the projection of the state the chunk starts in.
    d_queries = torch.einsum("bchls,bchsn->bchln", d_pair, held["keys"]) + torch.einsum(
        "bchl,bchlp,bchpn->bchln", exp_cumsum, grad_output, held["start"]
    )

    through_position = torch.einsum("bchpn,bchlp,bchln->bchl", d_state, held["x"], held["keys"]) * held["per_position"]
    d_x = d_x + held["per_position"].unsqueeze(-1) * torch.einsum("bchpn,bchln->bchlp", d_state, held["keys"])
    d_keys = d_keys + held["per_position"].unsqueeze(-1) * torch.einsum("bchpn,bchlp->bchln", d_state, held["x"])
    d_cumsum = d_cumsum - through_position

    # A chunk's total is its last position's cumulated decay, so both ways into it land there before the walk back.
    last = F.one_hot(torch.tensor(chunk_size - 1), chunk_size).to(dtype)
    d_cumsum = d_cumsum + (d_totals + through_position.sum(-1)).unsqueeze(-1) * last
    d_decay = torch.cumsum(d_cumsum.flip(-1), dim=-1).flip(-1)

    dt_post = _chunked(post_bias(dt, dt_bias, dt_softplus, dt_limit).to(dtype), chunk_size).transpose(2, 3)
    # D is one value per head, so its axis is placed here rather than through the chunk and position ones.
    per_head = 0.0 if D is None else D.to(dtype).reshape(1, 1, heads, 1, 1) * grad_output
    d_hidden = d_x * dt_post.unsqueeze(-1) + per_head
    d_D = (grad_output * decayed_inputs).sum((0, 1, 3, 4))
    d_dt_post = (d_x * decayed_inputs).sum(-1) + d_decay * A.to(dtype)[None, None, :, None]
    d_A = (d_decay * dt_post).sum((0, 1, 3))
    d_dt = _by_length(d_dt_post, heads) * passed(dt, dt_bias, dt_softplus)
    d_dt_bias = d_dt.sum((0, 1)) if dt_bias is not None else None

    return (
        _by_length(d_hidden, heads).to(hidden_states.dtype),
        d_dt.to(dt.dtype),
        d_A.to(A.dtype),
        regrouped(d_keys, groups, heads_per_group).to(dt.dtype),
        regrouped(d_queries, groups, heads_per_group).to(dt.dtype),
        d_D.to(dt.dtype),
        None if d_dt_bias is None else d_dt_bias.to(dt_bias.dtype),
        None if d_initial is None else d_initial.to(initial_states.dtype),
    )


def regrouped(tensor: torch.Tensor, groups: int, heads_per_group: int) -> torch.Tensor:
    """A head-major ``[batch, chunks, heads, chunk, last]`` gradient summed over each group's heads, back to
    ``[batch, length, groups, last]``."""
    batch, chunks, heads, chunk, last = tensor.shape
    summed = tensor.reshape(batch, chunks, groups, heads_per_group, chunk, last).sum(3)
    return summed.transpose(2, 3).reshape(batch, chunks * chunk, groups, last)
