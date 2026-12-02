"""The Mamba-2 mixer's causal depthwise conv and its activation, computed in the layout the caller holds: no pad, no
contiguous copy and no transpose. :func:`causal_conv1d_silu` states the mechanism, :class:`ConvWorkspace` pools the
buffers across layers, and an activation other than silu keeps upstream's path.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F

# The activation a stock Nemotron-H release declares in ``mamba_hidden_act``, and the only one this kernel applies;
# upstream reads it through ``ACT2FN``, so any other name has to keep upstream's path.
SILU = "silu"

SOURCE = "source"
ACCUMULATOR = "accumulator"
CONV = "conv"


class ConvWorkspace:
    """One buffer per role, shape, dtype and device, handed to one layer at a time and taken back by the same layer's
    exit. A caller holds a buffer only inside its ``acquire`` block, and a buffer that comes back out of one stays
    valid until the next ``acquire`` of that role, shape, dtype and device."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._buffers: dict[tuple[str, torch.Size, torch.dtype, torch.device], torch.Tensor] = {}
        self._held: set[tuple[str, torch.Size, torch.dtype, torch.device]] = set()

    def __len__(self) -> int:
        return len(self._buffers)

    def __repr__(self) -> str:
        roles = sorted({key[0] for key in self._buffers})
        return f"ConvWorkspace({self.name!r}, {len(self._buffers)} buffers, roles {roles}, {len(self._held)} held)"

    @property
    def held(self) -> int:
        return len(self._held)

    @contextmanager
    def acquire(
        self, role: str, shape: torch.Size | tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> Iterator[torch.Tensor]:
        """``role``'s buffer of this shape, allocated by the first caller to want one. A caller that enters while
        another holds the same role raises, and so does one that enters wanting a different shape for a role another
        layer is inside of: both would write one layer's result over another's."""
        key = (role, torch.Size(shape), dtype, torch.device(device))
        for held in self._held:
            if held[:1] == key[:1] and held[2:] == key[2:]:
                if held[1] == key[1]:
                    raise RuntimeError(
                        f"{self.name}: '{role}' at {tuple(key[1])} is still held, so a second layer's conv is "
                        f"starting before the first one's finished: one buffer cannot hold both."
                    )
                raise RuntimeError(
                    f"{self.name}: '{role}' at {tuple(held[1])} is still held and {tuple(key[1])} was asked for: a "
                    f"buffer cannot change shape while a layer is inside it. Clear the workspace between steps that "
                    f"change the sequence length, or take no workspace."
                )
        buffer = self._buffers.get(key)
        if buffer is None:
            buffer = self._buffers[key] = torch.empty(key[1], dtype=dtype, device=device)
        self._held.add(key)
        try:
            yield buffer
        finally:
            self._held.remove(key)

    def clear(self) -> None:
        """Drop every buffer. Refuses while one is held, as the holder would go on writing into storage that no
        longer has an owner."""
        if self._held:
            raise RuntimeError(
                f"{self.name}: {len(self._held)} buffers are held, so clearing would pull storage out from under a "
                f"layer that is still writing into it."
            )
        self._buffers.clear()


_CONV_WORKSPACE = ConvWorkspace("mamba-2 causal conv")


def conv_workspace() -> ConvWorkspace:
    """The process-wide workspace: every Mamba-2 layer of every model in this process draws from it, so a step allocates
    one buffer per shape rather than one per layer."""
    return _CONV_WORKSPACE


def clear_conv_workspace() -> None:
    """Drop the process-wide workspace's buffers, as a test between cases and a step whose sequence length changed."""
    _CONV_WORKSPACE.clear()


def _channels_dim(hidden_states: torch.Tensor, weight: torch.Tensor) -> int:
    """Which axis of the 3-D ``hidden_states`` holds the conv's channels, read off the weight's per-channel rows."""
    if hidden_states.dim() != 3:
        raise ValueError(
            f"The causal conv takes [batch, sequence, channels] or [batch, channels, sequence], not the "
            f"{hidden_states.dim()}-D {tuple(hidden_states.shape)} it was given."
        )
    channels = weight.shape[0]
    if hidden_states.shape[-1] == channels:
        return -1
    if hidden_states.shape[1] == channels:
        return 1
    raise ValueError(
        f"The conv's {channels} channels match neither axis of {tuple(hidden_states.shape)}: the weight holds one row "
        f"of {weight.shape[1]} taps per channel."
    )


def _accumulate(out: torch.Tensor, source: torch.Tensor, weight: torch.Tensor, sequence: int) -> None:
    """``out[..., l, c] = sum_k weight[c, k] * source[..., l - (kernel - 1 - k), c]``, the taps before a sequence's
    first position contributing nothing. Every operand is ``out``'s dtype: a narrower one would make TensorIterator
    materialize a cast buffer per tap. The delay-0 tap's product opens ``out``, so a run outside autograd never reads
    it back; inside one the ``out=`` form of a multiply is refused, and it opens on a zero fill instead."""
    length = source.shape[sequence]
    kernel = weight.shape[1]
    tap = (lambda k: weight[:, k]) if sequence == 1 else (lambda k: weight[:, k, None])
    if torch.is_grad_enabled():
        out.zero_()
        out.addcmul_(source, tap(kernel - 1))
    else:
        torch.mul(source, tap(kernel - 1), out=out)
    for k in range(kernel - 2, -1, -1):
        delay = kernel - 1 - k
        rows = length - delay
        if rows <= 0:
            continue
        out.narrow(sequence, delay, rows).addcmul_(source.narrow(sequence, 0, rows), tap(k))


def _repair_document_boundaries(
    out: torch.Tensor, hidden_states: torch.Tensor, weight: torch.Tensor, seq_idx: torch.Tensor
) -> None:
    """Re-sum the positions of a packed row that a preceding document's taps reach into, from the taps that stay
    inside their own document. A document's first ``kernel - 1`` positions are the only ones such a tap reaches, so
    the work is a gather over a few hundred rows however long the row is."""
    kernel = weight.shape[1]
    if kernel == 1:
        return
    batch, length, channels = hidden_states.shape
    starts = torch.ones_like(seq_idx, dtype=torch.bool)
    starts[:, 1:] = seq_idx[:, 1:] != seq_idx[:, :-1]
    rows, columns = starts.nonzero(as_tuple=True)
    if rows.numel() == 0:
        return
    starts_rows = rows.repeat_interleave(kernel - 1)
    offsets = torch.arange(kernel - 1, device=hidden_states.device).repeat(rows.numel())
    positions = columns.repeat_interleave(kernel - 1) + offsets
    inside = positions < length
    starts_rows, offsets, positions = starts_rows[inside], offsets[inside], positions[inside]
    if starts_rows.numel() == 0:
        return
    same_document = seq_idx[starts_rows, positions] == seq_idx[starts_rows, positions - offsets]
    starts_rows, offsets, positions = starts_rows[same_document], offsets[same_document], positions[same_document]
    if starts_rows.numel() == 0:
        return
    repaired = torch.zeros(starts_rows.numel(), channels, dtype=out.dtype, device=out.device)
    for k in range(kernel):
        delay = kernel - 1 - k
        keeps = delay <= offsets
        if not keeps.any():
            continue
        sources = (positions[keeps] - delay).clamp(min=0)
        repaired[keeps] = repaired[keeps] + weight[:, k] * hidden_states[starts_rows[keeps], sources]
    out[starts_rows, positions] = repaired


def _conv_then_activation(
    accumulator: torch.Tensor,
    source: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    sequence: int,
    result: torch.Tensor,
    activation: str | None,
    seq_idx: torch.Tensor | None,
) -> torch.Tensor:
    """The taps and the bias into ``accumulator``, one rounding into ``result`` when it is a different dtype, then the
    activation, which allocates its own output as upstream's does."""
    _accumulate(accumulator, source, weight, sequence)
    if seq_idx is not None:
        _repair_document_boundaries(accumulator, source, weight, seq_idx)
    if bias is not None:
        accumulator.add_(bias)
    if result is not accumulator:
        result.copy_(accumulator)
    return result if activation is None else F.silu(result)


def causal_conv1d_silu(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = SILU,
    *,
    seq_idx: torch.Tensor | None = None,
    fp32_accumulation: bool = True,
    workspace: ConvWorkspace | None = None,
) -> torch.Tensor:
    """Upstream's ``causal_conv1d_fn`` at ``activation``, on ``hidden_states`` in either layout, without the pad, the
    transpose or a contiguous copy.

    Upstream transposes to ``[batch, channels, sequence]``, hands that view to ``F.conv1d`` with a ``kernel - 1`` pad on
    both ends, keeps one side of the result, then transposes back. The view forces the conv to make a contiguous copy of
    the block, the pad is materialized, and both survive to the backward. This adds the ``kernel`` taps directly into the
    destination along the sequence axis instead, and takes either layout, so the mixer's two transposes drop out. The
    taps accumulate at a width of at least fp32, as ``causal_conv1d`` and oneDNN do, and the result is rounded once to
    the caller's dtype before the activation, which is the rounding upstream's conv output takes.

    ``weight`` is ``[channels, kernel]``, as ``conv1d.weight.squeeze(1)`` gives it. ``hidden_states`` is
    ``[batch, sequence, channels]`` or ``[batch, channels, sequence]``, and the result keeps its shape and layout.
    ``seq_idx`` is a packed row's ``[batch, sequence]`` document numbers: a document's conv reads none of the tokens
    before it, which is what ``causal_conv1d`` does on CUDA and what upstream's own PyTorch fallback leaves out.
    ``fp32_accumulation`` sums the taps at fp32 for a narrower input, which stages the input at that width and holds
    an fp32 accumulator beside it: two fp32 buffers of the input's shape more than accumulating in its own dtype
    costs, and the width upstream's ``causal_conv1d`` sums at. Under autograd the buffers are fresh, and outside it
    they come from the workspace (``workspace`` overrides which), so a layer allocates its activation and nothing else
    after the first.
    """
    if activation not in (None, SILU):
        raise ValueError(
            f"This kernel applies silu or no activation, not {activation!r}: the mixer's `mamba_hidden_act` sets it, "
            f"and a release declaring another keeps upstream's causal_conv1d_fn."
        )
    channels = _channels_dim(hidden_states, weight)
    sequence = 1 if channels == -1 else 2
    if seq_idx is not None:
        if sequence != 1:
            raise ValueError(
                f"Document boundaries are repaired in the [batch, sequence, channels] layout, not the channels-first "
                f"{tuple(hidden_states.shape)} this call holds."
            )
        if seq_idx.shape != hidden_states.shape[:2]:
            raise ValueError(
                f"seq_idx marks one document number per position, so it is {tuple(hidden_states.shape[:2])}, not "
                f"{tuple(seq_idx.shape)}."
            )
    accum_dtype = hidden_states.dtype if hidden_states.dtype.itemsize >= 4 or not fp32_accumulation else torch.float32
    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    )
    if needs_grad and workspace is not None:
        raise RuntimeError(
            "A conv workspace holds one buffer per shape for every layer, and autograd saves this call's "
            "pre-activation for its backward: the next layer's conv would write over it before this one's gradient "
            "ran. Pass no workspace for a call that needs gradients."
        )
    pool = workspace if workspace is not None else (None if needs_grad else conv_workspace())
    shape, device = hidden_states.shape, hidden_states.device
    # The taps and the bias at the accumulation's width, once: a narrower operand per tap would cost a cast buffer
    # per tap inside TensorIterator.
    taps = weight.to(accum_dtype)
    offset_bias = None if bias is None else (bias.to(accum_dtype) if channels == -1 else bias.to(accum_dtype)[:, None])

    def run(accumulator: torch.Tensor, source: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
        return _conv_then_activation(accumulator, source, taps, offset_bias, sequence, result, activation, seq_idx)

    if pool is not None:
        destination = pool.acquire(CONV, shape, hidden_states.dtype, device)
    else:
        destination = nullcontext(torch.empty(shape, dtype=hidden_states.dtype, device=device))
    accumulating = accum_dtype == hidden_states.dtype

    with destination as result:
        if accumulating:
            return run(result, hidden_states, result)
        if pool is None:
            source = torch.empty(shape, dtype=accum_dtype, device=device).copy_(hidden_states)
            return run(torch.empty(shape, dtype=accum_dtype, device=device), source, result)
        with pool.acquire(SOURCE, shape, accum_dtype, device) as source:
            source.copy_(hidden_states)
            with pool.acquire(ACCUMULATOR, shape, accum_dtype, device) as accumulator:
                return run(accumulator, source, result)
