#!/usr/bin/env python
"""The pad-free causal conv and SiLU: equality with upstream's ``F.conv1d`` path forward and backward, what it
allocates, and the workspace that hands consecutive layers the same buffers.

Upstream's numbers come from ``NemotronHMamba2Mixer``'s own ``causal_conv1d_fn``, which is the PyTorch fallback on this
venv as ``causal_conv1d`` is not installed."""

import pytest
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from transformers import NemotronHConfig

from halo.kernels.mamba2_conv import (
    ACCUMULATOR,
    CONV,
    SOURCE,
    ConvWorkspace,
    causal_conv1d_silu,
    clear_conv_workspace,
    conv_workspace,
)

DTYPES = (torch.float32, torch.bfloat16)
# Lengths on and off a multiple of each kernel, the ragged ends a stride-based conv gets wrong.
SHAPES = ((2, 64, 40, 4), (3, 33, 24, 3), (2, 17, 16, 5), (1, 9, 8, 2))


@pytest.fixture(autouse=True)
def empty_workspace():
    """The workspace is a process-wide singleton, so a case that leaves a buffer behind would hand it to the next."""
    clear_conv_workspace()
    yield
    assert conv_workspace().held == 0, "a case left a layer inside an acquired buffer"
    clear_conv_workspace()


def upstream(hidden_states, weight, bias, activation="silu"):
    """Upstream's step 2, which is the fallback body when ``causal_conv1d`` is absent: transpose, padded conv, slice."""
    channels_first = hidden_states.transpose(1, 2)
    return nemotron_modeling.causal_conv1d_fn(channels_first, weight, bias, activation=activation).transpose(1, 2)


def absolute(a, b):
    return (a.float() - b.float()).abs().max().item()


def per_document(hidden_states, weight, bias, seq_idx, activation="silu"):
    """A packed row where each document convs alone: the semantics ``causal_conv1d`` gives ``seq_idx`` on CUDA."""
    pieces = []
    for row in range(hidden_states.shape[0]):
        numbers = seq_idx[row]
        bounds = [0, *(i for i in range(1, len(numbers)) if numbers[i] != numbers[i - 1]), len(numbers)]
        for start, stop in zip(bounds[:-1], bounds[1:], strict=False):
            piece = hidden_states[row : row + 1, start:stop]
            channels_first = piece.transpose(1, 2)
            convolved = F.conv1d(
                channels_first, weight.unsqueeze(1), bias, padding=weight.shape[1] - 1, groups=weight.shape[0]
            )[:, :, : stop - start].transpose(1, 2)
            pieces.append(F.silu(convolved) if activation else convolved)
    return torch.cat([piece.reshape(-1, hidden_states.shape[-1]) for piece in pieces]).reshape(hidden_states.shape)


def operands(dtype, batch, length, channels, kernel, seed=0):
    generator = torch.Generator().manual_seed(seed)
    weight = (torch.randn(channels, kernel, generator=generator) * 0.2).to(dtype)
    bias = (torch.randn(channels, generator=generator) * 0.1).to(dtype)
    hidden_states = torch.randn(batch, length, channels, generator=generator).to(dtype)
    return hidden_states, weight, bias


class Allocated(TorchDispatchMode):
    """Every dispatched op whose output owns storage none of its inputs own: one allocator call, and its bytes."""

    def __init__(self):
        super().__init__()
        self.bytes: list[tuple[str, int]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        known = {t.untyped_storage().data_ptr() for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        for tensor in tree_leaves(out):
            if not isinstance(tensor, torch.Tensor):
                continue
            pointer = tensor.untyped_storage().data_ptr()
            if pointer and pointer not in known:
                known.add(pointer)
                self.bytes.append((str(func), tensor.numel() * tensor.element_size()))
        return out


def block_allocations(recorder, unit):
    """The allocations as large as a block. A cast of the taps costs bytes per channel, so the assertion is one block
    and nothing above it, however small the case's block is."""
    return [size for _, size in recorder.bytes if size >= unit]


def saved_bytes(call):
    """What autograd packs for ``call``'s backward, by storage."""
    packed = {}

    def pack(tensor):
        key = id(tensor.untyped_storage())
        packed.setdefault(key, (tensor.untyped_storage().nbytes(), tensor))
        return key

    def unpack(key):
        return packed[key][1]

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = call()
    total = sum(size for size, _ in packed.values())
    out.backward(torch.ones_like(out))
    return total


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch,length,channels,kernel", SHAPES)
def test_forward_matches_upstream(dtype, batch, length, channels, kernel):
    hidden_states, weight, bias = operands(dtype, batch, length, channels, kernel)
    reference = upstream(hidden_states, weight, bias)
    got = causal_conv1d_silu(hidden_states, weight, bias)
    if dtype == torch.bfloat16:
        assert torch.equal(got, reference), absolute(got, reference)
    else:
        assert absolute(got, reference) <= 4 * torch.finfo(torch.float32).eps


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch,length,channels,kernel", SHAPES)
def test_forward_matches_upstream_without_an_activation(dtype, batch, length, channels, kernel):
    hidden_states, weight, bias = operands(dtype, batch, length, channels, kernel)
    reference = upstream(hidden_states, weight, bias, activation=None)
    assert absolute(causal_conv1d_silu(hidden_states, weight, bias, None), reference) <= (
        1 if dtype == torch.bfloat16 else 4 * torch.finfo(torch.float32).eps
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch,length,channels,kernel", SHAPES)
def test_channels_first_equals_channels_last(dtype, batch, length, channels, kernel):
    """The same taps in the same order over either layout; a stride picks the elementwise loop's vectorization, so
    count a rounding and nothing more."""
    hidden_states, weight, bias = operands(dtype, batch, length, channels, kernel)
    wanted = causal_conv1d_silu(hidden_states, weight, bias)
    channels_first = causal_conv1d_silu(hidden_states.transpose(1, 2).contiguous(), weight, bias)
    difference = absolute(channels_first.transpose(1, 2), wanted)
    assert difference <= 2 * torch.finfo(dtype).eps * wanted.abs().max().item(), difference


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch,length,channels,kernel", SHAPES)
def test_no_bias(dtype, batch, length, channels, kernel):
    hidden_states, weight, _ = operands(dtype, batch, length, channels, kernel)
    reference = F.conv1d(
        hidden_states.transpose(1, 2), weight.unsqueeze(1), None, padding=kernel - 1, groups=channels
    )[:, :, :length].transpose(1, 2)
    assert absolute(causal_conv1d_silu(hidden_states, weight, None, None), reference) <= (
        1 if dtype == torch.bfloat16 else 4 * torch.finfo(torch.float32).eps
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch,length,channels,kernel", SHAPES)
def test_backward_matches_upstream(dtype, batch, length, channels, kernel):
    hidden_states, weight, bias = operands(dtype, batch, length, channels, kernel)
    cotangent = torch.randn_like(hidden_states)
    gradients = []
    for kernel_call in (upstream, causal_conv1d_silu):
        x, w, b = hidden_states.clone().requires_grad_(True), weight.clone(), bias.clone().requires_grad_(True)
        w.requires_grad_(True)
        kernel_call(x, w, b).backward(cotangent)
        gradients.append((x.grad, w.grad, b.grad))
    (x_ref, w_ref, b_ref), (x_got, w_got, b_got) = gradients
    if dtype == torch.bfloat16:
        # One rounding of the accumulation order: relative to each gradient's own magnitude.
        for got, reference in ((x_got, x_ref), (w_got, w_ref), (b_got, b_ref)):
            assert absolute(got, reference) <= 2 * torch.finfo(torch.bfloat16).eps * reference.abs().max().item()
    else:
        for got, reference in ((x_got, x_ref), (w_got, w_ref), (b_got, b_ref)):
            assert absolute(got, reference) <= 64 * torch.finfo(torch.float32).eps * max(
                reference.abs().max().item(), 1.0
            )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch,length,channels,kernel", SHAPES)
def test_documents_do_not_read_across_their_boundary(dtype, batch, length, channels, kernel):
    hidden_states, weight, bias = operands(dtype, batch, length, channels, kernel, seed=7)
    # A row of documents of every awkward length: one token, one shorter than the kernel, one longer.
    borders = [0, 1, 4, 5, 6, length]
    seq_idx = torch.zeros(batch, length, dtype=torch.int32)
    for row in range(batch):
        numbers = torch.zeros(length, dtype=torch.int32)
        for number, (start, stop) in enumerate(zip(borders[:-1], borders[1:], strict=False)):
            numbers[start:stop] = number
        seq_idx[row] = numbers
    reference = per_document(hidden_states, weight, bias, seq_idx)
    got = causal_conv1d_silu(hidden_states, weight, bias, seq_idx=seq_idx)
    tolerance = 1 if dtype == torch.bfloat16 else 64 * torch.finfo(torch.float32).eps
    assert absolute(got, reference) <= tolerance


def test_documents_hold_their_own_tokens_exactly():
    """A row where the second document's tokens alone decide its own conv output: the first document is noise."""
    torch.manual_seed(11)
    length, channels, kernel = 12, 6, 4
    weight = torch.randn(channels, kernel) * 0.3
    bias = torch.randn(channels) * 0.1
    hidden_states = torch.randn(1, length, channels)
    seq_idx = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.int32)
    got = causal_conv1d_silu(hidden_states, weight, bias, seq_idx=seq_idx)
    louder = hidden_states.clone()
    louder[:, :6] += 100.0
    again = causal_conv1d_silu(louder, weight, bias, seq_idx=seq_idx)
    assert torch.equal(got[:, 6:], again[:, 6:]), "the second document read the first one's tokens"


@pytest.mark.parametrize("dtype", DTYPES)
def test_documents_match_a_float64_reference_as_closely_as_upstream(dtype):
    hidden_states, weight, bias = operands(dtype, 2, 24, 10, 4, seed=5)
    seq_idx = torch.tensor([[0] * 9 + [1] * 7 + [2] * 8] * 2, dtype=torch.int32)
    wide = per_document(hidden_states.double(), weight.double(), bias.double(), seq_idx)
    ours = absolute(causal_conv1d_silu(hidden_states, weight, bias, seq_idx=seq_idx), wide)
    theirs = absolute(per_document(hidden_states, weight, bias, seq_idx), wide)
    assert ours <= theirs + 2 * torch.finfo(dtype).eps * wide.abs().max().item()


@pytest.mark.parametrize("dtype", DTYPES)
def test_no_padded_buffer_and_no_contiguous_copy(dtype):
    hidden_states, weight, bias = operands(dtype, 1, 32, 40, 4)
    unit = hidden_states.numel() * hidden_states.element_size()
    padded = (32 + 4 - 1) * 40 * hidden_states.element_size()
    with torch.no_grad():
        causal_conv1d_silu(hidden_states, weight, bias)  # fills the workspace
        recorder = Allocated()
        with recorder:
            causal_conv1d_silu(hidden_states, weight, bias)
    sizes = [size for _, size in recorder.bytes]
    assert not any(size == padded for size in sizes), "the padded copy is still there"
    assert max(sizes) <= unit, f"an allocation larger than one [batch, sequence, channels] block: {sizes}"
    assert block_allocations(recorder, unit) == [unit], f"one layer of the conv allocated {sizes}"


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_gapped_view_needs_no_contiguous_copy(dtype):
    """The mixer hands the conv a column block of ``in_proj``'s output, whose rows are wider than the block. Nothing
    here asks torch for a contiguous copy of it."""
    generator = torch.Generator().manual_seed(3)
    channels, wide = 24, 96
    weight = (torch.randn(channels, 4, generator=generator) * 0.2).to(dtype)
    bias = (torch.randn(channels, generator=generator) * 0.1).to(dtype)
    projection = torch.randn(2, 20, wide, generator=generator).to(dtype)
    block = projection.narrow(2, 8, channels)
    assert not block.is_contiguous(), "the block must be a gapped view for this to mean anything"
    wanted = causal_conv1d_silu(block.clone(), weight, bias)
    recorder = Allocated()
    with torch.no_grad(), recorder:
        got = causal_conv1d_silu(block, weight, bias)
    assert torch.equal(got, wanted)
    unit = block.numel() * block.element_size()
    assert block_allocations(recorder, unit) == [unit], f"one layer allocated {recorder.bytes}"
    assert max(size for _, size in recorder.bytes) == unit, "nothing may exceed a block"


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_workspace_leaves_one_allocation_per_layer(dtype):
    hidden_states, weight, bias = operands(dtype, 1, 32, 40, 4)
    with torch.no_grad():
        causal_conv1d_silu(hidden_states, weight, bias)  # fills the workspace
        recorder = Allocated()
        with recorder:
            causal_conv1d_silu(hidden_states, weight, bias)
    unit = hidden_states.numel() * hidden_states.element_size()
    assert block_allocations(recorder, unit) == [unit], f"one layer allocated {recorder.bytes}, not the activation"


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_grad_carrying_call_takes_no_workspace(dtype):
    """Autograd saves the pre-activation, so a shared buffer would be written over before its gradient ran."""
    hidden_states, weight, bias = operands(dtype, 1, 16, 8, 4)
    x = hidden_states.clone().requires_grad_(True)
    causal_conv1d_silu(x, weight, bias).sum().backward()
    assert len(conv_workspace()) == 0
    with pytest.raises(RuntimeError, match="holds one buffer per shape"):
        causal_conv1d_silu(x, weight, bias, workspace=conv_workspace())


@pytest.mark.parametrize("dtype", DTYPES)
def test_consecutive_layers_get_the_same_storage(dtype):
    hidden_states, weight, bias = operands(dtype, 2, 24, 16, 4)
    pooled, outputs = [], []
    with torch.no_grad():
        for _ in range(3):
            outputs.append(causal_conv1d_silu(hidden_states, weight, bias))
            pooled.append(
                [conv_workspace()._buffers[key].untyped_storage().data_ptr() for key in conv_workspace()._buffers]
            )
            assert conv_workspace().held == 0
    assert len({tuple(pointers) for pointers in pooled}) == 1, f"three layers held {pooled}, not one set"
    reused = set(pooled[0])
    assert all(out.untyped_storage().data_ptr() not in reused for out in outputs), (
        "the returned activation must own storage of its own: autograd keeps it, and a shared one would be written over"
    )
    assert sorted({key[0] for key in conv_workspace()._buffers}) == (
        [CONV] if dtype == torch.float32 else [ACCUMULATOR, CONV, SOURCE]
    )


def test_a_workspace_change_of_shape_between_layers_allocates_again():
    hidden_states, weight, bias = operands(torch.float32, 1, 24, 16, 4)
    with torch.no_grad():
        causal_conv1d_silu(hidden_states, weight, bias)
        shorter, _, _ = operands(torch.float32, 1, 12, 16, 4)
        causal_conv1d_silu(shorter, weight, bias)
    assert len(conv_workspace()) == 2, "each length keeps its own buffer"


def test_a_shape_change_while_a_layer_is_inside_raises():
    workspace = ConvWorkspace("probe")
    with workspace.acquire(CONV, (1, 8, 4), torch.float32, torch.device("cpu")) as first:
        with pytest.raises(RuntimeError, match="cannot change shape while a layer is inside it"):
            with workspace.acquire(CONV, (1, 16, 4), torch.float32, torch.device("cpu")):
                pass
        with pytest.raises(RuntimeError, match="still held"):
            with workspace.acquire(CONV, (1, 8, 4), torch.float32, torch.device("cpu")):
                pass
        assert first.numel() == 32
    assert workspace.held == 0


def test_a_different_dtype_or_device_gets_its_own_buffer():
    workspace = ConvWorkspace("probe")
    with workspace.acquire(CONV, (1, 8, 4), torch.float32, torch.device("cpu")) as single:
        with workspace.acquire(CONV, (1, 8, 4), torch.bfloat16, torch.device("cpu")) as half:
            assert single.dtype == torch.float32 and half.dtype == torch.bfloat16
            assert single.data_ptr() != half.data_ptr()
    assert len(workspace) == 2


def test_clearing_refuses_while_a_layer_holds_a_buffer():
    workspace = ConvWorkspace("probe")
    with workspace.acquire(ACCUMULATOR, (1, 8, 4), torch.float32, torch.device("cpu")):
        with pytest.raises(RuntimeError, match="pull storage out from under"):
            workspace.clear()
    workspace.clear()
    assert len(workspace) == 0


def test_an_unknown_activation_raises():
    hidden_states, weight, bias = operands(torch.float32, 1, 8, 4, 3)
    with pytest.raises(ValueError, match="silu or no activation"):
        causal_conv1d_silu(hidden_states, weight, bias, "gelu")


def test_a_channels_first_call_with_documents_raises():
    hidden_states, weight, bias = operands(torch.float32, 1, 8, 4, 3)
    seq_idx = torch.zeros(1, 8, dtype=torch.int32)
    with pytest.raises(ValueError, match="repair.*channels-first|channels-first"):
        causal_conv1d_silu(hidden_states.transpose(1, 2).contiguous(), weight, bias, seq_idx=seq_idx)


def test_a_sequence_shorter_than_the_kernel_is_all_pad():
    hidden_states, weight, bias = operands(torch.float32, 1, 2, 6, 5)
    reference = upstream(hidden_states, weight, bias)
    assert absolute(causal_conv1d_silu(hidden_states, weight, bias), reference) <= 4 * torch.finfo(torch.float32).eps


@pytest.mark.parametrize("dtype", DTYPES)
def test_autograd_saves_less_than_upstream(dtype):
    hidden_states, weight, bias = operands(dtype, 1, 32, 40, 4)
    unit = hidden_states.numel() * hidden_states.element_size()

    def upstream_call():
        x = hidden_states.clone().requires_grad_(True)
        return upstream(x, weight, bias)

    def ours_call():
        x = hidden_states.clone().requires_grad_(True)
        return causal_conv1d_silu(x, weight, bias)

    assert saved_bytes(ours_call) <= saved_bytes(upstream_call) - unit // 2


def _mixer(channels=40, heads=4, head_dim=8, groups=2, state=8, kernel=4):
    config = NemotronHConfig(
        hidden_size=32,
        intermediate_size=channels,
        mamba_num_heads=heads,
        mamba_head_dim=head_dim,
        ssm_state_size=state,
        n_groups=groups,
        conv_kernel=kernel,
        chunk_size=8,
        layers_block_type=["linear_attention", "moe", "full_attention"],
        mlp_hidden_act="relu2",
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    torch.manual_seed(0)
    return nemotron_modeling.NemotronHMamba2Mixer(config, layer_idx=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_mixer_reads_the_same_activation_with_the_conv_replaced(dtype, monkeypatch):
    """The wiring the family patch would insert: the mixer hands its [batch, sequence, channels] block straight to
    this kernel, and its output and every gradient are upstream's."""
    mixer = _mixer().to(dtype)
    hidden_states = torch.randn(2, 16, 32, dtype=dtype)

    reference = mixer(hidden_states.clone().requires_grad_(True))
    reference.sum().backward()
    reference_grads = [p.grad.clone() for p in mixer.parameters()]

    def replaced(hidden_states_B_C, weight, bias=None, activation=None, **kwargs):
        blocked = causal_conv1d_silu(hidden_states_B_C.transpose(1, 2), weight, bias, activation)
        return blocked.transpose(1, 2)

    monkeypatch.setattr(nemotron_modeling, "causal_conv1d_fn", replaced)
    mixer.zero_grad(set_to_none=True)
    got = mixer(hidden_states.clone().requires_grad_(True))
    got.sum().backward()
    tolerance = 1e-5 if dtype == torch.float32 else 2e-2
    assert absolute(got, reference) <= tolerance, absolute(got, reference)
    for want, have in zip(reference_grads, (p.grad for p in mixer.parameters()), strict=True):
        assert absolute(have, want) <= tolerance * max(want.abs().max().item(), 1.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_accumulating_in_the_input_dtype_matches_upstream(dtype):
    """``fp32_accumulation=False`` sums the taps in the input's dtype, and allocates no fp32 staging buffer at all."""
    hidden_states, weight, bias = operands(dtype, 2, 24, 16, 4)
    reference = upstream(hidden_states, weight, bias)
    got = causal_conv1d_silu(hidden_states, weight, bias, fp32_accumulation=False)
    assert absolute(got, reference) <= 16 * torch.finfo(dtype).eps * reference.abs().max().item()
    with torch.no_grad():
        causal_conv1d_silu(hidden_states, weight, bias, fp32_accumulation=False)
        recorder = Allocated()
        with recorder:
            causal_conv1d_silu(hidden_states, weight, bias, fp32_accumulation=False)
    assert sorted({key[0] for key in conv_workspace()._buffers}) == [CONV], (
        f"summing in the input's dtype staged {list(conv_workspace()._buffers)}"
    )
    assert max(size for _, size in recorder.bytes) <= hidden_states.numel() * hidden_states.element_size()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
