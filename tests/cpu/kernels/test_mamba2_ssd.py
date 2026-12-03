#!/usr/bin/env python
"""The Mamba-2 SSD chunk scan sliced over chunks against the toolkit's grouped one: the output, the carried state and
every input's gradient over the shapes a row takes, the live bytes a scan holds against the matrix it no longer
materializes, and the fused Triton module's gate, which refuses every call on this machine and compiles nothing."""

import ast
import inspect
import pathlib
from types import SimpleNamespace

import pytest
import torch
import triton.language as tl
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import mamba2_ssd, mamba2_ssd_triton
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import _grouped_chunk_scan
from tests.common.memory import LiveTensorBytes, cleanup_memory
from tests.common.models import TINY_NEMOTRON_H_CONFIG

_SEED = 1234
_HEADS, _HEAD_DIM, _STATE, _GROUPS, _CHUNK = 8, 8, 8, 2, 8
# One chunk's masked decayed CB matrix of the release's shape: 128 heads of chunk 128 in fp32, the 8 MiB the scan holds
# per chunk per layer.
_RELEASE_ELEMENTS = 128 * 128 * 128
# A batched GEMM over a slice against one over every chunk, and a per-slice gradient accumulation against a whole
# sequence's, round fp32 differently; both stay far under this.
_EXACT = 1e-5
# The release's Mamba shape, at a length short enough for a CPU run: 128 heads of chunk 128 on head_dim 64, 128 states.
_LIGHTNING = (128, 64, 128, 8, 128)


def _rel(value: torch.Tensor, reference: torch.Tensor) -> float:
    return ((value - reference).abs().max() / reference.abs().max().clamp_min(1e-12)).item()


def _grad_tolerance(reference_grad: torch.Tensor) -> float:
    """A gradient lands in its input's dtype, and a bf16 or fp16 input takes one rounding per slice it is read in: the
    sum a sliced scan accumulates is the same value, one ulp at a time."""
    return _EXACT if reference_grad.dtype == torch.float32 else 2 * torch.finfo(reference_grad.dtype).eps


def _scan_inputs(batch: int, length: int, dtype: torch.dtype = torch.float32, requires_grad: bool = False) -> dict:
    generator = torch.Generator().manual_seed(_SEED + length)
    inputs = {
        "hidden_states": torch.randn(batch, length, _HEADS, _HEAD_DIM, generator=generator, dtype=dtype),
        "dt": torch.randn(batch, length, _HEADS, generator=generator) - 3.0,
        "B": torch.randn(batch, length, _GROUPS, _STATE, generator=generator, dtype=dtype),
        "C": torch.randn(batch, length, _GROUPS, _STATE, generator=generator, dtype=dtype),
    }
    return {key: value.requires_grad_(requires_grad) for key, value in inputs.items()}


def _scan_arguments(requires_grad: bool = False, **overrides) -> dict:
    arguments = {
        "A": -0.1 * torch.arange(1, _HEADS + 1, dtype=torch.float32),
        "chunk_size": _CHUNK,
        "D": torch.linspace(0.5, 1.5, _HEADS),
        "dt_bias": torch.linspace(-1.0, 1.0, _HEADS),
        "initial_states": None,
        "dt_softplus": True,
        "dt_limit": (0.0, float("inf")),
    }
    return {
        key: value.requires_grad_(requires_grad) if isinstance(value, torch.Tensor) else value
        for key, value in {**arguments, **overrides}.items()
    }


def _both_paths(inputs: dict, arguments: dict, **sliced) -> tuple:
    """The grouped scan and the sliced one from the same tensors: both outputs, both carried states, and the gradient of
    every tensor that takes one."""
    reference_out, reference_state = _grouped_chunk_scan(**inputs, **arguments)
    sliced_out, sliced_state = mamba2_ssd.chunk_scan(**inputs, **arguments, return_final_states=True, **sliced)
    named = {**inputs, **{key: arguments[key] for key in ("A", "D", "dt_bias", "initial_states")}}
    differentiable = {name: tensor for name, tensor in named.items() if tensor is not None and tensor.requires_grad}
    leaves = list(differentiable.values())
    reference_grads = torch.autograd.grad(
        reference_out.pow(2).sum() + reference_state.pow(2).sum(), leaves, allow_unused=True
    )
    sliced_grads = torch.autograd.grad(sliced_out.pow(2).sum() + sliced_state.pow(2).sum(), leaves, allow_unused=True)
    return (
        (reference_out, reference_state, dict(zip(differentiable, reference_grads, strict=True))),
        (sliced_out, sliced_state, dict(zip(differentiable, sliced_grads, strict=True))),
    )


def _assert_same(reference: tuple, sliced: tuple) -> None:
    reference_out, reference_state, reference_grads = reference
    sliced_out, sliced_state, sliced_grads = sliced
    assert sliced_out.shape == reference_out.shape
    assert sliced_state.shape == reference_state.shape
    assert _rel(sliced_out, reference_out) < _EXACT
    assert _rel(sliced_state, reference_state) < _EXACT
    assert sliced_grads.keys() == reference_grads.keys()
    for name, reference_grad in reference_grads.items():
        if reference_grad is None:
            continue
        assert _rel(sliced_grads[name], reference_grad) < _grad_tolerance(reference_grad), name


@pytest.mark.parametrize(
    ("batch", "length"),
    [(1, 1), (1, 7), (1, 8), (1, 9), (2, 24), (3, 37), (2, 129)],
    ids=[
        "one_token",
        "under_a_chunk",
        "one_chunk",
        "over_a_chunk",
        "two_rows",
        "three_rows_padded",
        "seventeen_chunks",
    ],
)
@pytest.mark.parametrize("recompute", [True, False], ids=["recompute", "retain"])
def test_the_sliced_scan_equals_the_grouped_one(batch, length, recompute):
    """Output, carried state and the gradient of every input, at one chunk per slice and at each way a row meets the
    chunk grid."""
    inputs = _scan_inputs(batch, length, requires_grad=True)
    arguments = _scan_arguments(requires_grad=True)
    per_chunk = batch * _HEADS * _CHUNK * _CHUNK
    for slice_elements in (None, per_chunk):
        reference, sliced = _both_paths(inputs, arguments, slice_elements=slice_elements, recompute=recompute)
        _assert_same(reference, sliced)


@pytest.mark.parametrize("return_final_states", [True, False], ids=["final_state", "output_only"])
def test_the_sliced_scan_carries_a_cached_state_as_the_grouped_one(return_final_states):
    """A state handed in and the state handed back, with the gradient reaching the state that started it."""
    inputs = _scan_inputs(2, 24, requires_grad=True)
    start = torch.randn(2, _HEADS, _HEAD_DIM, _STATE, generator=torch.Generator().manual_seed(_SEED))
    arguments = _scan_arguments(requires_grad=True, initial_states=start.requires_grad_(True))
    reference, sliced = _both_paths(inputs, arguments, slice_elements=2 * _HEADS * _CHUNK * _CHUNK)
    _assert_same(reference, sliced)

    reference_out = _grouped_chunk_scan(**inputs, **arguments)
    sliced_out = mamba2_ssd.chunk_scan(
        **inputs, **arguments, return_final_states=return_final_states, slice_elements=2 * _HEADS * _CHUNK * _CHUNK
    )
    assert isinstance(sliced_out, tuple) == return_final_states
    assert _rel(sliced_out[0] if return_final_states else sliced_out, reference_out[0]) < _EXACT


def test_a_bf16_row_scans_in_fp32_as_the_grouped_one():
    """The projection hands the scan bf16 hidden states and bf16 B and C; the scan accumulates in fp32 either way, and a
    bf16 input's gradient carries one rounding per slice it was read in."""
    inputs = _scan_inputs(2, 24, dtype=torch.bfloat16, requires_grad=True)
    arguments = _scan_arguments(requires_grad=True)
    reference, sliced = _both_paths(inputs, arguments, slice_elements=_HEADS * _CHUNK * _CHUNK)
    assert sliced[0].dtype == torch.float32
    _assert_same(reference, sliced)


def test_one_head_per_group_scans_as_the_grouped_one():
    """``heads_per_group`` 1 skips the group broadcast the release's 16 heads per group make."""
    heads, groups = 4, 4
    generator = torch.Generator().manual_seed(_SEED)
    inputs = {
        "hidden_states": torch.randn(1, 17, heads, _HEAD_DIM, generator=generator, requires_grad=True),
        "dt": (torch.randn(1, 17, heads, generator=generator) - 3.0).requires_grad_(True),
        "B": torch.randn(1, 17, groups, _STATE, generator=generator, requires_grad=True),
        "C": torch.randn(1, 17, groups, _STATE, generator=generator, requires_grad=True),
    }
    arguments = {
        "A": -0.1 * torch.arange(1, heads + 1, dtype=torch.float32),
        "chunk_size": _CHUNK,
        "D": torch.linspace(0.5, 1.5, heads, requires_grad=True),
        "dt_bias": torch.linspace(-1.0, 1.0, heads, requires_grad=True),
        "initial_states": None,
        "dt_softplus": True,
        "dt_limit": (0.0, float("inf")),
    }
    reference, sliced = _both_paths(inputs, arguments, slice_elements=heads * _CHUNK * _CHUNK)
    _assert_same(reference, sliced)


def test_the_mixers_scan_runs_this_modules_through_its_projection(monkeypatch):
    """The toolkit's grouped scan replaced by this module's for the whole mixer: its projection in, and its norm and
    output projection out, on the four heads per group this model's mixer carries."""
    mixer = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).eval().model.layers[0].mixer
    hidden_states = torch.randn(1, 24, mixer.hidden_size, generator=torch.Generator().manual_seed(_SEED))
    monkeypatch.setattr(nemotron_modeling, "mamba2_chunk_scan", nemotron_h._document_chunk_scan)
    with torch.no_grad():
        reference = mixer(hidden_states)
        monkeypatch.setattr(
            nemotron_h,
            "_grouped_chunk_scan",
            lambda hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit: (
                mamba2_ssd.chunk_scan(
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
                    return_final_states=True,
                    slice_elements=None,
                )
            ),
        )
        assert _rel(mixer(hidden_states), reference) < _EXACT


def test_the_layout_helpers_equal_upstreams():
    """The module carries the layout's two helpers so a kernels-only import needs no transformer; they must stay the
    release's."""
    for length in (11, 16):
        tensor = torch.randn(2, length, _HEADS, _HEAD_DIM)
        pad_size = (_CHUNK - length % _CHUNK) % _CHUNK
        assert torch.equal(
            mamba2_ssd._into_chunks(tensor, pad_size, _CHUNK),
            nemotron_modeling.reshape_into_chunks(tensor, pad_size, _CHUNK),
        )
    A = torch.randn(2, 3, _HEADS, _CHUNK)
    assert torch.equal(mamba2_ssd._segment_sum(A), nemotron_modeling.segment_sum(A))


def test_a_whole_chunk_grid_is_read_through_a_view():
    """A block that ends on the grid costs no copy, which is what keeps the padded row's scan to one of its own."""
    hidden = torch.randn(1, 24, _HEADS, _HEAD_DIM)
    storage = hidden.untyped_storage().data_ptr()
    assert mamba2_ssd._block(hidden, 0, 24, _CHUNK).untyped_storage().data_ptr() == storage
    assert mamba2_ssd._block(hidden, 8, 16, _CHUNK).untyped_storage().data_ptr() == storage
    partial = mamba2_ssd._block(hidden, 16, 32, _CHUNK)
    assert partial.shape == (1, 2, _CHUNK, _HEADS, _HEAD_DIM)
    assert partial.untyped_storage().data_ptr() != storage, "a block past the sequence pads rather than over-reads"
    assert torch.equal(partial[0, 1], torch.zeros_like(partial[0, 1]))


def test_a_slice_holds_at_most_its_element_budget():
    assert mamba2_ssd._slice_chunks(1, 128, 128, 256, 8 * _RELEASE_ELEMENTS) == 8
    assert mamba2_ssd._slice_chunks(1, 128, 128, 256, _RELEASE_ELEMENTS) == 1
    assert mamba2_ssd._slice_chunks(1, 128, 128, 256, _RELEASE_ELEMENTS // 2) == 1
    assert mamba2_ssd._slice_chunks(1, 128, 128, 4, 8 * _RELEASE_ELEMENTS) == 4
    assert mamba2_ssd._slice_chunks(1, 128, 128, 256, None) == 256
    with pytest.raises(ValueError, match="holds no element"):
        mamba2_ssd._slice_chunks(1, 128, 128, 256, 0)


def test_a_shape_is_planned_once_in_the_log(caplog, monkeypatch):
    """A step logs its slicing once rather than once per Mamba layer; the plans are module state, so start empty."""
    monkeypatch.setattr(mamba2_ssd, "_reported_plans", set())
    caplog.set_level("INFO", logger="halo.kernels.mamba2_ssd")
    inputs = _scan_inputs(1, 5, requires_grad=False)
    arguments = _scan_arguments()
    for _ in range(3):
        mamba2_ssd.chunk_scan(**inputs, **arguments, slice_elements=_HEADS * _CHUNK * _CHUNK)
    plans = [record.message for record in caplog.records if "chunk(s) per slice" in record.message]
    assert len(plans) == 1
    assert "1x1 chunks" in plans[0] and "1 chunk(s) per slice" in plans[0]


def _lightning_inputs(length: int, requires_grad: bool) -> dict:
    heads, head_dim, state, groups, chunk = _LIGHTNING
    generator = torch.Generator().manual_seed(_SEED)
    return {
        "hidden_states": torch.randn(1, length, heads, head_dim, generator=generator).requires_grad_(requires_grad),
        "dt": (torch.randn(1, length, heads, generator=generator) - 3.0).requires_grad_(requires_grad),
        "B": torch.randn(1, length, groups, state, generator=generator).requires_grad_(requires_grad),
        "C": torch.randn(1, length, groups, state, generator=generator).requires_grad_(requires_grad),
    }


def _lightning_arguments() -> dict:
    heads, head_dim, state, groups, chunk = _LIGHTNING
    return {
        "A": -0.1 * torch.arange(1, heads + 1, dtype=torch.float32),
        "chunk_size": chunk,
        "D": torch.ones(heads),
        "dt_bias": torch.full((heads,), -2.0),
        "initial_states": None,
        "dt_softplus": True,
        "dt_limit": (0.0, float("inf")),
    }


def _peak(log: dict, label: str, body, length: int) -> int:
    """The most live tensor bytes a forward and its backward hold, measured by :class:`LiveTensorBytes`."""
    inputs = _lightning_inputs(length, requires_grad=True)
    with LiveTensorBytes() as meter:
        body(inputs)
    log[label] = meter.peak
    del inputs
    cleanup_memory()
    return meter.peak


def test_the_sliced_scan_holds_a_slice_where_the_grouped_one_holds_every_chunk():
    """The release's Mamba shape at 2048 tokens, forward and backward, as the live tensor bytes the run holds: 732.0 MiB
    for the reference, 725.0 MiB for the same scan with every chunk in one slice, and 466.1 MiB at one chunk per slice.
    Slicing is what removes the masked decayed CB matrix and the ``L`` beside it, so the last two differ by more than
    one of them."""
    heads, chunk = _LIGHTNING[0], _LIGHTNING[4]
    length = 2048
    arguments = _lightning_arguments()

    def reference(inputs):
        out, _ = _grouped_chunk_scan(**inputs, **arguments)
        torch.autograd.grad(out.pow(2).sum(), list(inputs.values()))

    def unsliced(inputs):
        out, _ = mamba2_ssd.chunk_scan(**inputs, **arguments, return_final_states=True, slice_elements=None)
        torch.autograd.grad(out.pow(2).sum(), list(inputs.values()))

    def sliced(inputs):
        out, _ = mamba2_ssd.chunk_scan(
            **inputs, **arguments, return_final_states=True, slice_elements=heads * chunk * chunk
        )
        torch.autograd.grad(out.pow(2).sum(), list(inputs.values()))

    peaks = {}
    _peak(peaks, "grouped", reference, length)
    _peak(peaks, "one_slice", unsliced, length)
    _peak(peaks, "sliced", sliced, length)
    # The matrix a slice no longer holds, fp32.
    matrix = (length // chunk) * heads * chunk * chunk * 4
    assert peaks["sliced"] < peaks["grouped"]
    assert peaks["one_slice"] - peaks["sliced"] > matrix


# The fused scan's gate: shapes and a device the kernels declare, without a GPU to run them on.


def _stub(dtype: torch.dtype, shape: tuple[int, ...], device: str = "cuda", requires_grad: bool = False):
    return SimpleNamespace(device=torch.device(device), dtype=dtype, shape=shape, requires_grad=requires_grad)


def _fused_call(**overrides) -> SimpleNamespace:
    heads, head_dim, state, groups, chunk = _LIGHTNING
    length = 2 * chunk
    arguments = {
        "hidden_states": _stub(torch.bfloat16, (1, length, heads, head_dim)),
        "dt": _stub(torch.float32, (1, length, heads)),
        "A": _stub(torch.float32, (heads,)),
        "B": _stub(torch.float32, (1, length, groups, state)),
        "C": _stub(torch.float32, (1, length, groups, state)),
        "chunk_size": chunk,
        "D": _stub(torch.float32, (heads,)),
        "dt_bias": _stub(torch.float32, (heads,)),
        "initial_states": None,
    }
    return SimpleNamespace(**{**arguments, **overrides})


@pytest.fixture
def cuda_present(monkeypatch):
    """A CUDA device the gate believes in, with no kernel behind it: the machine has none."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


@pytest.fixture
def fused_knob(monkeypatch):
    monkeypatch.setenv("HALO_MAMBA2_SSD_TRITON", "1")


@pytest.fixture
def warmed(monkeypatch):
    monkeypatch.setattr(
        mamba2_ssd_triton,
        "_compiled_variants",
        {
            mamba2_ssd_triton.variant_key(
                torch.device("cuda"), torch.bfloat16, _LIGHTNING[1], _LIGHTNING[2], _LIGHTNING[4], 16
            )
        },
    )


def _reason(**overrides) -> str | None:
    call = _fused_call(**overrides)
    return mamba2_ssd_triton.fused_scan_unsupported(
        call.hidden_states, call.dt, call.A, call.B, call.C, call.chunk_size, call.D, call.dt_bias, call.initial_states
    )


def test_importing_the_fused_module_compiles_nothing():
    """The kernels are decorated, not built: this machine has no GPU to build them for."""
    assert mamba2_ssd_triton.compiled_variants() == frozenset()
    for kernel in (
        mamba2_ssd_triton._decay_kernel,
        mamba2_ssd_triton._intra_chunk_kernel,
        mamba2_ssd_triton._chunk_states_kernel,
        mamba2_ssd_triton._state_scan_kernel,
        mamba2_ssd_triton._output_kernel,
    ):
        assert getattr(kernel, "device_caches", {}) == {}, kernel


def test_the_fused_kernels_are_triton_jitted_functions_of_the_module():
    tree = ast.parse(pathlib.Path(mamba2_ssd_triton.__file__).read_text())
    decorated = {
        node.name: [ast.unparse(decorator) for decorator in node.decorator_list]
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    for name in (
        "_decay_kernel",
        "_intra_chunk_kernel",
        "_chunk_states_kernel",
        "_state_scan_kernel",
        "_output_kernel",
        "_start_grad_kernel",
        "_state_scan_backward_kernel",
        "_output_backward_kernel",
        "_chunk_backward_kernel",
        "_c_grad_kernel",
        "_b_grad_kernel",
        "_position_backward_kernel",
    ):
        assert any("triton.jit" in decorator for decorator in decorated[name]), name
    assert not any("triton.jit" in decorator for decorator in decorated["chunk_scan"])


def test_the_gate_refuses_the_fused_scan_with_its_knob_off(monkeypatch):
    monkeypatch.delenv("HALO_MAMBA2_SSD_TRITON", raising=False)
    assert _reason() == "HALO_MAMBA2_SSD_TRITON is off"


def test_the_gate_refuses_the_fused_scan_with_no_cuda_device_behind_the_name(fused_knob, monkeypatch):
    """The caller names a CUDA device and this machine has none: the knob cannot open the path on its word alone. The
    absence is stated rather than left to the host, so a machine with a card runs this too."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _reason() == "the fused scan needs a CUDA device, got cuda"


def test_the_gate_refuses_a_layout_that_was_never_warmed(fused_knob, cuda_present):
    assert _reason() == "the fused scan is not warmed for this layout"


def test_the_gate_opens_for_a_warmed_cuda_layout(fused_knob, cuda_present, warmed):
    assert _reason() is None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"chunk_size": 96}, "power-of-two chunk_size"),
        ({"chunk_size": 256}, "power-of-two chunk_size"),
        ({"hidden_states": _stub(torch.bfloat16, (1, 256, 128, 24))}, "power-of-two head_dim"),
        ({"B": _stub(torch.float32, (1, 256, 8, 96))}, "power-of-two state_size"),
        ({"B": _stub(torch.float32, (1, 256, 7, 128))}, "do not group over"),
        ({"hidden_states": _stub(torch.bfloat16, (1, 255, 128, 64))}, "length on the chunk grid"),
        ({"hidden_states": _stub(torch.float16, (1, 256, 128, 64))}, "not warmed"),
        ({"dt": _stub(torch.bfloat16, (1, 256, 128))}, "fp32 dt, A, B, C"),
    ],
    ids=[
        "chunk_not_power_of_two",
        "chunk_too_wide",
        "head_dim_not_power_of_two",
        "state_size_not_power_of_two",
        "heads_over_groups",
        "length_off_the_grid",
        "dtype_not_warmed",
        "dt_not_fp32",
    ],
)
def test_the_gate_refuses_a_layout_the_kernels_do_not_declare(fused_knob, cuda_present, warmed, overrides, match):
    assert match in (_reason(**overrides) or "")


def test_a_cpu_call_takes_the_pytorch_path_and_launches_no_kernel(fused_knob, monkeypatch):
    """The knob on and this machine's device: the dispatcher still returns the PyTorch scan, bit for bit."""
    monkeypatch.setattr(
        mamba2_ssd_triton, "_launch", lambda *_args, **_kwargs: pytest.fail("launched a kernel off CUDA")
    )
    inputs = _scan_inputs(2, 24)
    arguments = _scan_arguments()
    assert torch.equal(
        mamba2_ssd_triton.chunk_scan(**inputs, **arguments),
        mamba2_ssd.chunk_scan(**inputs, **arguments),
    )
    assert mamba2_ssd_triton.compiled_variants() == frozenset()


def test_the_dispatcher_reaches_the_launcher_only_through_an_open_gate(fused_knob, cuda_present, warmed, monkeypatch):
    """A warmed layout on a CUDA device is the one call the kernel path serves; it is stubbed here, as this machine
    cannot run it."""
    calls = []
    held = mamba2_ssd_triton._Forward(*(torch.zeros(1) for _ in mamba2_ssd_triton._Forward._fields))
    monkeypatch.setattr(mamba2_ssd_triton, "_launch", lambda *args: calls.append(args) or held)
    call = _fused_call()
    output = mamba2_ssd_triton.chunk_scan(
        call.hidden_states, call.dt, call.A, call.B, call.C, call.chunk_size, D=call.D, dt_bias=call.dt_bias
    )
    assert len(calls) == 1 and output.shape == (1,)


def test_warming_with_the_knob_off_compiles_nothing(monkeypatch):
    monkeypatch.delenv("HALO_MAMBA2_SSD_TRITON", raising=False)
    monkeypatch.setattr(mamba2_ssd_triton, "_launch", lambda *_args, **_kwargs: pytest.fail("warmed an unused path"))
    mamba2_ssd_triton.warm_fused_scan_kernels(torch.device("cpu"), torch.bfloat16, 128, 64, 128, 8, 128)
    assert mamba2_ssd_triton.compiled_variants() == frozenset()


def test_a_warming_call_refuses_a_layout_the_kernels_do_not_declare(fused_knob, cuda_present, monkeypatch):
    """The layout is refused before a probe tensor is allocated on the device."""
    monkeypatch.setattr(mamba2_ssd_triton, "_launch", lambda *_args, **_kwargs: pytest.fail("warmed a refused layout"))
    with pytest.raises(ValueError, match="power-of-two chunk_size"):
        mamba2_ssd_triton.warm_fused_scan_kernels(torch.device("cuda"), torch.bfloat16, 128, 64, 128, 8, 96)
    assert mamba2_ssd_triton.compiled_variants() == frozenset()


def test_the_backward_rebuilds_the_decay_tiles_instead_of_holding_them():
    """Each position's cumulated decay and each chunk's total are arithmetic on the decayed ``dt``, which the node
    already saves. Holding them as well costs ``batch * length * heads`` fp32 per layer, and the release's shape is
    16 MiB a layer at 32k tokens: the backward asks the same helper the forward did for them."""
    forward = inspect.getsource(mamba2_ssd_triton._Mamba2SSDTritonFn.forward)
    backward = inspect.getsource(mamba2_ssd_triton._Mamba2SSDTritonFn.backward)
    assert "held.cumsum" not in forward, "the cumulated decay is saved across the network again"
    assert "held.totals" not in forward, "the chunk totals are saved across the network again"
    assert "_decay_tiles(" in backward, "the backward does not rebuild the tiles"


def test_the_intra_chunk_decay_floors_its_gap_before_the_exponential():
    """Above the diagonal the decayed gap is positive -- up to a chunk's whole total decay, -90 at a release-scale
    ``A * dt`` -- and ``exp`` of that is an infinity. Both kernels floor the gap rather than the exponential, so no
    infinity is ever formed, and the floor is spelled once as a constexpr Triton can read from a kernel."""
    assert isinstance(mamba2_ssd_triton._MASKED_GAP, tl.constexpr)
    tree = ast.parse(pathlib.Path(mamba2_ssd_triton.__file__).read_text())
    bodies = {
        node.name: ast.get_source_segment(pathlib.Path(mamba2_ssd_triton.__file__).read_text(), node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    for name in ("_intra_chunk_kernel", "_chunk_backward_kernel"):
        assert "_MASKED_GAP" in bodies[name], f"{name} exponentiates the unmasked gap"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
