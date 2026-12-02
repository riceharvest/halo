"""The fused Mamba-2 SSD scan's backward, checked where it can run: the tiled algebra in float64 against autograd of
the shipped PyTorch scan, and the autograd node's own plumbing. The kernels need a CUDA device, so what executes here is
:mod:`tests.common.mamba2_ssd_reference`, which walks the same launches in the same order with the same tiles.
"""

import inspect

import pytest
import torch

from halo.kernels import mamba2_ssd, mamba2_ssd_triton
from tests.common import mamba2_ssd_reference as reference

BATCH, LENGTH, HEADS, HEAD_DIM = 2, 8, 8, 24
GROUPS, STATE, CHUNK = 2, 24, 4
GRADIENT_NAMES = ("hidden_states", "dt", "A", "B", "C", "D", "dt_bias", "initial_states")
LIMIT = (0.0, float("inf"))
_EXACT = 1e-6


def _rel(value, reference):
    """Largest difference against a reference of the same shape, per unit of that reference's largest value: the
    shipped scan is fp32 and the oracle fp64, so a summed gradient differs by its own accumulation."""
    return ((value - reference).abs().max() / reference.abs().max().clamp_min(1.0)).item()


def _inputs(dtype=torch.float64, seed=0):
    """One scan's arguments at a size gradcheck can afford, with ``A`` negative as the mixer's is."""
    generator = torch.Generator().manual_seed(seed)

    def rand(*sizes):
        return (torch.randn(*sizes, generator=generator, dtype=torch.float64) * 0.3).to(dtype)

    return {
        "hidden_states": rand(BATCH, LENGTH, HEADS, HEAD_DIM),
        "dt": rand(BATCH, LENGTH, HEADS) - 3.0,
        "A": -torch.rand(HEADS, generator=generator, dtype=torch.float64).to(dtype) - 0.1,
        "B": rand(BATCH, LENGTH, GROUPS, STATE),
        "C": rand(BATCH, LENGTH, GROUPS, STATE),
        "D": torch.randn(HEADS, generator=generator, dtype=torch.float64).to(dtype),
        "dt_bias": rand(HEADS),
        "initial_states": rand(BATCH, HEADS, HEAD_DIM, STATE),
    }


def _marked(inputs):
    return {name: value.clone().requires_grad_(True) for name, value in inputs.items()}


def _shipped(marked):
    return mamba2_ssd.chunk_scan(**marked, chunk_size=CHUNK, dt_softplus=True, return_final_states=True)


def _tiled(marked):
    return reference.forward(**marked, chunk_size=CHUNK, dt_softplus=True, return_final_states=True)


def test_the_tiled_reference_scans_as_the_shipped_one():
    """The oracle the kernels' backward is derived from is the shipped scan, to fp32's own precision."""
    marked = _marked(_inputs())
    shipped, final = _shipped(marked)
    (tiled, tiled_final), _ = _tiled(marked)
    assert (shipped - tiled).abs().max() < _EXACT
    assert (final - tiled_final).abs().max() < _EXACT


@pytest.mark.parametrize(("index", "name"), list(enumerate(GRADIENT_NAMES)))
def test_the_tiled_backward_matches_autograd(index, name):
    """Every input's gradient, through the same launches the kernels run, against autograd of the shipped scan."""
    marked = _marked(_inputs())
    shipped, final = _shipped(marked)
    _, held = _tiled(marked)
    wanted = torch.autograd.grad(shipped.sum() + final.sum(), list(marked.values()))[index]
    mine = reference.backward(
        held,
        *(marked[key] for key in ("hidden_states", "dt", "A", "D", "dt_bias", "initial_states")),
        dt_softplus=True,
        dt_limit=LIMIT,
        grad_output=torch.ones_like(shipped),
        grad_final=torch.ones_like(final),
    )[index]
    assert mine is not None and wanted is not None, name
    assert _rel(mine, wanted) < _EXACT, name


def test_the_tiled_backward_passes_gradcheck():
    """``gradcheck`` over the reference, so no path inside its tiled backward is detached from the scan. One forward
    pass per input element, so the layout is as small as the algebra allows: two chunks, one group, four heads."""
    inputs = _inputs(seed=1)
    inputs = {
        "hidden_states": inputs["hidden_states"][:1, :4, :2, :4],
        "dt": inputs["dt"][:1, :4, :2],
        "A": inputs["A"][:2],
        "B": inputs["B"][:1, :4, :1, :4],
        "C": inputs["C"][:1, :4, :1, :4],
        "D": inputs["D"][:2],
        "dt_bias": inputs["dt_bias"][:2],
        "initial_states": inputs["initial_states"][:1, :2, :4, :4],
    }
    arguments = [value.clone().requires_grad_(True) for value in inputs.values()]

    def scan(hidden, dt, a, b, c, d, dt_bias, initial_states):
        outcome, _ = reference.forward(hidden, dt, a, b, c, 2, d, dt_bias, initial_states, return_final_states=True)
        return outcome

    assert torch.autograd.gradcheck(scan, arguments, eps=1e-6, atol=1e-4, rtol=1e-3)


def test_the_fused_scan_is_an_autograd_node_with_a_backward():
    assert issubclass(mamba2_ssd_triton._Mamba2SSDTritonFn, torch.autograd.Function)
    assert mamba2_ssd_triton._Mamba2SSDTritonFn.backward is not torch.autograd.Function.backward


def test_the_backward_launches_one_kernel_per_step_of_the_tiled_algebra():
    """Six backward launches against the forward's five, each a ``triton.jit`` function of the module."""
    for name in (
        "_chunk_backward_kernel",
        "_start_grad_kernel",
        "_state_scan_backward_kernel",
        "_output_backward_kernel",
        "_c_grad_kernel",
        "_b_grad_kernel",
    ):
        kernel = getattr(mamba2_ssd_triton, name, None)
        assert kernel is not None, name
        assert getattr(kernel, "device_caches", {}) == {}, name


def test_the_gate_no_longer_refuses_a_call_that_carries_a_gradient(monkeypatch):
    """The refusal the fused scan used to make: any tensor of the call with ``requires_grad``."""
    marked = _marked(_inputs(dtype=torch.float32))
    monkeypatch.setenv("HALO_MAMBA2_SSD_TRITON", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name, value in marked.items():
        assert value.requires_grad, name
    reason = mamba2_ssd_triton.fused_scan_unsupported(
        marked["hidden_states"],
        marked["dt"],
        marked["A"],
        marked["B"],
        marked["C"],
        CHUNK,
        marked["D"],
        marked["dt_bias"],
        marked["initial_states"],
    )
    assert reason is not None and "backward" not in reason, reason


def test_the_backward_hands_chunk_size_its_own_empty_slot():
    """``chunk_size`` sits between ``C`` and ``D`` among the forward's arguments and takes no gradient, so its slot is
    the only ``None`` in the tuple and it is not the last one."""
    source = inspect.getsource(mamba2_ssd_triton._Mamba2SSDTritonFn.backward)
    returned = source.split("return d_hidden", 1)[1]
    slots = ["d_hidden", *(slot.strip() for slot in returned.split(",") if slot.strip())]
    assert slots == ["d_hidden", "d_dt", "d_A", "d_B", "d_C", "None", "d_D", "d_dt_bias", "d_initial"], slots


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
