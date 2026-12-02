#!/usr/bin/env python
"""tanh-GEGLU parity on the layer that selects and defines the kernel: the probe must reject exact GELU, the eager
combine must be the tanh formula's constants, ``GluCombine.packed`` must match the two-tensor combine half for half,
and the eager backward must match the derivative in ``_tanh_gelu_mul_grad_analytic``. The Triton kernel runs only on
CUDA; ``tests/gpu/kernels/test_fused_glu.py`` pins it against this eager reference."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import fused_glu
from halo.kernels.fused_glu import (
    GluCombine,
    gelu_tanh_mul_eager,
    is_gelu_tanh_activation,
    resolve_fused_glu_mul,
)

# The kernel's constants (``_GELU_SQRT_2_OVER_PI`` / ``_GELU_TANH_COEFF``), spelled as math so a repin shows up here.
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
TANH_GELU_CUBIC = 0.044715
ROWS, WIDTH = 6, 12


def _tanh_gelu(x: torch.Tensor) -> torch.Tensor:
    """``0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))`` written out, the form the kernel hardcodes."""
    return 0.5 * x * (1.0 + torch.tanh(SQRT_2_OVER_PI * (x + TANH_GELU_CUBIC * x.pow(3))))


def _tanh_gelu_mul_grad_analytic(
    gate: torch.Tensor, up: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(d/dgate, d/dup)`` of ``_tanh_gelu(gate) * up``, differentiated by hand.

    With ``u = tanh(sqrt(2/pi)*(x + 0.044715*x^3))`` and ``du = sqrt(2/pi)*(1 + 3*0.044715*x^2)``,
    ``d/dx = 0.5*(1 + u) + 0.5*x*(1 - u^2)*du`` and ``d/dup = _tanh_gelu(x)``.
    """
    inner = torch.tanh(SQRT_2_OVER_PI * (gate + TANH_GELU_CUBIC * gate.pow(3)))
    d_inner = SQRT_2_OVER_PI * (1.0 + 3.0 * TANH_GELU_CUBIC * gate.square())
    d_gate = 0.5 * (1.0 + inner) + 0.5 * gate * (1.0 - inner.square()) * d_inner
    return grad_out * up * d_gate, grad_out * _tanh_gelu(gate)


def _erf_gelu_mul_grad_analytic(
    gate: torch.Tensor, up: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The same derivative for exact GELU, ``x*Phi(x)``: ``d/dx = Phi(x) + x*phi(x)``. The negative control."""
    cdf = 0.5 * (1.0 + torch.erf(gate / math.sqrt(2.0)))
    d_gate = cdf + gate * torch.exp(-0.5 * gate.square()) / math.sqrt(2.0 * math.pi)
    return grad_out * up * d_gate, grad_out * gate * cdf


def _operands(dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gate values wide enough to reach both saturating tails, where the tanh and exact forms part furthest."""
    generator = torch.Generator().manual_seed(0)
    gate = 3.0 * torch.randn(ROWS, WIDTH, generator=generator, dtype=torch.float32).to(dtype)
    up = torch.randn(ROWS, WIDTH, generator=generator, dtype=torch.float32).to(dtype)
    return gate, up, torch.randn(ROWS, WIDTH, generator=generator, dtype=torch.float32).to(dtype)


def test_the_probe_input_separates_tanh_gelu_from_exact_gelu():
    """The gate compares bit for bit, so the probe vector must reach the region where the two forms disagree."""
    probe = torch.tensor(fused_glu._ACTIVATION_PROBE_INPUT, dtype=torch.float32)
    approximated, exact = F.gelu(probe, approximate="tanh"), F.gelu(probe)

    diverging = torch.nonzero(approximated != exact).flatten()
    assert diverging.numel() >= 4
    assert {bool(probe[index] < 0) for index in diverging} == {True, False}
    assert (approximated - exact).abs().max() > 1e-4


def test_the_gate_rejects_exact_gelu_and_arms_on_the_tanh_approximation():
    """The kernel hardcodes the tanh approximation, so exact GELU must resolve to no combine at all."""
    assert is_gelu_tanh_activation(lambda x: F.gelu(x, approximate="tanh"))
    assert not is_gelu_tanh_activation(F.gelu)
    assert not is_gelu_tanh_activation(lambda x: F.gelu(x))
    assert resolve_fused_glu_mul(lambda x: F.gelu(x, approximate="tanh")) == GluCombine.gelu_tanh()
    assert resolve_fused_glu_mul(F.gelu) is None


def test_the_eager_combine_is_the_tanh_gelu_formula():
    """The kernel is checked against this combine on GPU, so the ``constexpr`` pair the kernel carries must be the pair
    written here: ``F.gelu`` alone pins neither."""
    assert fused_glu._GELU_SQRT_2_OVER_PI.value == SQRT_2_OVER_PI
    assert fused_glu._GELU_TANH_COEFF.value == TANH_GELU_CUBIC

    gate, up, _ = _operands()

    out = gelu_tanh_mul_eager(gate, up)

    assert torch.equal(out, F.gelu(gate, approximate="tanh") * up)
    assert torch.equal(GluCombine.gelu_tanh()(gate, up), out)
    torch.testing.assert_close(out, _tanh_gelu(gate) * up, rtol=1e-6, atol=1e-6)
    assert not torch.equal(out, F.gelu(gate) * up)


def test_the_packed_combine_reads_the_gate_from_the_first_width_columns():
    gate, up, _ = _operands()
    packed = GluCombine.gelu_tanh()
    gate_up = torch.cat((gate, up), dim=-1)

    by_halves = gelu_tanh_mul_eager(gate_up[:, :WIDTH], gate_up[:, WIDTH:])
    assert torch.equal(packed.packed(gate_up), by_halves)

    # The convention itself: the first width columns are the gate, so a package the other way round is the combine
    # of the swapped operands and a different answer.
    swapped = torch.cat((up, gate), dim=-1)
    assert torch.equal(packed.packed(swapped), gelu_tanh_mul_eager(swapped[:, :WIDTH], swapped[:, WIDTH:]))
    assert not torch.equal(packed.packed(swapped), by_halves)


def test_the_packed_backward_writes_one_gradient_buffer_in_the_same_convention():
    """``_FusedPackedGLU.backward`` fills ``[dgate | dup]`` in one buffer, so the two-tensor gradient of the same
    halves must concatenate to it. Fed the same strided views: CPU tanh-GELU rounds one ulp apart from the
    contiguous kernel."""
    gate, up, grad_out = _operands()
    gate_up = torch.cat((gate, up), dim=-1)

    packed_input = gate_up.clone().requires_grad_(True)
    (packed_grad,) = torch.autograd.grad(GluCombine.gelu_tanh().packed(packed_input), packed_input, grad_out)
    reference = gate_up.clone().requires_grad_(True)
    gate_in, up_in = reference[:, :WIDTH], reference[:, WIDTH:]

    by_halves = torch.autograd.grad(gelu_tanh_mul_eager(gate_in, up_in), (gate_in, up_in), grad_out)

    assert torch.equal(packed_grad, torch.cat(by_halves, dim=-1))


def test_arming_the_kernel_gate_does_not_change_a_cpu_result(monkeypatch):
    """``HALO_FUSED_GLU`` only routes a CUDA tensor to the kernel; on CPU both states are the same eager answer."""
    gate, up, _ = _operands()
    gate_up = torch.cat((gate, up), dim=-1)
    combine = GluCombine.gelu_tanh()

    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    disarmed = combine(gate, up), combine.packed(gate_up)
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    armed = combine(gate, up), combine.packed(gate_up)

    assert torch.equal(armed[0], disarmed[0])
    assert torch.equal(armed[1], disarmed[1])
    assert torch.equal(disarmed[0], gelu_tanh_mul_eager(gate, up))
    assert torch.equal(disarmed[1], gelu_tanh_mul_eager(gate_up[:, :WIDTH], gate_up[:, WIDTH:]))


def test_the_eager_backward_matches_the_analytic_derivative():
    """In float64 to 1e-12, so a rewrite that drops a 0.5, a factor of 3 or a sign fails; the exact-GELU derivative
    sits 1e-3 outside that, so a swap to ``F.gelu`` fails too."""
    gate, up, grad_out = _operands(torch.float64)
    gate_in, up_in = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)

    d_gate, d_up = torch.autograd.grad(gelu_tanh_mul_eager(gate_in, up_in), (gate_in, up_in), grad_out)
    expected_gate, expected_up = _tanh_gelu_mul_grad_analytic(gate, up, grad_out)

    torch.testing.assert_close(d_gate, expected_gate, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(d_up, expected_up, rtol=1e-12, atol=1e-12)

    erf_gate, erf_up = _erf_gelu_mul_grad_analytic(gate, up, grad_out)
    assert not torch.allclose(d_gate, erf_gate, rtol=1e-12, atol=1e-12)
    assert not torch.allclose(d_up, erf_up, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
