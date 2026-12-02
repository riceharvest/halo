"""The single-tensor rotary kernel against its own definition. ``@triton.jit`` binds the interpreter when the
decorator runs, not when the kernel launches, so the fixture re-executes the module under
``TRITON_INTERPRET`` and puts it back afterwards. That is what lets the forward, the adjoint and the gate run
on CPU: no GPU has run this kernel, and the interpreter is what stands in for one here.
"""

import importlib
import os

import pytest
import torch

from halo.kernels import fused_rope
from halo.kernels.fused_rope import rope_decline_reason, single_tensor_rope, wraps_single_tensor_rope


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """The definition the kernel reproduces: half the head dimension, negated, ahead of the other half."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def reference(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> torch.Tensor:
    """``transformers``' single-tensor embedding, written out here so the kernel is checked against the
    arithmetic rather than against the function it wraps."""
    return (x * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(x) * sin.unsqueeze(unsqueeze_dim))


@pytest.fixture
def triton_cpu():
    """The module re-executed under the interpreter, restored afterwards."""
    before = os.environ.get("TRITON_INTERPRET")
    os.environ["TRITON_INTERPRET"] = "1"
    module = importlib.reload(fused_rope)
    try:
        assert module._rope_fwd_kernel.__class__.__name__ == "InterpretedFunction"
        yield module
    finally:
        if before is None:
            os.environ.pop("TRITON_INTERPRET", None)
        else:
            os.environ["TRITON_INTERPRET"] = before
        importlib.reload(fused_rope)


def planes(heads: int, head_dim: int, dtype=torch.float32):
    """``x`` as ``[batch, seq, heads, head_dim]`` with ``cos``/``sin`` as the ``[batch, seq, head_dim]`` plane."""
    batch, seq = 2, 3
    x = torch.randn(batch, seq, heads, head_dim, dtype=dtype)
    cos = torch.randn(batch, seq, head_dim, dtype=dtype)
    sin = torch.randn(batch, seq, head_dim, dtype=dtype)
    return x, cos, sin


@pytest.mark.parametrize("head_dim", [8, 64, 256])
@pytest.mark.parametrize("heads", [1, 4])
def test_forward_matches_the_definition(triton_cpu, heads, head_dim):
    x, cos, sin = planes(heads, head_dim)
    out = triton_cpu.launch_rope_forward(x, cos, sin, heads)
    assert torch.equal(out, reference(x, cos, sin, unsqueeze_dim=2))


def test_a_head_dim_past_one_block_is_covered(triton_cpu):
    """The grid's second axis splits the half dimension, so a head wider than one block spans programs."""
    head_dim = 2 * triton_cpu._BLOCK_HALF + 2
    heads = 2
    x, cos, sin = planes(heads, head_dim)
    out = triton_cpu.launch_rope_forward(x, cos, sin, heads)
    assert torch.equal(out, reference(x, cos, sin, unsqueeze_dim=2))


def test_fp16_matches_the_definition(triton_cpu):
    """The 16-bit path, which is the one bf16 also takes. Triton's interpreter raises on bf16 itself
    (``InterpreterBuilder`` has no ``get_bf16``), so bf16 numerics stay unverified until a GPU runs them."""
    x, cos, sin = planes(4, 64, dtype=torch.float16)
    out = triton_cpu.launch_rope_forward(x, cos, sin, 4)
    assert out.dtype == torch.float16
    expected = reference(x, cos, sin, unsqueeze_dim=2)
    assert torch.equal(out, expected)


def test_bf16_clears_the_dtype_gate():
    x, cos, sin = planes(4, 64, dtype=torch.bfloat16)
    assert rope_decline_reason(x, cos, sin, 2) == "device cpu"


def test_backward_matches_the_reference_autograd(triton_cpu):
    """The adjoint against autograd's derivative of the definition, which a swapped half or a sign breaks."""
    x, cos, sin = planes(4, 64)
    grad = torch.randn_like(x)
    dx = triton_cpu.launch_rope_backward(grad, cos, sin, 4)

    tracked = x.clone().requires_grad_(True)
    reference(tracked, cos, sin, unsqueeze_dim=2).backward(grad)

    assert torch.allclose(dx, tracked.grad, rtol=1e-6, atol=1e-6)
    # Anti-vacuity: an all-zero kernel would not land within tolerance of this nonzero adjoint.
    assert tracked.grad.abs().max() > 0.1


def test_gradcheck_pins_the_adjoint(triton_cpu):
    """Finite differences against the analytic backward, the check a wrong sign or a swapped half fails."""
    x, cos, sin = planes(2, 8, dtype=torch.float64)
    x.requires_grad_(True)

    def apply(x_in):
        return triton_cpu._FusedRoPE.apply(x_in, cos, sin, 2)

    assert torch.autograd.gradcheck(apply, (x,), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_the_wrapped_function_is_the_reference_when_declined():
    """Off CUDA the wrapper must be the family's own function, value for value."""
    x, cos, sin = planes(4, 64)
    wrapped = single_tensor_rope(reference)
    out = wrapped(x, cos, sin, unsqueeze_dim=2)
    assert torch.equal(out, reference(x, cos, sin, unsqueeze_dim=2))


def test_the_wrapped_function_forwards_every_argument():
    seen = {}

    def spy(x, cos, sin, unsqueeze_dim=1):
        seen.update(x=x, cos=cos, sin=sin, unsqueeze_dim=unsqueeze_dim)
        return x

    x, cos, sin = planes(2, 8)
    single_tensor_rope(spy)(x, cos, sin, unsqueeze_dim=2)
    assert seen["unsqueeze_dim"] == 2 and seen["x"] is x and seen["cos"] is cos and seen["sin"] is sin


def test_liger_two_tensor_rotary_is_refused():
    """Liger's kernel names q/k and would take `cos` for its key; wrapping it would rotate the wrong tensor."""

    def liger_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        return q, k

    assert not wraps_single_tensor_rope(liger_rotary_pos_emb)
    with pytest.raises(TypeError, match="single-tensor"):
        single_tensor_rope(liger_rotary_pos_emb)


def test_the_declined_path_is_exact_across_head_layouts_and_dtypes():
    """The fallback is the family's function, so it is exact by construction at every head count."""
    wrapped = single_tensor_rope(reference)
    for heads in (1, 2, 8):
        for dtype in (torch.float32, torch.bfloat16):
            x, cos, sin = planes(heads, 16, dtype=dtype)
            assert torch.equal(wrapped(x, cos, sin, 2), reference(x, cos, sin, 2))


def test_the_gate_rejects_a_non_cuda_call():
    x, cos, sin = planes(4, 64)
    assert rope_decline_reason(x, cos, sin, 2) == "device cpu"


@pytest.mark.parametrize(
    "mutate, unsqueeze_dim, expected",
    [
        (lambda x, cos, sin: (x.to(torch.float64), cos, sin), 2, "dtype torch.float64"),
        (lambda x, cos, sin: (x, cos.to(torch.bfloat16), sin), 2, "cos/sin dtype"),
        (lambda x, cos, sin: (x, cos, sin), 1, "unsqueeze_dim 1 on a 4-d tensor"),
        (lambda x, cos, sin: (x[..., :6], cos, sin), 2, "cos/sin shape"),
        (lambda x, cos, sin: (torch.randn(2, 3, 4, 16)[..., :8], cos, sin), 2, "non-contiguous"),
    ],
)
def test_the_gate_reports_each_structural_rejection(mutate, unsqueeze_dim, expected):
    x, cos, sin = planes(4, 8)
    x, cos, sin = mutate(x, cos, sin)
    reason = rope_decline_reason(x, cos, sin, unsqueeze_dim)
    assert reason is not None and expected in reason


def test_the_gate_rejects_an_odd_head_dimension():
    x, cos, sin = planes(4, 8)
    odd = torch.randn(2, 3, 4, 7)
    reason = rope_decline_reason(odd, cos, sin, 2)
    assert reason is not None and "odd head dimension 7" in reason


def test_the_gate_reports_the_flag(monkeypatch):
    monkeypatch.setattr(fused_rope, "_FUSED_ROPE_ENABLED", False)
    x, cos, sin = planes(4, 8)
    assert rope_decline_reason(x, cos, sin, 2) == "HALO_FUSED_ROPE=0"


def test_the_kernel_refuses_a_call_the_gate_rejects():
    x, cos, sin = planes(4, 8)
    with pytest.raises(ValueError, match="fused rotary cannot serve this call"):
        fused_rope.fused_rope_apply(x, cos, sin, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
