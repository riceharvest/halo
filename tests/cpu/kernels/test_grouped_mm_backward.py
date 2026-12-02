"""The ``halo/kernels/grouped_mm.py`` autograd wrapper, with a CPU reference for the CUDA-only ``F.grouped_mm``.
The reference enforces the kernel's matching-dtype and int32-offsets contracts, so a leak fails as on device."""

import pytest
import torch
import torch.nn.functional

from halo.kernels.grouped_mm import grouped_mm


def _reference_grouped_mm(mat_a, mat_b, offs=None):
    """Mimics the kernel's contracts."""
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(f"grouped_mm requires matching operand dtypes, got {mat_a.dtype} vs {mat_b.dtype}")
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    spans = list(zip(starts, ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        # Offsets segment the shared dim (a's dim-1, b's dim-0) → stacked per-group [M, N].
        return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)
    raise AssertionError(f"unexpected reference shapes: {mat_a.shape} x {mat_b.shape}")


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


def _inputs():
    torch.manual_seed(0)
    mat_a = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    mat_b = torch.randn(2, 8, 4, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int64)  # int64 on purpose: forward must normalize to int32.
    return mat_a, mat_b, offs


def test_int64_offsets_are_normalized_and_grads_keep_input_dtype():
    mat_a, mat_b, offs = _inputs()
    out = grouped_mm(mat_a, mat_b, offs=offs)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert mat_a.grad is not None and mat_a.grad.dtype == torch.bfloat16
    assert mat_b.grad is not None and mat_b.grad.dtype == torch.bfloat16


def _saved_through_forward(mat_a, mat_b, offs):
    """The tensors the wrapper hands autograd, observed at the pack hook."""

    def pack(tensor):
        saved.append(tensor)
        return tensor

    saved = []
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = grouped_mm(mat_a, mat_b, offs=offs)
    return out, saved


def test_a_frozen_weight_retains_no_activation_for_backward():
    """`grad_a` is the dgrad against `mat_b`, so a weight that needs no gradient leaves the tokens unsaved — the
    largest buffer of an expert projection under LoRA, whose expert weights are frozen."""
    mat_a, mat_b, offs = _inputs()
    mat_b = mat_b.detach()
    out, saved = _saved_through_forward(mat_a, mat_b, offs)
    assert not any(tensor is mat_a for tensor in saved), "a frozen weight retained the activation"
    out.float().sum().backward()
    assert mat_a.grad is not None


def test_a_frozen_activation_retains_no_weight_for_backward():
    """`grad_b` is the wgrad against `mat_a`, so an input that needs no gradient leaves the expert weight unsaved."""
    mat_a, mat_b, offs = _inputs()
    mat_a = mat_a.detach()
    out, saved = _saved_through_forward(mat_a, mat_b, offs)
    assert not any(tensor is mat_b for tensor in saved), "a frozen input retained the expert weight"
    out.float().sum().backward()
    assert mat_b.grad is not None


def test_both_operands_are_retained_when_both_need_a_gradient():
    mat_a, mat_b, offs = _inputs()
    out, saved = _saved_through_forward(mat_a, mat_b, offs)
    assert any(tensor is mat_a for tensor in saved)
    assert any(tensor is mat_b for tensor in saved)
    out.float().sum().backward()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
