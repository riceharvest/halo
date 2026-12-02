#!/usr/bin/env python
"""A biased route runs one softmax over all experts, not two: :meth:`EPRoutingMixin._biased_topk` hands the probs it
selected on to :meth:`EPRoutingMixin._softmax_gate_weights_at`, which gathers them instead of recomputing. The route
must still be the one the two-softmax arithmetic gives, bit for bit, and no probs may outlive the route that made them
— not when the route succeeds, not when it raises, and not when the logits the gate is asked about are another
tensor."""

from __future__ import annotations

import pytest
import torch

from halo.distributed.expert_parallel.families.qwen3_5 import EPQwen3_5MoELayer
from tests.common.routing import BareEPLayer

T, E, K = 6, 8, 2  # tokens, experts, top_k


class _SoftmaxGatedLayer(BareEPLayer):
    """The base route over a family's softmax-over-all-experts gate, the hook the probs are handed to."""

    _gate_weights_at = EPQwen3_5MoELayer._gate_weights_at

    def __init__(self, **attrs):  # noqa: D107 — test double
        super().__init__(top_k=K, num_experts=E, **attrs)


def _layer(*, balancing: bool = True) -> _SoftmaxGatedLayer:
    """A layer with the side-buffer balancing bias, the state the biased route selects on, or with none, the
    native-adoption mode where the bias sits inside the logits and no probs are handed on."""
    layer = _SoftmaxGatedLayer()
    layer.balancing_biases = torch.zeros(E) if balancing else None
    return layer


def _logits(seed: int = 0) -> torch.Tensor:
    return torch.randn(T, E, generator=torch.Generator().manual_seed(seed))


def _count_softmax(monkeypatch) -> list[torch.Tensor]:
    """Every ``F.softmax`` call's input, recorded across the functional module both call sites read."""
    calls: list[torch.Tensor] = []
    original = torch.nn.functional.softmax

    def counted(input, *args, **kwargs):
        calls.append(input)
        return original(input, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "softmax", counted)
    return calls


def _reference_route(layer: _SoftmaxGatedLayer, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The two-softmax arithmetic: select, then recompute the probs the gate gathers, with no reuse in place."""
    indices = layer._biased_topk(logits)
    assert layer._route_probs is None
    return indices, layer._softmax_gate_weights_at(logits, indices, normalize=True)


def test_a_biased_route_runs_the_softmax_once(monkeypatch):
    layer, logits = _layer(), _logits()
    calls = _count_softmax(monkeypatch)

    layer._biased_route(logits)

    assert len(calls) == 1, "the gate recomputed the softmax the selection already ran"
    assert calls[0] is logits


def test_the_one_softmax_route_is_the_two_softmax_route(monkeypatch):
    """Both the indices and the gathered weights match the arithmetic that computes the probs twice."""
    layer, logits = _layer(), _logits()
    indices, weights = layer._biased_route(logits)
    reference_indices, reference_weights = _reference_route(layer, logits)

    assert torch.equal(indices, reference_indices)
    assert torch.equal(weights, reference_weights)
    assert weights.dtype is logits.dtype and weights.shape == (T, K)


def test_no_probs_outlive_the_route(monkeypatch):
    """The route clears the pair on both exits, so a later gate read recomputes instead of reusing a dead graph."""
    layer, logits = _layer(), _logits()

    layer._biased_route(logits)
    assert layer._route_probs is None

    def raises(router_logits, indices):
        raise RuntimeError("gate weights failed")

    monkeypatch.setattr(layer.__class__, "_gate_weights_at", staticmethod(raises))
    with pytest.raises(RuntimeError, match="gate weights failed"):
        layer._biased_route(logits)
    assert layer._route_probs is None


def test_the_gate_recomputes_for_a_tensor_the_selection_did_not_see(monkeypatch):
    """The reuse is keyed on the logits object, so a gate asked about another tensor reads its own softmax."""
    layer, logits = _layer(), _logits()
    indices, _ = layer._biased_route(logits)
    layer._route_probs = (logits, torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1))
    calls = _count_softmax(monkeypatch)
    other = logits.clone()

    weights = layer._softmax_gate_weights_at(other, indices, normalize=True)

    assert len(calls) == 1 and calls[0] is other
    assert torch.equal(weights, layer._softmax_gate_weights_at(logits, indices, normalize=True))


def test_a_route_with_no_side_buffer_hands_no_probs_on(monkeypatch):
    """Native-adoption mode selects on raw logits, so there is no selection softmax to gather from."""
    layer, logits = _layer(balancing=False), _logits()
    calls = _count_softmax(monkeypatch)

    indices, weights = layer._biased_route(logits)

    assert layer._route_probs is None
    assert len(calls) == 1, "the gate must compute its own softmax when the selection ran none"
    reference = layer._softmax_gate_weights_at(logits, indices, normalize=True)
    assert torch.equal(weights, reference)


def test_the_gate_weights_still_carry_the_router_gradient():
    """A reuse of a detached or a recomputed tensor would break the router's own gradient at the selected indices."""
    layer, logits = _layer(), _logits().requires_grad_(True)

    indices, weights = layer._biased_route(logits)
    (weights * torch.arange(K, dtype=weights.dtype)).sum().backward()

    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert (logits.grad.gather(-1, indices).abs().sum(dim=-1) > 0).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
