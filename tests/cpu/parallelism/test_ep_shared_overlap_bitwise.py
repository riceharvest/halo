#!/usr/bin/env python
"""``_dispatch_compute_combine_shared`` returns the routed output plus the shared leg, and off the overlap flag, or on
a ``flat`` that is not CUDA, that sum is the one-stream sum to the bit: same dtype, same reshape, one dispatch, one
shared call, no stream. A layer with no shared leg keeps the reshape alone. The side-stream branch needs CUDA, which
this tier does not have."""

from __future__ import annotations

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import env_flag
from tests.common.equivalence.ep_bitwise import SHARED_OVERLAP_ENV

ROWS, WIDTH = 3, 8
ORIG_SHAPE = torch.Size([1, ROWS, WIDTH])


class _RoutedOnlyLayer:
    """A layer carrying only the routed span: the two overlap methods are the base's, so the control flow under test
    is production code with a fixed routed output in place of dispatch -> expert compute -> combine."""

    _dispatch_compute_combine_shared = EPMoELayerBase._dispatch_compute_combine_shared
    _dispatch_compute_combine_beside = EPMoELayerBase._dispatch_compute_combine_beside

    def __init__(self, routed: torch.Tensor) -> None:
        self.routed = routed
        self.dispatches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype]] = []

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        self.dispatches.append((flat, experts, weights, input_dtype))
        return self.routed


@pytest.fixture(autouse=True)
def _refuse_a_cuda_stream(monkeypatch):
    """No control-flow branch reachable on this tier allocates a stream; the side-stream one needs a CUDA tensor."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a CPU path constructed a torch.cuda.Stream")

    monkeypatch.setattr(layer_module.torch.cuda, "Stream", refuse)


def _operands(dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(0)
    flat = torch.randn(ROWS, WIDTH, generator=generator, dtype=torch.float32).to(dtype)
    experts = torch.zeros(ROWS, 2, dtype=torch.int64)
    weights = torch.full((ROWS, 2), 0.5, dtype=torch.float32).to(dtype)
    routed = torch.randn(ROWS, WIDTH, generator=generator, dtype=torch.float32).to(dtype)
    shared = 0.5 * torch.randn(ROWS, WIDTH, generator=generator, dtype=torch.float32).to(dtype)
    return flat, experts, weights, routed, shared


def _assert_one_dispatch(layer: _RoutedOnlyLayer, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor):
    """The routed span receives the caller's own operands, once: neither a re-cast nor a rescaled copy."""
    [(dispatched_flat, dispatched_experts, dispatched_weights, dispatched_dtype)] = layer.dispatches
    assert dispatched_flat is flat and dispatched_experts is experts and dispatched_weights is weights
    assert dispatched_dtype is flat.dtype


def test_the_overlap_flag_reads_its_default_through_the_env_module(monkeypatch):
    """The layer latches one read of that name through ``env_flag``, whose default is off."""
    assert env_flag(SHARED_OVERLAP_ENV) == layer_module._SHARED_OVERLAP_ENABLED

    monkeypatch.delenv(SHARED_OVERLAP_ENV, raising=False)
    assert env_flag(SHARED_OVERLAP_ENV) is False
    monkeypatch.setenv(SHARED_OVERLAP_ENV, "1")
    assert env_flag(SHARED_OVERLAP_ENV) is True


@pytest.mark.parametrize("enabled", [False, True], ids=["flag_off", "flag_on_cpu_tensor"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
def test_the_shared_leg_is_summed_into_the_routed_output_bit_for_bit(monkeypatch, enabled, dtype):
    """Both conditions reachable here take the one-stream path, so the result is ``routed.view(orig_shape) + shared``
    exactly, with the shared leg called once and taking no arguments."""
    monkeypatch.setattr(layer_module, "_SHARED_OVERLAP_ENABLED", enabled)
    flat, experts, weights, routed, shared = _operands(dtype)
    layer = _RoutedOnlyLayer(routed)
    shared_calls = []

    def shared_fn():
        shared_calls.append(None)
        return shared

    result = layer._dispatch_compute_combine_shared(flat, experts, weights, flat.dtype, ORIG_SHAPE, shared_fn)

    assert torch.equal(result, routed.view(*ORIG_SHAPE) + shared)
    assert not torch.equal(result, routed.view(*ORIG_SHAPE))
    assert result.shape == ORIG_SHAPE and result.dtype is flat.dtype
    _assert_one_dispatch(layer, flat, experts, weights)
    assert len(shared_calls) == 1


@pytest.mark.parametrize("enabled", [False, True], ids=["flag_off", "flag_on"])
def test_a_layer_without_a_shared_leg_keeps_the_reshape_alone(monkeypatch, enabled):
    """The routed output reshaped to ``orig_shape`` and nothing added, with no stream allocated either way."""
    monkeypatch.setattr(layer_module, "_SHARED_OVERLAP_ENABLED", enabled)
    flat, experts, weights, routed, _ = _operands()
    streams = dict(layer_module._shared_overlap_streams)
    layer = _RoutedOnlyLayer(routed)

    result = layer._dispatch_compute_combine_shared(flat, experts, weights, flat.dtype, ORIG_SHAPE, None)

    assert torch.equal(result, routed.view(*ORIG_SHAPE))
    assert result.dtype is flat.dtype
    _assert_one_dispatch(layer, flat, experts, weights)
    assert layer_module._shared_overlap_streams == streams


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
