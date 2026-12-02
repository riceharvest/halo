#!/usr/bin/env python
"""``EPGemma4MoELayer`` replaces ``Gemma4TextDecoderLayer.forward`` so the block's dense MLP leg runs beside the
routed one. Both legs read the same residual, so the replacement must reproduce upstream's result to the bit, adding
``hidden_states_1 + hidden_states_2`` in upstream's order and dtypes; a block with no EP layer behind its experts
keeps upstream's forward untouched. The side stream the two legs share needs CUDA, so this tier takes the one-stream
branch of ``forward_beside``; ``tests/gpu`` covers the overlap itself."""

from __future__ import annotations

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

from halo.distributed.expert_parallel.families.gemma4 import (
    EPGemma4MoELayer,
    _dense_mlp_leg,
    _install_decoder_layer_forward,
)
from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from tests.common.models import TINY_GEMMA4_MOE_CONFIG
from tests.common.parallelism import single_process_ep_config

E = TINY_GEMMA4_MOE_CONFIG["num_experts"]
TOKENS = (1, 12)


@pytest.fixture(autouse=True)
def _restore_upstream_forward(monkeypatch):
    """The install replaces the class's forward for the whole process, so each test gets the pristine one back."""
    monkeypatch.setattr(
        modeling_gemma4.Gemma4TextDecoderLayer, "forward", modeling_gemma4.Gemma4TextDecoderLayer.forward
    )


def _model(ep: bool = True) -> Gemma4ForCausalLM:
    """A tiny Gemma 4 MoE, optionally with every block's experts behind an EP layer, all experts on this rank."""
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(Gemma4TextConfig(**TINY_GEMMA4_MOE_CONFIG)).eval()
    assert model.model.layers[0].enable_moe_block, "premise: the config runs the MoE branch"
    if ep:
        for layer in model.model.layers:
            layer.experts = EPGemma4MoELayer(layer.experts, single_process_ep_config(E)).cpu()
    return model


def _ids() -> torch.Tensor:
    return torch.randint(0, TINY_GEMMA4_MOE_CONFIG["vocab_size"], TOKENS, generator=torch.Generator().manual_seed(0))


def _logits(model: Gemma4ForCausalLM) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=_ids()).logits.clone()


def test_the_overlapped_block_reproduces_the_ep_block_to_the_bit():
    """One forward before the install and one after, on the same weights: same dtype, same sum order, same result."""
    model = _model()
    before = _logits(model)

    _install_decoder_layer_forward()
    after = _logits(model)

    assert torch.equal(before, after)
    assert after.dtype is before.dtype and after.shape == before.shape


def test_a_block_with_no_ep_layer_keeps_upstreams_forward():
    """The replacement's first branch hands every other block to the forward it replaced, unchanged."""
    model = _model(ep=False)
    before = _logits(model)

    _install_decoder_layer_forward()
    after = _logits(model)

    assert torch.equal(before, after)


def test_the_install_is_idempotent(monkeypatch):
    """A second family construction, or a second EP layer, must not wrap the forward twice."""
    _install_decoder_layer_forward()
    installed = modeling_gemma4.Gemma4TextDecoderLayer.forward
    assert getattr(installed, "_ep_dense_leg_overlap", False)

    _install_decoder_layer_forward()

    assert modeling_gemma4.Gemma4TextDecoderLayer.forward is installed


def test_the_overlap_flag_installs_the_block_forward(monkeypatch):
    """The flag reaches the family's own hook, so no run installs it by hand."""
    monkeypatch.setattr(layer_module, "_SHARED_OVERLAP_ENABLED", True)
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(Gemma4TextConfig(**TINY_GEMMA4_MOE_CONFIG)).eval()

    EPGemma4MoELayer(model.model.layers[0].experts, single_process_ep_config(E)).cpu()

    assert getattr(modeling_gemma4.Gemma4TextDecoderLayer.forward, "_ep_dense_leg_overlap", False)


def test_every_block_runs_its_dense_leg_beside_the_routed_one(monkeypatch):
    """Each MoE block hands one ``beside_fn`` to the EP layer, and the block adds the leg it returns."""
    model = _model()
    _install_decoder_layer_forward()
    bespoke = []
    original = EPGemma4MoELayer.forward_beside

    def counting(self, beside_fn, hidden_states, top_k_index, top_k_weights):
        bespoke.append(beside_fn)
        return original(self, beside_fn, hidden_states, top_k_index, top_k_weights)

    monkeypatch.setattr(EPGemma4MoELayer, "forward_beside", counting)

    _logits(model)

    assert len(bespoke) == len(model.model.layers)
    assert all(callable(beside_fn) for beside_fn in bespoke)


def test_the_blocks_dense_leg_is_the_dense_mlp_chain():
    """The leg is upstream's ``pre_feedforward_layernorm`` -> MLP -> ``post_feedforward_layernorm_1`` chain, so a
    replacement that ran the routed half twice would show up here as a different result."""
    model = _model()
    layer = model.model.layers[0]
    residual = torch.randn(
        TOKENS[0], TOKENS[1], TINY_GEMMA4_MOE_CONFIG["hidden_size"], generator=torch.Generator().manual_seed(0)
    )

    with torch.no_grad():
        expected = layer.post_feedforward_layernorm_1(layer.mlp(layer.pre_feedforward_layernorm(residual)))
        assert torch.equal(_dense_mlp_leg(layer, residual), expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
