"""EP layer for Gemma-4 routed experts, and the decoder-layer forward that runs the block's dense MLP leg beside the
routed one (the router is in the parent decoder layer)."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.moe.family_specs import GEMMA4
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_DECODER_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "per_layer_input",
    "shared_kv_states",
    "position_embeddings",
    "attention_mask",
    "position_ids",
    "cache",
    "kwargs",
)
# Marks the forward _install_decoder_layer_forward installs, which functools.wraps carries onto the wrapper the
# checkpointing layer puts around it.
_OVERLAP_FORWARD_ATTR = "_ep_dense_leg_overlap"


def _dense_mlp_leg(layer: nn.Module, residual: torch.Tensor) -> torch.Tensor:
    """The block's dense MLP leg off its residual, exactly as ``Gemma4TextDecoderLayer.forward`` computes it."""
    return layer.post_feedforward_layernorm_1(layer.mlp(layer.pre_feedforward_layernorm(residual)))


def _install_decoder_layer_forward() -> None:
    """Install the decoder-layer forward that starts the routed leg first and runs the dense MLP leg beside it.
    Idempotent, and installed from this family's EP layer, so it is in place before the first forward."""
    layer_cls = modeling_gemma4.Gemma4TextDecoderLayer
    if getattr(layer_cls.forward, _OVERLAP_FORWARD_ATTR, False):
        return
    verify_upstream_parameters(layer_cls.forward, _DECODER_LAYER_PARAMETERS, "_install_decoder_layer_forward")
    upstream = layer_cls.forward

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def decoder_layer_forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states: dict | None = None,
        position_embeddings: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: object | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Upstream's forward with the routed leg of the MoE branch started before the dense MLP leg, which runs on
        the EP dispatch's side stream: both legs read the same residual, so neither waits on the other. The legs are
        added in upstream's order and dtypes, so the result is bit-identical to the forward it replaces."""
        if not (self.enable_moe_block and isinstance(self.experts, EPGemma4MoELayer)):
            return upstream(
                self,
                hidden_states,
                per_layer_input,
                shared_kv_states,
                position_embeddings,
                attention_mask,
                position_ids,
                cache,
                **kwargs,
            )

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states_flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(hidden_states_flat)
        hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
        hidden_states_2, hidden_states_1 = self.experts.forward_beside(
            functools.partial(_dense_mlp_leg, self, residual), hidden_states_2, top_k_index, top_k_weights
        )
        hidden_states_2 = hidden_states_2.reshape(residual.shape)
        hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)
        hidden_states = hidden_states_1 + hidden_states_2

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        if self.hidden_size_per_layer_input:
            residual = hidden_states
            hidden_states = self.per_layer_input_gate(hidden_states)
            hidden_states = self.act_fn(hidden_states)
            hidden_states = hidden_states * per_layer_input
            hidden_states = self.per_layer_projection(hidden_states)
            hidden_states = self.post_per_layer_input_norm(hidden_states)
            hidden_states = residual + hidden_states

        hidden_states *= self.layer_scalar
        return hidden_states

    setattr(decoder_layer_forward, _OVERLAP_FORWARD_ATTR, True)
    patch_layer_forward(layer_cls, decoder_layer_forward)


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``. Gemma4 inlines MoE compute in its decoder layer, so only the experts are
    replaced; the sibling router stays FSDP-managed and bf16 (fp32 would reach DeepEP's bf16-only combine)."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4

    # The router is a sibling module in the decoder layer, so only expert grad-sync hooks register.
    _ROUTER_ATTR = None

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        """The wrapped module is itself the expert container."""
        return layer

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """No-op: the sibling ``Gemma4TextRouter`` passes the routing decision in already made."""

    def _install_block_overlap(self) -> None:
        """The block's dense MLP leg is the leg Gemma4 runs beside this one."""
        _install_decoder_layer_forward()

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        return self._dispatch_compute_combine(*self._routed_operands(hidden_states, top_k_index, top_k_weights))

    def forward_beside(
        self,
        beside_fn: Callable[[], torch.Tensor],
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(routed, beside_fn())``: the routed output of :meth:`forward` with ``beside_fn()`` run beside it on the
        overlap's side stream, the ``(indices, weights)`` the sibling router handed this layer."""
        return self._dispatch_compute_combine_beside(
            beside_fn, *self._routed_operands(hidden_states, top_k_index, top_k_weights)
        )

    @staticmethod
    def _routed_operands(
        hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype]:
        """The routed leg's operands in the dtypes DeepEP takes: int64 indices, fp32 weights, the input's dtype."""
        return hidden_states, top_k_index.long(), top_k_weights.float(), hidden_states.dtype
