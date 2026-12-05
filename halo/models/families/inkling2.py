"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.inkling2_fused import (
    fused_block_attn_residual,
    fused_dual_rms_norm_cat,
    fused_dynamic_short_conv,
    fused_message_gate_mix,
    fused_sigmoid_topk_router,
    fused_static_short_conv,
    inkling2_fused_enabled,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
# Set on the previous pass's final hidden state: its block states and their stack, which a pass's message reads share.
_MESSAGE_STACK_ATTR = "_inkling2_message_stack"
# Set on each looped layer by the backbone's forward: the message read's module and the layer's index in the loop.
_MESSAGE_READ_ATTR = "_inkling2_message_read"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    if self.score_fn is torch.sigmoid:
        weights, indices = fused_sigmoid_topk_router(
            logits, self.e_score_correction_bias, self.top_k, self.routed_scaling_factor, _TOPK_WEIGHT_NORM_EPS
        )
        return logits, weights, indices
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Single-kernel unweighted RMSNorm in place of upstream's unfused ``.float().square().mean().rsqrt()``."""
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states via :func:`fused_block_attn_residual` without materialising
    an fp32 ``[B, S, K, H]`` tensor or launching fp32 GEMM/GEMV kernels."""
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2)
    queries = self.query.view(-1, stacked_states.shape[-1])
    return fused_block_attn_residual(stacked_states, queries, getattr(self.norm, "eps", 1.0e-6)).unbind(-2)


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message`` with fused dual-RMSNorm+cat and fused tanh-mix."""
    eps = getattr(self.norm, "eps", 1.0e-6)
    gate_hidden_states = fused_dual_rms_norm_cat(hidden_states, message, eps, self.down_proj.weight.dtype)
    gate_hidden_states = self.down_proj(gate_hidden_states)
    forget_logits = self.forget_gate_proj(gate_hidden_states.to(self.forget_gate_proj.weight.dtype))
    message_logits = self.message_gate_proj(gate_hidden_states.to(self.message_gate_proj.weight.dtype))
    return fused_message_gate_mix(hidden_states, message, forget_logits, message_logits)


def _message_read(module: nn.Module, stacked_states: torch.Tensor, loop_layer_idx: int) -> torch.Tensor:
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's stacked block states via :func:`fused_block_attn_residual`."""
    queries = module.query[loop_layer_idx]
    return fused_block_attn_residual(stacked_states, queries, getattr(module.norm, "eps", 1.0e-6))


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """The previous pass's block states stacked at their own dtype, one tensor every read of a pass shares, in place of
    a looped layer's four fp32 messages: the layer reads them inside its own call (:func:`_message_read`), so its
    checkpoint frame saves the shared stack and recomputes the read, where it would save the messages and the backbone
    graph would hold the read's normed fp32 stacks."""
    shared = getattr(partial_block_states, _MESSAGE_STACK_ATTR, None)
    if shared is None or shared[0] is not block_states:
        shared = (block_states, torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2))
        setattr(partial_block_states, _MESSAGE_STACK_ATTR, shared)
    # A view per read sums each read's two gradients before the reads' sum, as each read's own stack did: bitwise.
    return shared[1].view_as(shared[1])


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def _looped_decoder_layer_forward(upstream):
    """:func:`_decoder_layer_forward` on a looped layer, which on a later pass reads its messages from the stacked block
    states :func:`_message_attention_residual_forward` hands it, inside its call and so inside its checkpoint frame."""
    inner = _decoder_layer_forward(upstream)

    @functools.wraps(upstream)
    def forward(self, hidden_states, block_states, messages=None, *args, **kwargs):
        if messages is not None:
            read = getattr(self, _MESSAGE_READ_ATTR, None)
            if read is None:
                raise RuntimeError(
                    f"{type(self).__name__} took messages from a backbone that did not point it at its message read: "
                    "the patched looped layer reads its messages from the stacked block states message_input returns, "
                    "and only Inkling2LoopTextModel's patched forward names the read and the layer's queries."
                )
            module, loop_layer_idx = read
            messages = _message_read(module, messages, loop_layer_idx)
        return inner(self, hidden_states, block_states, messages, *args, **kwargs)

    return forward


def _looped_text_model_forward(upstream):
    """Upstream's forward, after pointing each looped layer at the backbone's message read and its own queries' index,
    which the layer runs on the stack the read hands it. Set on every forward, so a copied model reads its own."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        start, end = self.config.loop_layer_index_start, self.config.loop_layer_index_end
        for loop_layer_idx, layer in enumerate(self.layers[start:end]):
            setattr(layer, _MESSAGE_READ_ATTR, (self.message_input, loop_layer_idx))
        return upstream(self, *args, **kwargs)

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On CUDA without cache/mask, runs the fused Triton short convolution (for both packed and unpacked rows);
    otherwise falls back to the upstream forward or packed index_add path."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            cache is None
            and conv_mask is None
            and kwargs.get("seq_idx") is None
            and inkling2_fused_enabled()
            and hidden_states.is_cuda
            and self.conv_kernel_size <= 8
        ):
            pos = self.document_positions if taps else None
            scale = 1.0 / math.sqrt(self.conv_kernel_size + 1)
            return fused_static_short_conv(
                hidden_states,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                pos,
                conv_mask,
                scale,
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add_(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On CUDA without cache/mask, runs the fused Triton dynamic short convolution (for both packed and unpacked rows);
    otherwise falls back to the upstream forward or packed unfold path."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            cache is None
            and conv_mask is None
            and inkling2_fused_enabled()
            and hidden_states.is_cuda
            and self.conv_kernel_size <= 8
        ):
            batch_size, seq_len, _ = hidden_states.shape
            kernel_size = self.conv_kernel_size
            dynamic_weights = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, kernel_size)
            pos = self.document_positions if taps else None
            scale = 1.0 / math.sqrt(2 * kernel_size + 1)
            return fused_dynamic_short_conv(
                hidden_states,
                self.static_weight,
                dynamic_weights,
                pos,
                conv_mask,
                scale,
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        # Flip the smaller weights tensor instead of materializing windows.flip(-1) over the unfolded slab.
        weights = (weights * reach[None, :, None, None, :]).flip(-1)

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_LOOPED_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "block_states",
    "messages",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "cache_offset",
    "kwargs",
)


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    unweighted_norm = getattr(modeling, f"{prefix}UnweightedRMSNorm", None)
    if unweighted_norm is not None:
        patch_layer_forward(unweighted_norm, _unweighted_rms_norm_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    looped_layers = tuple(
        getattr(inkling2_loop_modeling, f"Inkling2Loop{name}")
        for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer")
    )
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
        for layer in looped_layers:
            verify_upstream_parameters(layer.forward, _LOOPED_LAYER_PARAMETERS, "_looped_decoder_layer_forward")
    _patch_module(inkling2_loop_modeling, "Inkling2Loop", ("SlidingDecoderLayer", "FullDecoderLayer"))
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
        for layer in looped_layers:
            patch_layer_forward(layer, _looped_decoder_layer_forward(layer.forward))
        patch_layer_forward(text_model, _looped_text_model_forward(text_model.forward))
