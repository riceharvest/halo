"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.loops import layer_passes
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers, layer_module_index
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    layer_passes: tuple[int, ...] = ()
    ledger: bool = False
    fingerprint: dict[str, Any] = field(default_factory=dict)

    @property
    def looped_layers(self) -> bool:
        """Inkling-2-Mini loops layers 6-17 three times: a layer that runs more than once per forward keeps one
        activation set per pass, so a policy prices the calls it makes and not the layer."""
        return any(count > 1 for count in self.layer_passes)

    @property
    def total_passes(self) -> int:
        """The activation sets the decoder's layers hold between them: 48 for Mini's 24 layers."""
        return sum(self.layer_passes) or self.num_layers


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.ledger:
        reasons.append(
            "the recompute ledger holds per-visit activations the measured step prices as a layer's recompute, so a "
            "policy predicted from that reading would charge the retained set twice (it installs unless "
            "HALO_RECOMPUTE_LEDGER=0)"
        )
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def passes_vector(num_layers: int, passes: tuple[int, ...] = ()) -> tuple[int, ...]:
    """Each layer's calls per forward, one per layer: all 1 for a model that loops nothing, so a caller that prices
    no passes keeps the dense arithmetic."""
    if not passes:
        return (1,) * num_layers
    if len(passes) != num_layers:
        raise ValueError(
            f"The plan prices {len(passes)} layer passes for a decoder of {num_layers} layers, so every policy's "
            f"prediction would mis-price the layers past the shorter of the two."
        )
    return passes


def checkpointed_pass_count(passes: tuple[int, ...], every_n_layers: int) -> int:
    """The layer calls ``apply_checkpointing_policy`` leaves inside a checkpoint: its ``index % k == 0`` rule moves
    flags per layer, so a looped layer's passes are all in or all out."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return sum(count for index, count in enumerate(passes) if index % every_n_layers == 0)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int, passes: tuple[int, ...] = ()) -> int:
    """A layer call that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with nothing checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
    stride = passes_vector(num_layers, passes)
    total = sum(stride)
    checkpointed = checkpointed_pass_count(stride, every_n_layers)
    extra = (total - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int, passes: tuple[int, ...] = ()) -> list[int]:
    """From least to most recompute. Every step checkpoints more layer calls than the last, so a restart whose floor
    rises one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    stride = passes_vector(num_layers, passes)
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_pass_count(stride, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(
    step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0, passes: tuple[int, ...] = ()
) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers, passes)[floor_index:]:
        predicted = predict_peak(step, num_layers, k, passes)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None,
    fingerprint: dict[str, Any],
    num_layers: int,
    passes: tuple[int, ...] = (),
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers, passes)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def plan_passes(model: torch.nn.Module) -> tuple[int, ...]:
    """Each planned layer's calls per forward, in :func:`plan_layers` order."""
    layers = plan_layers(model)
    stride = layer_passes(model.config) if layers else ()
    if not stride:
        return (1,) * len(layers)
    passes = []
    for position, layer in enumerate(layers):
        index = layer_module_index(layer, position)
        if not 0 <= index < len(stride):
            raise ValueError(
                f"{type(layer).__name__} at position {position} reports layer index {index}, outside the "
                f"{len(stride)} layers the config's loop fields describe: the plan cannot price its passes."
            )
        passes.append(stride[index])
    return tuple(passes)


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)


def resolve_adaptive_unchecked_layers(
    step: StepMemory,
    layer_recompute_totals: tuple[int, ...],
    budget_bytes: int,
    passes: tuple[int, ...] = (),
    ledger_bytes_per_pass: int | None = None,
) -> tuple[tuple[int, ...], int]:
    """Per-layer optimal greedy un-checkpointing: given each layer's total measured recompute bytes across all its
    passes, un-checkpoint the cheapest bytes-per-pass layers first while staying strictly within ``budget_bytes``.

    ``ledger_bytes_per_pass`` is what a layer call holds when a recompute ledger un-checkpoints it: the segments the
    ledger retains, in place of the layer's whole saved set. Every candidate then costs that same per-pass figure, so
    the order they are tried in stops mattering and the tie goes to the lowest layer index."""
    num_layers = len(layer_recompute_totals)
    stride = passes_vector(num_layers, passes)
    # Candidate layers with positive measured recompute cost, floored at their input bytes so a zero-delta reading
    # is never treated as free.
    candidates: list[tuple[float, int, int]] = []
    for index, (total_bytes, count) in enumerate(zip(layer_recompute_totals, stride, strict=True)):
        if total_bytes <= 0:
            continue
        input_cost = count * step.layer_input_bytes
        per_pass = max(total_bytes - input_cost, input_cost)
        if ledger_bytes_per_pass is not None:
            per_pass = max(ledger_bytes_per_pass, 0)
        candidates.append((per_pass / count, index, per_pass * count))
    candidates.sort()

    unchecked: list[int] = []
    extra = 0
    for _, index, net_cost in candidates:
        all_unchecked = len(unchecked) + 1 == num_layers
        head_phase = step.head_phase_peak + extra + net_cost
        backward = step.backward_peak + extra + net_cost - (step.layer_recompute_bytes if all_unchecked else 0)
        predicted = max(head_phase, backward, step.peak)
        if predicted <= budget_bytes:
            unchecked.append(index)
            extra += net_cost
    all_unchecked = len(unchecked) == num_layers and num_layers > 0
    final_head = step.head_phase_peak + extra
    final_backward = step.backward_peak + extra - (step.layer_recompute_bytes if all_unchecked else 0)
    return tuple(sorted(unchecked)), max(final_head, final_backward, step.peak)


def apply_checkpointing_mask(model: torch.nn.Module, unchecked_layers: set[int]) -> int:
    """Turn off gradient checkpointing on ``unchecked_layers`` (positional indices in :func:`plan_layers`)."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = index not in unchecked_layers
    return sum(layer.gradient_checkpointing for layer in layers)



# --- Recompute Ledger (selective segment checkpointing) ---



import contextlib
import functools
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

import os

def recompute_ledger_mode() -> str:
    raw = (os.environ.get("HALO_RECOMPUTE_LEDGER") or "").strip().lower()
    mode = {"0": "off", "1": "on"}.get(raw, raw) or "auto"
    return mode if mode in ("off", "auto", "on") else "auto"

def recompute_ledger_budget_bytes() -> int | None:
    try:
        val = float(os.environ.get("HALO_RECOMPUTE_LEDGER_GB", "0") or 0.0)
    except ValueError:
        val = 0.0
    return int(val * (1 << 30)) if val > 0 else None

from halo.models.gradient_checkpointing import _declares_non_reentrant
from halo.models.gradient_checkpointing_plan import plan_layers, plan_passes

logger = logging.getLogger(__name__)

# Inkling-2-Mini's four short convolutions, its block-attention residual and (on a looped layer's later passes) its
# message gate: the pointwise work a visit does outside its two segments, in MACs per token.
_INKLING2_OWN_MACS_PER_TOKEN = 0.035e6 + 0.332e6 + 0.590e6
# Its local attention's band: 40 of the 48 visits per forward read a ``rel_extent`` window, 0.503 GFLOP across them per
# forward (``agent-docs/models/inkling2.md``).
_INKLING2_LOCAL_CORE_FLOPS_PER_VISIT = 0.503e9 / 40
_INKLING2_FULL_VISITS = 8


@dataclass(frozen=True)
class VisitSegment:
    """One stretch of a visit's forward: what recomputing it costs, and what one token's share of its saved set holds
    while the segment is retained. ``name`` is the attribute the segment is reached by on the visit.

    The cost is ``per_token * tokens + per_token_squared * tokens**2``, which is what an attention band over the whole
    sequence costs; a segment whose work is linear in the sequence leaves the second term at zero."""

    name: str
    recompute_flops_per_token: int
    retained_bytes_per_token: int
    recompute_flops_per_token_squared: int = 0

    def recompute_flops(self, tokens: int) -> int:
        return self.recompute_flops_per_token * tokens + self.recompute_flops_per_token_squared * tokens * tokens

    def flops_per_byte(self, tokens: int) -> float:
        """What one retained byte buys back in recompute; the ledger retains the highest first."""
        return self.recompute_flops(tokens) / max(self.retained_bytes_per_token * tokens, 1)


@dataclass(frozen=True)
class VisitPrice:
    """One visit, priced in per-token units: its own ops, which a ledgered visit always keeps, and its segments."""

    own_recompute_flops_per_token: int
    own_retained_bytes_per_token: int
    segments: tuple[VisitSegment, ...]

    def segment(self, name: str) -> VisitSegment:
        for segment in self.segments:
            if segment.name == name:
                return segment
        raise KeyError(f"{name!r} is not a segment of this visit: {[segment.name for segment in self.segments]}")


@dataclass(frozen=True)
class LedgerPlan:
    """What one visit retains at ``tokens`` under ``budget_bytes``: the segments whose activations stay resident, and
    the recompute those kept activations remove from the backward."""

    price: VisitPrice
    tokens: int
    budget_bytes: int
    retained: frozenset[str]

    @property
    def framed(self) -> tuple[str, ...]:
        """The segments that recompute, in the visit's own order."""
        return tuple(segment.name for segment in self.price.segments if segment.name not in self.retained)

    @property
    def retained_bytes(self) -> int:
        """What one visit holds: its own ops plus every retained segment."""
        owned = self.price.own_retained_bytes_per_token * self.tokens
        return owned + sum(self.price.segment(name).retained_bytes_per_token for name in self.retained) * self.tokens

    @property
    def baseline_bytes(self) -> int:
        """What one visit holds when every segment this price table names is retained, which is what un-checkpointing
        the whole layer costs over the tensors the table names."""
        return (
            self.price.own_retained_bytes_per_token
            + sum(segment.retained_bytes_per_token for segment in self.price.segments)
        ) * self.tokens

    @property
    def recompute_flops(self) -> int:
        """What the backward recomputes at ``tokens``: the framed segments' forward."""
        return sum(self.price.segment(name).recompute_flops(self.tokens) for name in self.framed)

    @property
    def baseline_recompute_flops(self) -> int:
        """What the backward recomputes under the whole-visit frame the ledger replaces."""
        return self.price.own_recompute_flops_per_token * self.tokens + sum(
            segment.recompute_flops(self.tokens) for segment in self.price.segments
        )

    @property
    def removed_recompute_fraction(self) -> float:
        """The share of the visit's recompute the ledger removes."""
        baseline = self.baseline_recompute_flops
        return (baseline - self.recompute_flops) / baseline if baseline else 0.0

    @property
    def saved_fraction(self) -> float:
        """The share of the whole-layer saved set the ledger avoids holding."""
        baseline = self.baseline_bytes
        return (baseline - self.retained_bytes) / baseline if baseline else 0.0


def _solve_segment_knapsack_dp(price: VisitPrice, tokens: int, available_bytes: int) -> frozenset[str]:
    """Exact 0-1 knapsack Pareto-frontier DP over ``price.segments`` under ``available_bytes``."""
    segments = price.segments
    if not segments or available_bytes <= 0:
        free = [seg.name for seg in segments if seg.retained_bytes_per_token * tokens <= 0]
        return frozenset(free)

    weights = [seg.retained_bytes_per_token * tokens for seg in segments]
    values = [seg.recompute_flops(tokens) for seg in segments]

    if len(segments) <= 20:
        # Exact Pareto frontier of (retained_bytes, removed_flops, bitmask), pruned to strictly increasing flops.
        frontier: list[tuple[int, int, int]] = [(0, 0, 0)]
        for idx, (w, v) in enumerate(zip(weights, values, strict=True)):
            if w > available_bytes:
                continue
            bit = 1 << idx
            merged = list(frontier)
            for b, val, mask in frontier:
                nb = b + w
                if nb <= available_bytes:
                    merged.append((nb, val + v, mask | bit))
            merged.sort(key=lambda s: (s[0], -s[1], s[2]))
            pruned: list[tuple[int, int, int]] = []
            best_val = -1
            for b, val, mask in merged:
                if val > best_val:
                    pruned.append((b, val, mask))
                    best_val = val
            frontier = pruned
        _, _, best_mask = frontier[-1]
        return frozenset(segments[idx].name for idx in range(len(segments)) if (best_mask >> idx) & 1)

    # Exact branch-and-bound fallback when a visit declares more than 20 segments.
    order = sorted(
        range(len(segments)),
        key=lambda i: values[i] / max(weights[i], 1),
        reverse=True,
    )
    best_val = 0
    best_bytes = 0
    best_mask = 0

    def upper_bound(pos: int, rem: int, cur_val: int) -> float:
        ub = float(cur_val)
        cap = rem
        for j in range(pos, len(order)):
            idx = order[j]
            w, v = weights[idx], values[idx]
            if w <= cap:
                ub += v
                cap -= w
            else:
                if w > 0:
                    ub += (cap / w) * v
                break
        return ub

    def dfs(pos: int, rem: int, cur_bytes: int, cur_val: int, mask: int) -> None:
        nonlocal best_val, best_bytes, best_mask
        if cur_val > best_val or (cur_val == best_val and cur_bytes < best_bytes):
            best_val = cur_val
            best_bytes = cur_bytes
            best_mask = mask
        if pos == len(order) or upper_bound(pos, rem, cur_val) <= best_val:
            return
        idx = order[pos]
        w, v = weights[idx], values[idx]
        if w <= rem:
            dfs(pos + 1, rem - w, cur_bytes + w, cur_val + v, mask | (1 << idx))
        dfs(pos + 1, rem, cur_bytes, cur_val, mask)

    dfs(0, available_bytes, 0, 0, 0)
    return frozenset(segments[idx].name for idx in range(len(segments)) if (best_mask >> idx) & 1)


def plan_ledger(price: VisitPrice, tokens: int, budget_bytes: int) -> LedgerPlan:
    """The optimal subset of segments to retain at ``tokens`` under ``budget_bytes``, solved via exact 0-1 knapsack DP.

    Maximizes removed recompute FLOPs (breaking exact ties by fewest retained bytes). A budget that holds only the
    visit's own ops retains no segment, which is every segment framed: the smallest set a ledger can hold, and never
    larger than the whole-visit frame it replaces."""
    if budget_bytes < 0:
        raise ValueError(f"A ledger budget is a byte count and cannot be negative, got {budget_bytes}.")
    if tokens < 1:
        raise ValueError(f"A ledger prices a visit at one or more tokens, got {tokens}.")
    spent = price.own_retained_bytes_per_token * tokens
    if spent > budget_bytes:
        raise ValueError(
            f"One visit's own activations hold {spent} bytes at {tokens} tokens, over the {budget_bytes}-byte ledger "
            f"budget: raise the budget or shorten the micro-step."
        )
    retained = _solve_segment_knapsack_dp(price, tokens, budget_bytes - spent)
    return LedgerPlan(price=price, tokens=tokens, budget_bytes=budget_bytes, retained=retained)


def auto_ledger_budget_bytes(
    price: VisitPrice,
    *,
    tokens: int,
    passes: int,
    total_device_bytes: int,
    activation_fraction: float = 0.20,
) -> int:
    """Smart default micro-step ledger budget across ``1k..32k`` when ``HALO_RECOMPUTE_LEDGER_GB`` is unset.

    Sizes up to ``total_device_bytes * activation_fraction`` (leaving headroom for weights, LoRA, optimizer and
    workspace) and ensures 16k/32k never silently drop retention while fitting inside the device cap."""
    if tokens < 1:
        raise ValueError(f"A ledger prices a visit at one or more tokens, got {tokens}.")
    visit_count = max(1, passes)
    own_total = price.own_retained_bytes_per_token * tokens * visit_count
    full_visit = (
        price.own_retained_bytes_per_token + sum(seg.retained_bytes_per_token for seg in price.segments)
    ) * tokens
    full_total = full_visit * visit_count
    if total_device_bytes <= 0:
        return own_total
    cap = int(total_device_bytes * activation_fraction)
    # When full retention fits below the safe activation ceiling, take only what full retention needs.
    if full_total <= cap:
        return full_total
    # Otherwise keep at least own_total so plan_ledger remains feasible, capped at the safe device activation ceiling
    # when the ceiling accommodates own_total (and floored at own_total when device memory is synthetic/tiny).
    return max(cap, own_total)


def inkling2_visit_price(config) -> VisitPrice:
    """Inkling-2-Mini's visit from its config: the router, the short convolutions, the block residual and the message
    gates are the visit's own ops; attention and the routed experts are its two segments.

    ``mlp`` is the one that pays. Its saved set is the ``[8T, 2M]`` gate/up intermediate the softcapped GLU backward
    reads, one row per token per routed expert, and the recompute it replaces is both expert GEMMs. ``self_attn``'s
    saved set is dominated by the compact relative logits, which cost a fraction of its projections to rebuild."""
    hidden = config.hidden_size
    intermediate = config.moe_intermediate_size
    experts = config.num_experts_per_tok
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", heads)
    head_dim = getattr(config, "head_dim", None) or hidden // heads
    rel_extent = getattr(config, "rel_extent", 1024)
    d_rel = getattr(config, "d_rel", 16)
    query_width, kv_width = heads * head_dim, kv_heads * head_dim
    attention_macs = hidden * query_width + 2 * hidden * kv_width + query_width * hidden
    attention_macs += hidden * heads * d_rel + heads * d_rel * rel_extent
    # A full visit's band spans the sequence: 2 * 2 * T * (heads * head_dim) FLOP, over the forward's eight visits.
    full_core_flops_per_token_squared = 2 * 2 * query_width / _INKLING2_FULL_VISITS
    mlp_macs = experts * (hidden * 2 * intermediate + intermediate * hidden)
    return VisitPrice(
        own_recompute_flops_per_token=int(2 * _INKLING2_OWN_MACS_PER_TOKEN),
        own_retained_bytes_per_token=2 * hidden,
        segments=(
            VisitSegment(
                "self_attn",
                recompute_flops_per_token=int(2 * attention_macs + _INKLING2_LOCAL_CORE_FLOPS_PER_VISIT),
                # q, k, v, the o projection's input, and the compact relative logits.
                retained_bytes_per_token=2 * (2 * query_width + 2 * kv_width + heads * rel_extent),
                recompute_flops_per_token_squared=full_core_flops_per_token_squared,
            ),
            VisitSegment(
                "mlp",
                recompute_flops_per_token=int(2 * mlp_macs),
                # The gate/up intermediate: one row per token per routed expert.
                retained_bytes_per_token=2 * 2 * experts * intermediate,
            ),
        ),
    )


def gemma4_visit_price(config) -> VisitPrice:
    """Gemma 4 26B-A4B's layer visit: dense MLP + self-attention, plus routed experts when ``enable_moe_block``."""
    hidden = config.hidden_size
    intermediate = config.intermediate_size
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", heads)
    head_dim = getattr(config, "head_dim", None) or hidden // heads
    sliding_window = getattr(config, "sliding_window", 512)
    q_width, kv_width = heads * head_dim, kv_heads * head_dim
    attn_macs = hidden * q_width + 2 * hidden * kv_width + q_width * hidden
    mlp_macs = 3 * hidden * intermediate
    segments = [
        VisitSegment(
            "self_attn",
            recompute_flops_per_token=int(2 * attn_macs),
            retained_bytes_per_token=2 * (2 * q_width + 2 * kv_width + heads * sliding_window),
            recompute_flops_per_token_squared=int(
                2 * 2 * q_width / max(getattr(config, "num_hidden_layers", 30) // 5, 1)
            ),
        ),
        VisitSegment(
            "mlp",
            recompute_flops_per_token=int(2 * mlp_macs),
            retained_bytes_per_token=2 * 2 * intermediate,
        ),
    ]
    if getattr(config, "enable_moe_block", False):
        experts = getattr(config, "top_k_experts", None) or 8
        moe_inter = getattr(config, "moe_intermediate_size", None) or intermediate
        moe_macs = experts * (hidden * 2 * moe_inter + moe_inter * hidden)
        segments.append(
            VisitSegment(
                "experts",
                recompute_flops_per_token=int(2 * moe_macs),
                retained_bytes_per_token=2 * 2 * experts * moe_inter,
            )
        )
    return VisitPrice(
        own_recompute_flops_per_token=int(2 * 4 * hidden),
        own_retained_bytes_per_token=2 * hidden,
        segments=tuple(segments),
    )


def muse_glimmer_visit_price(config) -> VisitPrice:
    """Muse Glimmer 30B's layer visit: centered norms as own ops; ``self_attn`` and ``mlp`` as segments."""
    hidden = config.hidden_size
    intermediate = config.intermediate_size
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", heads)
    head_dim = getattr(config, "head_dim", None) or hidden // heads
    sliding_window = getattr(config, "sliding_window", None) or 2048
    q_width, kv_width = heads * head_dim, kv_heads * head_dim
    attn_macs = hidden * q_width + 2 * hidden * kv_width + q_width * hidden
    mlp_macs = 3 * hidden * intermediate
    return VisitPrice(
        own_recompute_flops_per_token=int(2 * 4 * hidden),
        own_retained_bytes_per_token=2 * hidden,
        segments=(
            VisitSegment(
                "self_attn",
                recompute_flops_per_token=int(2 * attn_macs),
                retained_bytes_per_token=2 * (2 * q_width + 2 * kv_width + heads * sliding_window),
                recompute_flops_per_token_squared=int(
                    2 * 2 * q_width / max(getattr(config, "num_hidden_layers", 64) // 4, 1)
                ),
            ),
            VisitSegment(
                "mlp",
                recompute_flops_per_token=int(2 * mlp_macs),
                retained_bytes_per_token=2 * 2 * intermediate,
            ),
        ),
    )


_VISIT_PRICES: dict[str, Callable[[object], VisitPrice]] = {
    "inkling2_text": inkling2_visit_price,
    "inkling2_loop_text": inkling2_visit_price,
    "gemma4_text": gemma4_visit_price,
    "muse_glimmer_text": muse_glimmer_visit_price,
}


def visit_price(model) -> VisitPrice:
    """The visit prices of the model's family, refused loudly for one that declares none: a ledger with no price table
    would rank every segment at zero and quietly retain none."""
    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    model_type = getattr(config, "model_type", "")
    builder = _VISIT_PRICES.get(model_type)
    if builder is None:
        raise ValueError(
            f"HALO_RECOMPUTE_LEDGER has no visit price for model_type {model_type!r}: the ledger ranks a visit's "
            f"segments from its family's own accounting, and this family declares none. Unset HALO_RECOMPUTE_LEDGER, "
            f"or price the family beside {sorted(_VISIT_PRICES)}."
        )
    return builder(config)


def ledger_would_install(model, *, max_length: int | None, checkpointing: bool) -> bool:
    """Whether this run's ``HALO_RECOMPUTE_LEDGER`` installs a ledger: unset (``auto``) wherever every condition holds,
    ``on`` wherever they hold, ``off`` never.

    The conditions the trainer's wrap check and :func:`apply_recompute_ledger` test before they touch the model, as a
    value the checkpointing plan can read first: a plan that relaxed layers on a step a ledger already owns would
    charge the retained set twice, so it must stand down exactly where this returns True. ``checkpointing`` is the
    run's configured ``gradient_checkpointing`` and not the layers' flags, which the trainer has yet to set when the
    plan is built.
    """
    if recompute_ledger_mode() == "off" or not max_length or not checkpointing:
        return False
    if not plan_layers(model):
        return False
    try:
        visit_price(model)
    except ValueError:
        return False
    return True


class _FramedForward:
    """A module's forward with one checkpoint frame in front of it, so its activations are recomputed instead of held.
    Deliberately not an ``nn.Module``: assigning one to ``forward`` would register it as a submodule."""

    def __init__(self, module: nn.Module, checkpoint_func: Callable):
        self.module = module
        self.inner = module.forward
        self.checkpoint_func = checkpoint_func
        # A reentrant frame hands its outputs a gradient only through an input that carries one; a non-reentrant one
        # records the graph and needs no such input.
        self.reentrant = not _declares_non_reentrant(checkpoint_func)
        functools.update_wrapper(self, self.inner)

    def __call__(self, *args, **kwargs):
        # A no_grad forward (generation, an eval pass) recomputes nothing, so the inner call is the same forward.
        if not torch.is_grad_enabled():
            return self.inner(*args, **kwargs)
        if self.reentrant and not any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
            args = self._gradient_carrying(args)
        return self.checkpoint_func(self.inner, *args, **kwargs)

    def _gradient_carrying(self, args: tuple) -> tuple:
        """A reentrant frame gives a trainable segment no gradient at all unless an input carries one, which a frozen
        embedding above it leaves it without. A detached alias of the first floating argument carries the gradient in
        and keeps the caller's tensor out of the graph, where it has none to receive; a segment with nothing to train
        and no input gradient is left alone."""
        for index, arg in enumerate(args):
            if isinstance(arg, torch.Tensor) and arg.is_floating_point():
                return (*args[:index], arg.detach().requires_grad_(), *args[index + 1 :])
        if any(parameter.requires_grad for parameter in self.module.parameters()):
            raise ValueError(
                f"{type(self.module).__name__} is framed by the recompute ledger, trains parameters, and takes no "
                f"floating tensor as a positional argument, so its frame's outputs could carry no gradient. Pass a "
                f"hidden state positionally, or leave this segment out of the ledger."
            )
        return args


def _segment_module(visit: nn.Module, name: str) -> nn.Module:
    target: object = visit
    for part in name.split("."):
        target = getattr(target, part, None)
        if target is None:
            raise ValueError(
                f"{type(visit).__name__} has no segment {name!r}: the ledger frames a visit's own submodules, and the "
                f"visit holds {[child for child, _ in visit.named_children()]}."
            )
    if not isinstance(target, nn.Module):
        raise ValueError(
            f"{type(visit).__name__}.{name} is {type(target).__name__}, not a module the ledger can frame."
        )
    return target


def _checkpoint_func(module: nn.Module) -> Callable:
    """The module's own checkpoint function, which carries this run's ``use_reentrant`` and the recompute scope a
    DeepEP layer replays its dispatch from, or a bare non-reentrant frame for a module loaded without one."""
    installed = getattr(module, "_gradient_checkpointing_func", None)
    return installed if installed is not None else functools.partial(checkpoint, use_reentrant=False)


def install_visit_ledger(visit: nn.Module, plan: LedgerPlan) -> int:
    """Frame every segment ``plan`` does not retain on ``visit``, and leave the retained ones holding their
    activations. The visit itself must not checkpoint, which would recompute the framed segments a second time."""
    if getattr(visit, "gradient_checkpointing", False):
        raise RuntimeError(
            f"{type(visit).__name__} still has gradient_checkpointing on: a whole-visit frame recomputes every segment "
            f"the ledger frames, so the run would hold the retained set and pay the recompute. Turn the visit's "
            f"checkpointing off before installing its ledger."
        )
    installed = 0
    for name in plan.framed:
        module = _segment_module(visit, name)
        if getattr(module, "_recompute_ledger_segment", None) is not None:
            continue
        module.forward = _FramedForward(module, _checkpoint_func(module))
        module._recompute_ledger_segment = plan
        installed += 1
    return installed


@contextlib.contextmanager
def count_saved_bytes(counter: dict[str, int]) -> Iterator[None]:
    """Add the bytes autograd saves inside the scope to ``counter["bytes"]``, one count per saved tensor in
    ``counter["tensors"]``: the device-resident cost of whatever runs inside it."""

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        counter["bytes"] = counter.get("bytes", 0) + tensor.numel() * tensor.element_size()
        counter["tensors"] = counter.get("tensors", 0) + 1
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved):
        yield


@dataclass(frozen=True)
class LedgerInstall:
    """What a run installed: the one plan every layer shares, the layers it replaced a whole-visit frame on, and the
    per-segment frames it put in their place. ``frames`` is 0 for a run with nothing to ledger."""

    plan: LedgerPlan | None
    layers: int
    frames: int


_AUTO_AUTOGRAD_OVERHEAD = 3.35
_AUTO_BASE_BYTES_PER_TOKEN = 4_700_000
_AUTO_HEADROOM_RESERVE_BYTES = 12 * 1024**3


def auto_ledger_layer_cap(
    plan: LedgerPlan,
    *,
    layer_passes: list[int] | tuple[int, ...],
    free_device_bytes: int,
) -> int:
    """How many decoder layers can safely hold ``plan`` in auto mode without OOMing.

    PyTorch autograd retains ~3.35x the analytical named-segment bytes (conv/norm/router/LoRA/residual saves) and the
    un-ledgered base working set grows ~4.5 MiB per micro-step token. Accounting for both against post-load
    ``free_device_bytes`` (minus a 12 GiB allocator/fragmentation reserve) lets 1k..8k retain as many layers as fit
    while keeping tight max-batch runs (16k+) at zero extra memory.
    """
    if free_device_bytes <= 0 or not layer_passes:
        return 0
    headroom = free_device_bytes - int(plan.tokens * _AUTO_BASE_BYTES_PER_TOKEN) - _AUTO_HEADROOM_RESERVE_BYTES
    if headroom <= 0:
        return 0
    real_per_pass = max(int(plan.retained_bytes * _AUTO_AUTOGRAD_OVERHEAD), 1)
    spent = 0
    count = 0
    for passes_in_layer in layer_passes:
        cost = real_per_pass * max(1, passes_in_layer)
        if spent + cost > headroom:
            break
        spent += cost
        count += 1
    return count


def apply_recompute_ledger(
    model: nn.Module,
    *,
    tokens: int,
    budget_bytes: int | None = None,
    total_device_bytes: int | None = None,
    max_layers: int | None = None,
) -> LedgerInstall:
    """Give every checkpointed layer this run would recompute whole a ledger instead. ``budget_bytes`` is per visit;
    when ``None``, reads ``HALO_RECOMPUTE_LEDGER_GB`` or computes a smart device-aware budget across ``1k..32k``.

    ``HALO_RECOMPUTE_LEDGER=auto`` (unset) installs nothing on a model it cannot price or that held no checkpointed
    layer to ledger, and says why in one line; ``on`` raises on those instead, which is what a run that named the
    ledger asked for."""
    mode = recompute_ledger_mode()
    if mode == "off":
        return LedgerInstall(plan=None, layers=0, frames=0)
    layers = plan_layers(model)
    if not layers:
        if mode == "on":
            raise RuntimeError(
                f"{type(model).__name__} has no text decoder GradientCheckpointingLayer, so a recompute ledger has no "
                f"visit to frame. Unset HALO_RECOMPUTE_LEDGER for this model."
            )
        logger.info(
            f"The recompute ledger stays off: {type(model).__name__} has no text decoder GradientCheckpointingLayer "
            f"to frame, so every layer keeps the checkpointing it had."
        )
        return LedgerInstall(plan=None, layers=0, frames=0)
    try:
        price = visit_price(model)
    except ValueError as exc:
        if mode == "on":
            raise
        logger.info(f"The recompute ledger stays off: {exc}")
        return LedgerInstall(plan=None, layers=0, frames=0)
    if budget_bytes is None:
        passes = sum(plan_passes(model)) or len(layers)
        env_total = recompute_ledger_budget_bytes()
        if env_total is not None:
            budget_bytes = env_total // passes
        else:
            dev_bytes = (
                total_device_bytes
                if total_device_bytes is not None
                else (
                    torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
                    if torch.cuda.is_available()
                    else 0
                )
            )
            budget_bytes = (
                auto_ledger_budget_bytes(price, tokens=tokens, passes=passes, total_device_bytes=dev_bytes) // passes
            )
    plan = plan_ledger(price, tokens=tokens, budget_bytes=budget_bytes)
    ledgered = frames = 0
    for layer in layers:
        if max_layers is not None and ledgered >= max_layers:
            break
        if not layer.gradient_checkpointing:
            continue
        # The whole-visit frame goes: the ledger replaces it with one frame per segment it does not retain.
        layer.gradient_checkpointing = False
        layer._recompute_ledger_plan = plan
        ledgered += 1
        frames += install_visit_ledger(layer, plan)
    return LedgerInstall(plan=plan, layers=ledgered, frames=frames)
