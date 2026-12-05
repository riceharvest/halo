"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing import _declares_non_reentrant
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
    name: str
    recompute_flops_per_token: int
    retained_bytes_per_token: int
    recompute_flops_per_token_squared: int = 0

    def recompute_flops(self, tokens: int) -> int:
        return self.recompute_flops_per_token * tokens + self.recompute_flops_per_token_squared * tokens * tokens

    def flops_per_byte(self, tokens: int) -> float:
        return self.recompute_flops(tokens) / max(self.retained_bytes_per_token * tokens, 1)


@dataclass(frozen=True)
class VisitPrice:
    own_recompute_flops_per_token: int
    own_retained_bytes_per_token: int
    segments: tuple[VisitSegment, ...]

    def segment(self, name: str) -> VisitSegment:
        for segment in self.segments:
            if segment.name == name:
                return segment
        raise KeyError(f"{name!r} not in {[s.name for s in self.segments]}")


@dataclass(frozen=True)
class LedgerPlan:
    price: VisitPrice
    tokens: int
    budget_bytes: int
    retained: frozenset[str]

    @property
    def framed(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.price.segments if s.name not in self.retained)

    @property
    def retained_bytes(self) -> int:
        owned = self.price.own_retained_bytes_per_token * self.tokens
        return owned + sum(self.price.segment(n).retained_bytes_per_token for n in self.retained) * self.tokens

    @property
    def baseline_bytes(self) -> int:
        return (
            self.price.own_retained_bytes_per_token + sum(s.retained_bytes_per_token for s in self.price.segments)
        ) * self.tokens

    @property
    def recompute_flops(self) -> int:
        return sum(self.price.segment(n).recompute_flops(self.tokens) for n in self.framed)

    @property
    def baseline_recompute_flops(self) -> int:
        return self.price.own_recompute_flops_per_token * self.tokens + sum(
            s.recompute_flops(self.tokens) for s in self.price.segments
        )

    @property
    def removed_recompute_fraction(self) -> float:
        b = self.baseline_recompute_flops
        return (b - self.recompute_flops) / b if b else 0.0

    @property
    def saved_fraction(self) -> float:
        b = self.baseline_bytes
        return (b - self.retained_bytes) / b if b else 0.0


def _solve_segment_knapsack_dp(price: VisitPrice, tokens: int, available_bytes: int) -> frozenset[str]:
    segments = price.segments
    if not segments or available_bytes <= 0:
        return frozenset(s.name for s in segments if s.retained_bytes_per_token * tokens <= 0)
    frontier: list[tuple[int, int, int]] = [(0, 0, 0)]
    for idx, seg in enumerate(segments):
        w, v = seg.retained_bytes_per_token * tokens, seg.recompute_flops(tokens)
        if w > available_bytes:
            continue
        bit = 1 << idx
        merged = sorted(
            [*frontier, *((b + w, val + v, m | bit) for b, val, m in frontier if b + w <= available_bytes)],
            key=lambda s: (s[0], -s[1], s[2]),
        )
        frontier, best_val = [], -1
        for b, val, m in merged:
            if val > best_val:
                frontier.append((b, val, m))
                best_val = val
    _, _, best_mask = frontier[-1]
    return frozenset(segments[i].name for i in range(len(segments)) if (best_mask >> i) & 1)


def plan_ledger(price: VisitPrice, tokens: int, budget_bytes: int) -> LedgerPlan:
    if budget_bytes < 0:
        raise ValueError(f"Negative ledger budget: {budget_bytes}")
    if tokens < 1:
        raise ValueError(f"tokens must be >= 1, got {tokens}")
    spent = price.own_retained_bytes_per_token * tokens
    if spent > budget_bytes:
        raise ValueError(f"Own activations {spent}B exceed {budget_bytes}B budget at {tokens} tokens")
    return LedgerPlan(
        price=price,
        tokens=tokens,
        budget_bytes=budget_bytes,
        retained=_solve_segment_knapsack_dp(price, tokens, budget_bytes - spent),
    )


def auto_ledger_budget_bytes(
    price: VisitPrice,
    *,
    tokens: int,
    passes: int,
    total_device_bytes: int,
    activation_fraction: float = 0.20,
) -> int:
    if tokens < 1:
        raise ValueError(f"tokens must be >= 1, got {tokens}")
    visit_count = max(1, passes)
    own_total = price.own_retained_bytes_per_token * tokens * visit_count
    full_total = (
        (price.own_retained_bytes_per_token + sum(s.retained_bytes_per_token for s in price.segments))
        * tokens
        * visit_count
    )
    if total_device_bytes <= 0:
        return own_total
    cap = int(total_device_bytes * activation_fraction)
    return full_total if full_total <= cap else max(cap, own_total)


def inkling2_visit_price(config) -> VisitPrice:
    h, inter, exp, heads = (
        config.hidden_size,
        config.moe_intermediate_size,
        config.num_experts_per_tok,
        config.num_attention_heads,
    )
    kv_heads = getattr(config, "num_key_value_heads", heads)
    hd = getattr(config, "head_dim", None) or h // heads
    rel_ext, d_rel = getattr(config, "rel_extent", 1024), getattr(config, "d_rel", 16)
    qw, kvw = heads * hd, kv_heads * hd
    attn_macs = h * qw + 2 * h * kvw + qw * h + h * heads * d_rel + heads * d_rel * rel_ext
    mlp_macs = exp * (h * 2 * inter + inter * h)
    return VisitPrice(
        own_recompute_flops_per_token=int(2 * _INKLING2_OWN_MACS_PER_TOKEN),
        own_retained_bytes_per_token=2 * h,
        segments=(
            VisitSegment(
                "self_attn",
                recompute_flops_per_token=int(2 * attn_macs + _INKLING2_LOCAL_CORE_FLOPS_PER_VISIT),
                retained_bytes_per_token=2 * (2 * qw + 2 * kvw + heads * rel_ext),
                recompute_flops_per_token_squared=2 * 2 * qw / _INKLING2_FULL_VISITS,
            ),
            VisitSegment(
                "mlp", recompute_flops_per_token=int(2 * mlp_macs), retained_bytes_per_token=2 * 2 * exp * inter
            ),
        ),
    )


def _dense_visit_price(
    config, sw_default: int, n_layers_default: int, full_div: int, *, check_moe: bool = False
) -> VisitPrice:
    h, inter, heads = config.hidden_size, config.intermediate_size, config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", heads)
    hd = getattr(config, "head_dim", None) or h // heads
    sw = getattr(config, "sliding_window", None) or sw_default
    qw, kvw = heads * hd, kv_heads * hd
    attn_macs = h * qw + 2 * h * kvw + qw * h
    segments = [
        VisitSegment(
            "self_attn",
            recompute_flops_per_token=int(2 * attn_macs),
            retained_bytes_per_token=2 * (2 * qw + 2 * kvw + heads * sw),
            recompute_flops_per_token_squared=int(
                2 * 2 * qw / max(getattr(config, "num_hidden_layers", n_layers_default) // full_div, 1)
            ),
        ),
        VisitSegment("mlp", recompute_flops_per_token=int(2 * 3 * h * inter), retained_bytes_per_token=2 * 2 * inter),
    ]
    if check_moe and getattr(config, "enable_moe_block", False):
        exp = getattr(config, "top_k_experts", None) or 8
        moe_i = getattr(config, "moe_intermediate_size", None) or inter
        segments.append(
            VisitSegment(
                "experts",
                recompute_flops_per_token=int(2 * exp * (h * 2 * moe_i + moe_i * h)),
                retained_bytes_per_token=2 * 2 * exp * moe_i,
            )
        )
    return VisitPrice(
        own_recompute_flops_per_token=int(2 * 4 * h), own_retained_bytes_per_token=2 * h, segments=tuple(segments)
    )


def gemma4_visit_price(config) -> VisitPrice:
    return _dense_visit_price(config, 512, 30, 5, check_moe=True)


def muse_glimmer_visit_price(config) -> VisitPrice:
    return _dense_visit_price(config, 2048, 64, 4)


_VISIT_PRICES: dict[str, Callable[[object], VisitPrice]] = {
    "inkling2_text": inkling2_visit_price,
    "inkling2_loop_text": inkling2_visit_price,
    "gemma4_text": gemma4_visit_price,
    "muse_glimmer_text": muse_glimmer_visit_price,
}


def visit_price(model) -> VisitPrice:
    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    model_type = getattr(config, "model_type", "")
    builder = _VISIT_PRICES.get(model_type)
    if builder is None:
        raise ValueError(
            f"HALO_RECOMPUTE_LEDGER has no visit price for {model_type!r} (known: {sorted(_VISIT_PRICES)})"
        )
    return builder(config)


def ledger_would_install(model, *, max_length: int | None, checkpointing: bool) -> bool:
    if recompute_ledger_mode() == "off" or not max_length or not checkpointing or not plan_layers(model):
        return False
    try:
        visit_price(model)
    except ValueError:
        return False
    return True


class _FramedForward:
    def __init__(self, module: nn.Module, checkpoint_func: Callable):
        self.module = module
        self.inner = module.forward
        self.checkpoint_func = checkpoint_func
        self.reentrant = not _declares_non_reentrant(checkpoint_func)
        functools.update_wrapper(self, self.inner)

    def __call__(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self.inner(*args, **kwargs)
        if self.reentrant and not any(isinstance(a, torch.Tensor) and a.requires_grad for a in args):
            args = self._gradient_carrying(args)
        return self.checkpoint_func(self.inner, *args, **kwargs)

    def _gradient_carrying(self, args: tuple) -> tuple:
        for i, arg in enumerate(args):
            if isinstance(arg, torch.Tensor) and arg.is_floating_point():
                return (*args[:i], arg.detach().requires_grad_(), *args[i + 1 :])
        if any(p.requires_grad for p in self.module.parameters()):
            raise ValueError(f"{type(self.module).__name__} framed by ledger needs a positional floating tensor arg")
        return args


def _segment_module(visit: nn.Module, name: str) -> nn.Module:
    target: object = visit
    for part in name.split("."):
        target = getattr(target, part, None)
        if target is None:
            raise ValueError(f"{type(visit).__name__} has no segment {name!r}")
    if not isinstance(target, nn.Module):
        raise ValueError(f"{type(visit).__name__}.{name} is not an nn.Module")
    return target


def _checkpoint_func(module: nn.Module) -> Callable:
    installed = getattr(module, "_gradient_checkpointing_func", None)
    return installed if installed is not None else functools.partial(checkpoint, use_reentrant=False)


def install_visit_ledger(visit: nn.Module, plan: LedgerPlan) -> int:
    if getattr(visit, "gradient_checkpointing", False):
        raise RuntimeError(f"{type(visit).__name__} still has gradient_checkpointing on")
    installed = 0
    for name in plan.framed:
        module = _segment_module(visit, name)
        if getattr(module, "_recompute_ledger_segment", None) is not None:
            continue
        module.forward = _FramedForward(module, _checkpoint_func(module))
        module._recompute_ledger_segment = plan
        installed += 1
    return installed


@dataclass(frozen=True)
class LedgerInstall:
    plan: LedgerPlan | None
    layers: int
    frames: int


_AUTO_AUTOGRAD_OVERHEAD = 3.35
_AUTO_BASE_BYTES_PER_TOKEN = 4_700_000
_AUTO_HEADROOM_RESERVE_BYTES = 12 * 1024**3


def auto_ledger_layer_cap(
    plan: LedgerPlan, *, layer_passes: list[int] | tuple[int, ...], free_device_bytes: int
) -> int:
    if free_device_bytes <= 0 or not layer_passes:
        return 0
    headroom = free_device_bytes - int(plan.tokens * _AUTO_BASE_BYTES_PER_TOKEN) - _AUTO_HEADROOM_RESERVE_BYTES
    if headroom <= 0:
        return 0
    real_per_pass = max(int(plan.retained_bytes * _AUTO_AUTOGRAD_OVERHEAD), 1)
    spent = count = 0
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
    auto_cap: bool = False,
) -> LedgerInstall:
    mode = recompute_ledger_mode()
    if mode == "off":
        return LedgerInstall(plan=None, layers=0, frames=0)
    layers = plan_layers(model)
    if not layers:
        if mode == "on":
            raise RuntimeError(f"{type(model).__name__} has no GradientCheckpointingLayer")
        return LedgerInstall(plan=None, layers=0, frames=0)
    try:
        price = visit_price(model)
    except ValueError as exc:
        if mode == "on":
            raise
        logger.info(f"The recompute ledger stays off: {exc}")
        return LedgerInstall(plan=None, layers=0, frames=0)
    layer_passes = plan_passes(model)
    passes = sum(layer_passes) or len(layers)
    if budget_bytes is None:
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
            free_bytes = dev_bytes
            if auto_cap and mode != "on" and torch.cuda.is_available():
                free_bytes, _ = torch.cuda.mem_get_info(torch.cuda.current_device())
                dev_bytes = min(dev_bytes, free_bytes)
            budget_bytes = (
                auto_ledger_budget_bytes(price, tokens=tokens, passes=passes, total_device_bytes=dev_bytes) // passes
            )
            if auto_cap and mode != "on" and torch.cuda.is_available() and max_layers is None:
                max_layers = auto_ledger_layer_cap(
                    plan_ledger(price, tokens=tokens, budget_bytes=budget_bytes),
                    layer_passes=layer_passes,
                    free_device_bytes=free_bytes,
                )
                if max_layers == 0:
                    return LedgerInstall(plan=None, layers=0, frames=0)
    plan = plan_ledger(price, tokens=tokens, budget_bytes=budget_bytes)
    ledgered = frames = 0
    for layer in layers:
        if max_layers is not None and ledgered >= max_layers:
            break
        if not layer.gradient_checkpointing:
            continue
        layer.gradient_checkpointing = False
        layer._recompute_ledger_plan = plan
        ledgered += 1
        frames += install_visit_ledger(layer, plan)
    return LedgerInstall(plan=plan, layers=ledgered, frames=frames)
