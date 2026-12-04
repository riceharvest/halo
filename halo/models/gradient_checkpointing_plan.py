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

