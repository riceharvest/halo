"""One runtime-to-hub expert layout per MoE family: the transform the EP gather and the offline shard merge both
apply to full expert banks (every expert, every expert-TP shard) held in the matmul convention ``[E, K, N]``."""

from __future__ import annotations

import enum
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

# Fused 3-D expert tensor names (dim 0 = expert) as an HF checkpoint spells them, longest first so a suffix
# matcher never reads a ``_bias`` name as its weight. ``up_proj`` is a gateless expert's bank.
HF_FUSED_EXPERT_KEYS: tuple[str, ...] = ("gate_up_proj_bias", "down_proj_bias", "gate_up_proj", "down_proj", "up_proj")
# The three projections of a GLU expert stored apart, as runtime attributes and as a per-expert hub spelling.
SEPARATE_GLU_PROJECTIONS: tuple[str, str, str] = ("gate_proj", "up_proj", "down_proj")
# The two projections of a gateless expert, under one spelling at runtime and on the hub.
SEPARATE_MLP_PROJECTIONS: tuple[str, str] = ("up_proj", "down_proj")
# The ``(gate, up, down)`` per-expert hub spelling of DeepSeek-V4 and LFM-2.
W_GLU_PROJECTIONS: tuple[str, str, str] = ("w1", "w3", "w2")
# The attributes a GLU EP layer holds across its fused, separate and expert-TP layouts.
GLU_PROJECTIONS: tuple[str, ...] = ("gate_up_proj", "gate_proj", "up_proj", "down_proj")
# GPT-OSS adds its biases and the de-interleaved pair the grouped-GEMM and expert-TP layouts store. A root missing here
# drops an expert weight from grad-sync registration; ordered, as the gathers iterate them.
INTERLEAVED_GLU_ROOTS: tuple[str, ...] = (
    *GLU_PROJECTIONS,
    "gate_up_proj_bias",
    "gate_proj_gmm",
    "up_proj_gmm",
    "gate_proj_gmm_bias",
    "up_proj_gmm_bias",
    "gate_proj_bias",
    "up_proj_bias",
    "down_proj_bias",
)


class ExpertLayoutKind(enum.Enum):
    # Contiguous ``[gate; up]`` halves, transposed to ``F.linear`` convention.
    FUSED = "fused"
    # FUSED, then one tensor per expert under ``per_expert_keys``.
    FUSED_SPLIT_PER_EXPERT = "fused_split_per_expert"
    # Gate, up and down stored apart, written one tensor per expert under ``per_expert_keys``.
    SEPARATE_GLU = "separate_glu"
    # Up and down of a gateless expert (Nemotron-H), written one tensor per expert under their own names.
    SEPARATE_MLP = "separate_mlp"
    # GPT-OSS: ``[g0, u0, g1, u1, ...]`` with biases, kept in matmul convention.
    INTERLEAVED_GLU = "interleaved_glu"


# The runtime attributes each kind has a branch for; expert TP stores the GLU halves apart under the plain names,
# GPT-OSS's grouped GEMM under ``*_gmm``.
_RUNTIME_KEYS: dict[ExpertLayoutKind, frozenset[str]] = {
    ExpertLayoutKind.FUSED: frozenset({*HF_FUSED_EXPERT_KEYS, *GLU_PROJECTIONS}),
    ExpertLayoutKind.FUSED_SPLIT_PER_EXPERT: frozenset(GLU_PROJECTIONS),
    ExpertLayoutKind.SEPARATE_GLU: frozenset(SEPARATE_GLU_PROJECTIONS),
    ExpertLayoutKind.SEPARATE_MLP: frozenset(SEPARATE_MLP_PROJECTIONS),
    ExpertLayoutKind.INTERLEAVED_GLU: frozenset(INTERLEAVED_GLU_ROOTS),
}


@dataclass(frozen=True)
class ExpertLayout:
    """``per_expert_keys`` is the ``(gate, up, down)`` spelling of a one-tensor-per-expert checkpoint. ``key_prefix``
    is empty where the EP layer replaces the expert container itself (Gemma 4)."""

    kind: ExpertLayoutKind = ExpertLayoutKind.FUSED
    per_expert_keys: tuple[str, str, str] | None = None
    key_prefix: str = "experts."

    def __post_init__(self):
        per_expert = (ExpertLayoutKind.FUSED_SPLIT_PER_EXPERT, ExpertLayoutKind.SEPARATE_GLU)
        if self.kind in per_expert and self.per_expert_keys is None:
            raise TypeError(
                f"ExpertLayout({self.kind.name}) writes one tensor per expert but names no per_expert_keys."
            )

    @property
    def assembles_in_wire_order(self) -> bool:
        """Whether :func:`to_hub_expert_tensors` writes this layout's hub members into one buffer, in wire order, so a
        weight-sync pack sends that buffer where it lies instead of interleaving and concatenating it again."""
        return self.kind is ExpertLayoutKind.INTERLEAVED_GLU


def interleave_into(dest: torch.Tensor, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``[g0, u0, g1, u1, ...]`` along the last axis of ``dest``, in place, from two separate banks."""
    dest[..., ::2].copy_(gate)
    dest[..., 1::2].copy_(up)
    return dest


def interleave_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``[g0, u0, g1, u1, ...]`` along the last axis, for weights ``[E, H, M]`` and biases ``[E, M]`` alike."""
    interleaved = torch.empty(*gate.shape[:-1], 2 * gate.shape[-1], device=gate.device, dtype=gate.dtype)
    return interleave_into(interleaved, gate, up)


def split_interleaved_gate_up(interleaved: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return interleaved[..., ::2], interleaved[..., 1::2]


def to_w13_w2_expert_adapter(attr: str, side: str, tensor: torch.Tensor) -> tuple[str, torch.Tensor]:
    """One side of a grouped expert adapter (``lora_A`` ``[E, in, r]``, ``lora_B`` ``[E, r, out]``, matmul convention)
    as the per-expert adapter on a w13/w2 checkpoint's expert weight, ``[E, r, in]`` / ``[E, out, r]``: the weight's
    name, ``w13_weight`` for ``gate_up_proj`` and ``w2_weight`` for ``down_proj``, and the tensor. The B rows of
    ``w13_weight`` alternate gate and up, as the checkpoint's w13 rows do."""
    if attr == "gate_up_proj" and side == "B":
        tensor = interleave_gate_up(*tensor.chunk(2, dim=-1))
    return ("w13_weight" if attr == "gate_up_proj" else "w2_weight"), tensor.transpose(1, 2).contiguous()


def iter_per_expert_split(banks: Sequence[tuple[torch.Tensor, tuple[str, ...]]]) -> Iterator[tuple[str, torch.Tensor]]:
    """``("<expert>.<name>", view)`` expert by expert, each bank's expert slice split evenly into one view per name."""
    for expert in range(banks[0][0].shape[0]):
        for bank, names in banks:
            for name, part in zip(names, bank[expert].chunk(len(names)), strict=True):
                yield f"{expert}.{name}", part


def _per_expert_linear_weights(
    banks: Sequence[tuple[torch.Tensor, tuple[str, ...]]], prefix: str, device: torch.device | str
) -> dict[str, torch.Tensor]:
    """Matmul-convention banks stored apart, one ``F.linear``-convention ``<name>.weight`` per expert."""
    return {
        f"{prefix}{key}.weight": part.transpose(0, 1).contiguous().to(device)
        for key, part in iter_per_expert_split(banks)
    }


class HubMember(NamedTuple):
    """One hub tensor of an expert bank: ``pair`` writes an interleaved gate/up member, ``tensor`` a member the gather
    already holds."""

    name: str
    tensor: torch.Tensor | None
    pair: tuple[torch.Tensor, torch.Tensor] | None

    def declared(self) -> tuple[torch.dtype, tuple[int, ...]]:
        """:attr:`tensor`'s dtype and shape, or the interleaved pair's."""
        if self.tensor is not None:
            return self.tensor.dtype, tuple(self.tensor.shape)
        gate, _up = self.pair
        return gate.dtype, (*gate.shape[:-1], 2 * gate.shape[-1])


def _interleaved_hub_members(tensors: Mapping[str, torch.Tensor]) -> list[HubMember]:
    """GPT-OSS's hub members in wire order: the interleaved gate/up bank, the down projection, then the two biases."""
    gate = next((name for name in ("gate_proj_gmm", "gate_proj") if name in tensors), None)
    if gate is None:
        interleaved = [HubMember("gate_up_proj", tensors["gate_up_proj"], None)]
        bias = tensors.get("gate_up_proj_bias")
        if bias is not None:
            interleaved.append(HubMember("gate_up_proj_bias", bias, None))
    else:
        up = gate.replace("gate", "up", 1)
        interleaved = [HubMember("gate_up_proj", None, (tensors[gate], tensors[up]))]
        if f"{gate}_bias" in tensors:
            pair = (tensors[f"{gate}_bias"], tensors[f"{up}_bias"])
            interleaved.append(HubMember("gate_up_proj_bias", None, pair))
    members = [interleaved[0], HubMember("down_proj", tensors["down_proj"], None), *interleaved[1:]]
    down_bias = tensors.get("down_proj_bias")
    if down_bias is not None:
        members.append(HubMember("down_proj_bias", down_bias, None))
    return members


def _assembled_hub_tensors(
    members: Sequence[HubMember], prefix: str, device: torch.device | str
) -> dict[str, torch.Tensor]:
    """``members`` written into one buffer in wire order: an interleaved pair by two strided stores, a bank the gather
    already holds by one copy. The buffer is the wire buffer, so packing it copies nothing."""
    totals = [(member, member.declared()) for member in members]
    sizes = [math.prod(shape) * dtype.itemsize for _, (dtype, shape) in totals]
    buffer = torch.empty(sum(sizes), dtype=torch.uint8, device=device)
    written: dict[str, torch.Tensor] = {}
    offset = 0
    for (member, (dtype, shape)), nbytes in zip(totals, sizes, strict=True):
        slot = buffer[offset : offset + nbytes].view(dtype).view(shape)
        if member.pair is None:
            slot.copy_(member.tensor)
        else:
            interleave_into(slot, *member.pair)
        written[f"{prefix}{member.name}"] = slot
        offset += nbytes
    return written


def to_hub_expert_tensors(
    layout: ExpertLayout,
    tensors: Mapping[str, torch.Tensor],
    *,
    device: torch.device | str,
    assemble: bool = False,
) -> dict[str, torch.Tensor]:
    """Keyed relative to the EP layer before the family's export renames. Raises on a tensor the layout has no branch
    for, as an expert tensor dropped from the export loads and is wrong. ``assemble`` writes the members into one buffer
    in wire order, which a pack sends where it lies, and is refused for a layout whose members are transformed one by
    one (:attr:`ExpertLayout.assembles_in_wire_order`)."""
    accepted = _RUNTIME_KEYS[layout.kind]
    if unexpected := set(tensors) - accepted:
        raise ValueError(
            f"The {layout.kind.name} expert layout found unexpected expert params {sorted(unexpected)}: it covers "
            f"exactly {sorted(accepted)}; refusing to drop them."
        )
    if assemble and not layout.assembles_in_wire_order:
        raise ValueError(
            f"The {layout.kind.name} expert layout cannot be assembled into one wire buffer: its members are "
            f"transformed one by one, so a pack concatenates them instead."
        )
    prefix = layout.key_prefix
    if layout.kind is ExpertLayoutKind.SEPARATE_GLU:
        banks = [
            (tensors[attr], (name,))
            for attr, name in zip(SEPARATE_GLU_PROJECTIONS, layout.per_expert_keys, strict=True)
        ]
        return _per_expert_linear_weights(banks, prefix, device)

    if layout.kind is ExpertLayoutKind.SEPARATE_MLP:
        banks = [(tensors[name], (name,)) for name in SEPARATE_MLP_PROJECTIONS]
        return _per_expert_linear_weights(banks, prefix, device)

    if layout.kind is ExpertLayoutKind.INTERLEAVED_GLU:
        members = _interleaved_hub_members(tensors)
        if assemble:
            return _assembled_hub_tensors(members, prefix, device)
        hub = {
            member.name: (member.tensor if member.pair is None else interleave_gate_up(*member.pair))
            for member in members
        }
        return {f"{prefix}{name}": tensor.to(device) for name, tensor in hub.items()}

    # Concatenating the transposed halves builds the [E, 2M, H] bank in one allocation.
    gate_up = (
        tensors["gate_up_proj"].transpose(1, 2).contiguous()
        if "gate_up_proj" in tensors
        else torch.cat([tensors["gate_proj"].transpose(1, 2), tensors["up_proj"].transpose(1, 2)], dim=1)
    ).to(device)
    down = tensors["down_proj"].transpose(1, 2).contiguous().to(device)
    gate_up_bias = tensors.get("gate_up_proj_bias")
    if layout.kind is ExpertLayoutKind.FUSED_SPLIT_PER_EXPERT:
        gate_name, up_name, down_name = layout.per_expert_keys
        banks = [(gate_up, (gate_name, up_name)), (down, (down_name,))]
        return {f"{prefix}{key}.weight": part.contiguous() for key, part in iter_per_expert_split(banks)}

    hub = {
        "gate_up_proj": gate_up,
        "down_proj": down,
        "gate_up_proj_bias": gate_up_bias,
        "down_proj_bias": tensors.get("down_proj_bias"),
    }
    return {f"{prefix}{name}": tensor.to(device) for name, tensor in hub.items() if tensor is not None}
