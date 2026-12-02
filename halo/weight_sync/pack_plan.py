"""The wire-buffer layout of one packed chunk: which members share a buffer, where each buffer sits in the pack
arena, and the dtype its members concatenate in. Built from a chunk's signature and reused for every later pack of
the same one, so a repeated chunk costs a dict lookup instead of a walk over its parameters."""

from collections.abc import Sequence
from typing import NamedTuple

import torch

# ``(dtype, shape, nbytes)`` per member in wire order: what a plan is built from and what it is checked against.
PackSignature = tuple[tuple[torch.dtype, torch.Size, int], ...]


class PackedGroup(NamedTuple):
    """One wire buffer: members ``first:end`` of the chunk, ``nbytes`` long, at byte ``offset`` of the arena. A buffer
    of a single member is sent from where that member lies and takes no arena space. ``cat_dtype`` is the dtype the
    members are concatenated in, the one they all have when the buffer starts on a boundary of its element size;
    ``None`` concatenates their bytes."""

    first: int
    end: int
    offset: int
    nbytes: int
    cat_dtype: torch.dtype | None

    @property
    def members(self) -> int:
        """How many members share this buffer."""
        return self.end - self.first


def signature_of(tensors: Sequence[torch.Tensor]) -> PackSignature:
    """``tensors``' dtypes, shapes and byte lengths, in order: what a plan is keyed and checked on."""
    return tuple((tensor.dtype, tensor.shape, tensor.nbytes) for tensor in tensors)


def wire_window(members: Sequence[torch.Tensor]) -> torch.Tensor | None:
    """``members`` as the one ``uint8`` buffer a wire buffer of them is, when the producer already wrote them that way:
    each contiguous, each starting exactly where the one before it ends, all inside one storage. ``None`` otherwise,
    which is a chunk whose buffer has to be concatenated into the pack arena."""
    if not members or any(member.nbytes == 0 or not member.is_contiguous() for member in members):
        return None
    storage = members[0].untyped_storage()
    start = members[0].data_ptr()
    end = start
    for member in members:
        if member.data_ptr() != end or member.untyped_storage().data_ptr() != storage.data_ptr():
            return None
        end += member.nbytes
    first = torch.empty(0, dtype=torch.uint8, device=members[0].device)
    return first.set_(storage, start - storage.data_ptr(), (end - start,), (1,))


class PackPlan:
    """One chunk's buffers in wire order and the arena bytes its multi-member buffers occupy. It holds no tensor, so
    it stays valid across the arenas it was packed into."""

    __slots__ = ("signature", "groups", "arena_bytes")

    def __init__(self, signature: PackSignature, groups: tuple[PackedGroup, ...]) -> None:
        self.signature = signature
        self.groups = groups
        self.arena_bytes = sum(group.nbytes for group in groups if group.members > 1)

    def needs_arena(self, tensors: Sequence[torch.Tensor]) -> bool:
        """Whether a buffer of this plan holds several members that are not already in wire order, so the pack has to
        concatenate them into an arena; ``False`` for a chunk whose buffers its producer already wrote."""
        return any(
            group.members > 1 and wire_window(tensors[group.first : group.end]) is None for group in self.groups
        )

    def copy_into(self, tensors: Sequence[torch.Tensor], arena: torch.Tensor | None) -> list[torch.Tensor]:
        """``tensors`` packed as this plan lays them out, in wire order: a multi-member buffer taken where it lies when
        its producer wrote it in wire order, else concatenated into ``arena``; a single member's buffer being its own
        bytes. Raises when ``tensors`` are not the members this plan was built from, as the packed bytes would then be
        the wrong ones."""
        if signature_of(tensors) != self.signature:
            raise ValueError(
                f"This pack plan packs {len(self.signature)} members of "
                f"{sum(nbytes for _, _, nbytes in self.signature)} bytes, not the {len(tensors)} tensors of "
                f"{sum(tensor.nbytes for tensor in tensors)} bytes offered."
            )
        buffers: list[torch.Tensor] = []
        for group in self.groups:
            members = tensors[group.first : group.end]
            if group.members == 1:
                buffers.append(members[0].reshape(-1).view(torch.uint8))
                continue
            if (assembled := wire_window(members)) is not None:
                buffers.append(assembled)
                continue
            assert arena is not None
            dest = arena[group.offset : group.offset + group.nbytes]
            flat = [member.reshape(-1) for member in members]
            if group.cat_dtype is None:
                torch.cat([member.view(torch.uint8) for member in flat], dim=0, out=dest)
            else:
                torch.cat(flat, dim=0, out=dest.view(group.cat_dtype))
            buffers.append(dest)
        return buffers


def _packed_group(signature: PackSignature, first: int, end: int, offset: int, nbytes: int) -> PackedGroup:
    dtype = signature[first][0]
    uniform = all(member[0] is dtype for member in signature[first:end])
    aligned = offset % dtype.itemsize == 0
    return PackedGroup(first, end, offset, nbytes, dtype if end - first > 1 and uniform and aligned else None)


def build_pack_plan(signature: PackSignature, buffer_size_bytes: int) -> PackPlan:
    """The layout of ``signature`` on the packed wire: buffers of members in order, each closed once it passes
    ``buffer_size_bytes``, which keeps the member that passed it."""
    groups: list[PackedGroup] = []
    first = 0
    size = 0
    offset = 0
    for index, (_, _, nbytes) in enumerate(signature):
        size += nbytes
        if size > buffer_size_bytes:
            group = _packed_group(signature, first, index + 1, offset, size)
            groups.append(group)
            if group.members > 1:
                offset += size
            first = index + 1
            size = 0
    if first < len(signature):
        groups.append(_packed_group(signature, first, len(signature), offset, size))
    return PackPlan(signature, tuple(groups))


class PackPlanBook:
    """The plans of the chunks a stager packs, keyed on each chunk's signature and buffer size: a repeated chunk
    costs a dict lookup, and a chunk whose signature differs gets a plan of its own rather than another chunk's."""

    def __init__(self) -> None:
        self._plans: dict[tuple[int, PackSignature], PackPlan] = {}

    def __len__(self) -> int:
        return len(self._plans)

    def plan(self, signature: PackSignature, buffer_size_bytes: int) -> PackPlan:
        """The plan of ``signature``, built the first time that signature is packed at this buffer size."""
        key = (buffer_size_bytes, signature)
        plan = self._plans.get(key)
        if plan is None:
            plan = self._plans[key] = build_pack_plan(signature, buffer_size_bytes)
        return plan

    def clear(self) -> None:
        """Forget every plan, so the next pack of a signature builds it again."""
        self._plans.clear()
