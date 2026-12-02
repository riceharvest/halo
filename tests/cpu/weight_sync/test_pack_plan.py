#!/usr/bin/env python
"""A chunk's packed layout is a static plan: built once per chunk signature, reused by every later pack of it,
refused for a chunk it does not hold, and byte-identical to the grouping rule the wire format assumes."""

from __future__ import annotations

import pytest
import torch

import halo.weight_sync.pack_plan as pack_plan_module
from halo.weight_sync.pack_plan import PackPlanBook, build_pack_plan, signature_of
from halo.weight_sync.staging import PackedChunkStager
from halo.weight_sync.transport.packed_broadcast import (
    PACKED_BUFFER_BYTES,
    pack_tensors,
    pack_tensors_into_arena,
)

_SMALL_BUDGET = 64


def _reference_groups(tensors: list[torch.Tensor], buffer_size_bytes: int) -> list[list[torch.Tensor]]:
    """The grouping rule on its own, as the engine's unpacker assumes it: flat bytes in order, each buffer closed by
    the member that took it past the budget."""
    groups: list[list[torch.Tensor]] = [[]]
    size = 0
    for tensor in tensors:
        flat = tensor.contiguous().view(torch.uint8).view(-1)
        groups[-1].append(flat)
        size += flat.numel()
        if size > buffer_size_bytes:
            groups.append([])
            size = 0
    return [group for group in groups if group]


def _reference_pack(tensors: list[torch.Tensor], buffer_size_bytes: int) -> list[torch.Tensor]:
    """Those buffers packed: a lone member where it lies, several members concatenated."""
    return [
        group[0] if len(group) == 1 else torch.cat(group, dim=0)
        for group in _reference_groups(tensors, buffer_size_bytes)
    ]


def _arena_bytes(tensors: list[torch.Tensor], buffer_size_bytes: int) -> int:
    return sum(
        sum(flat.numel() for flat in group)
        for group in _reference_groups(tensors, buffer_size_bytes)
        if len(group) > 1
    )


class _Arenas:
    """Hands out a fresh arena per pack and records the size each pack asked for."""

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def __call__(self, needed: int) -> torch.Tensor:
        self.sizes.append(needed)
        return torch.empty(needed, dtype=torch.uint8)


def _assert_packs_like_reference(got: list[torch.Tensor], tensors: list[torch.Tensor], budget: int) -> None:
    want = _reference_pack(tensors, budget)
    assert [buffer.numel() for buffer in got] == [buffer.numel() for buffer in want], "the buffer boundaries moved"
    for buffer, expected in zip(got, want, strict=True):
        assert buffer.dtype is torch.uint8 and torch.equal(buffer, expected)


def _chunks() -> dict[str, tuple[list[torch.Tensor], int]]:
    """Chunks the plan must lay out exactly as the rule does, with the budget that forces each shape."""
    bf16 = torch.bfloat16
    return {
        "several tensors": (
            [
                torch.arange(12, dtype=bf16).reshape(3, 4),
                torch.arange(6, dtype=torch.float32).reshape(3, 2),
                torch.arange(8, dtype=torch.int32),
            ],
            _SMALL_BUDGET,
        ),
        "one tensor": ([torch.arange(16, dtype=bf16).reshape(4, 4)], _SMALL_BUDGET),
        "straddling a buffer boundary": (
            [torch.arange(10, dtype=bf16), torch.arange(10, dtype=bf16), torch.arange(10, dtype=bf16)],
            30,
        ),
        "a member past the budget, then small ones": (
            [torch.arange(64, dtype=bf16), torch.arange(4, dtype=bf16), torch.arange(4, dtype=bf16)],
            32,
        ),
        "a non-contiguous member": (
            [torch.linspace(-3.5, 3.5, 9, dtype=torch.float32).reshape(3, 3).t(), torch.arange(5, dtype=bf16)],
            16,
        ),
        "a buffer of one member past the budget": ([torch.arange(40, dtype=bf16), torch.arange(4, dtype=bf16)], 8),
        "a member that exactly fills the budget, then one more": (
            [torch.arange(4, dtype=bf16), torch.arange(4, dtype=bf16), torch.arange(4, dtype=bf16)],
            8,
        ),
    }


@pytest.mark.parametrize("name", sorted(_chunks()))
def test_the_plan_packs_the_same_buffers_as_the_grouping_rule(name):
    """Bit-identical bytes in bit-identical buffer boundaries, through both pack entry points."""
    tensors, budget = _chunks()[name]
    arenas = _Arenas()

    in_arena = pack_tensors_into_arena(tensors, arenas, buffer_size_bytes=budget)

    _assert_packs_like_reference(pack_tensors(tensors, buffer_size_bytes=budget), tensors, budget)
    _assert_packs_like_reference(in_arena, tensors, budget)
    needed = _arena_bytes(tensors, budget)
    assert arenas.sizes == ([needed] if needed else []), "the arena must hold the multi-member buffers and no more"


def test_a_buffer_holding_one_member_costs_no_arena_bytes():
    """Members that each fill their own buffer are sent where they lie, with no arena copy at all."""
    tensors = [torch.arange(20, dtype=torch.bfloat16) for _ in range(3)]
    arenas = _Arenas()

    buffers = pack_tensors_into_arena(tensors, arenas, buffer_size_bytes=1)

    assert arenas.sizes == [], "a single-member buffer must not allocate from the pack arena"
    assert [buffer.untyped_storage().data_ptr() for buffer in buffers] == [
        tensor.untyped_storage().data_ptr() for tensor in tensors
    ]


def test_a_plan_is_built_once_and_reused_for_every_later_pack(monkeypatch):
    """A repeated chunk costs a dict lookup: its layout is not walked again."""
    builds: list[int] = []
    original = pack_plan_module.build_pack_plan

    def counted(signature, buffer_size_bytes):
        builds.append(len(signature))
        return original(signature, buffer_size_bytes)

    monkeypatch.setattr(pack_plan_module, "build_pack_plan", counted)
    book = PackPlanBook()
    chunk = [torch.arange(8, dtype=torch.bfloat16), torch.arange(4, dtype=torch.float32), torch.arange(3)]

    packed = [pack_tensors_into_arena(chunk, _Arenas(), buffer_size_bytes=_SMALL_BUDGET, plans=book) for _ in range(5)]

    assert builds == [3], f"the layout was built {len(builds)} times for five packs of one chunk"
    assert len(book) == 1
    for buffers in packed:
        _assert_packs_like_reference(buffers, chunk, _SMALL_BUDGET)


def test_a_chunk_of_another_signature_is_packed_by_its_own_plan():
    """Same member count, dtypes and bytes, different shapes: the second chunk must not ride the first's plan."""
    bf16 = torch.bfloat16
    book = PackPlanBook()
    first = [torch.zeros((4, 4), dtype=bf16), torch.zeros((2, 3), dtype=torch.float32)]
    second = [torch.zeros((2, 8), dtype=bf16), torch.zeros((3, 2), dtype=torch.float32)]

    in_arena = [
        pack_tensors_into_arena(chunk, _Arenas(), buffer_size_bytes=_SMALL_BUDGET, plans=book)
        for chunk in (first, second)
    ]

    assert len(book) == 2
    assert [plan.signature for plan in book._plans.values()] == [signature_of(first), signature_of(second)]
    for buffers, chunk in zip(in_arena, (first, second), strict=True):
        _assert_packs_like_reference(buffers, chunk, _SMALL_BUDGET)


def test_two_members_of_equal_length_in_the_other_order_are_packed_in_that_order():
    """Byte lengths alone do not identify a chunk: the order of its members is part of its signature."""
    book = PackPlanBook()
    left = torch.arange(8, dtype=torch.uint8)
    right = torch.arange(4, dtype=torch.bfloat16)
    assert left.nbytes == right.nbytes

    forward, backward = (
        pack_tensors_into_arena([*pair], _Arenas(), buffer_size_bytes=_SMALL_BUDGET, plans=book)
        for pair in ((left, right), (right, left))
    )

    assert len(book) == 2
    _assert_packs_like_reference(forward, [left, right], _SMALL_BUDGET)
    _assert_packs_like_reference(backward, [right, left], _SMALL_BUDGET)
    assert not torch.equal(forward[0], backward[0])


def test_a_plan_refuses_tensors_that_are_not_the_members_it_was_built_from():
    """A plan handed a chunk it does not hold fails loud instead of packing the wrong bytes into the arena."""
    tensors = [torch.arange(8, dtype=torch.bfloat16), torch.arange(4, dtype=torch.float32)]
    plan = build_pack_plan(signature_of(tensors), _SMALL_BUDGET)
    arena = torch.empty(plan.arena_bytes, dtype=torch.uint8)

    with pytest.raises(ValueError, match="pack plan"):
        plan.copy_into([tensors[0], tensors[1].reshape(1, 4)], arena)
    with pytest.raises(ValueError, match="pack plan"):
        plan.copy_into([tensors[1], tensors[0]], arena)
    with pytest.raises(ValueError, match="pack plan"):
        plan.copy_into(tensors[:1], arena)


def test_a_group_concatenates_in_its_members_dtype_only_where_that_is_bit_identical():
    """Members of one dtype cat as that dtype; a mixed group, or one starting off an element boundary, cats as bytes."""
    bf16 = torch.bfloat16
    uniform = build_pack_plan(signature_of([torch.zeros(4, dtype=bf16)] * 2), 8)
    mixed = build_pack_plan(
        signature_of([torch.zeros(4, dtype=bf16), torch.zeros(4, dtype=torch.float32)]), _SMALL_BUDGET
    )
    after_an_odd_buffer = [
        torch.zeros(3, dtype=torch.uint8),
        torch.zeros(8, dtype=torch.uint8),
        torch.zeros(4, dtype=bf16),
        torch.zeros(4, dtype=bf16),
    ]
    unaligned = build_pack_plan(signature_of(after_an_odd_buffer), 8)

    assert uniform.groups[0].cat_dtype is bf16
    assert mixed.groups[0].cat_dtype is None
    assert [group.offset for group in unaligned.groups] == [0, 11]
    assert unaligned.groups[1].members == 2 and unaligned.groups[1].cat_dtype is None, (
        "a buffer starting eleven bytes in cannot be viewed as bf16"
    )
    _assert_packs_like_reference(
        pack_tensors_into_arena(after_an_odd_buffer, _Arenas(), buffer_size_bytes=8), after_an_odd_buffer, 8
    )


def test_a_stager_packs_a_repeated_chunk_through_the_plan_it_already_holds(monkeypatch):
    """Two syncs of one layout stage the same plan: the layout of a chunk is not walked again."""
    builds: list[int] = []
    original = pack_plan_module.build_pack_plan

    def counted(signature, buffer_size_bytes):
        builds.append(len(signature))
        return original(signature, buffer_size_bytes)

    monkeypatch.setattr(pack_plan_module, "build_pack_plan", counted)
    stager = PackedChunkStager()
    chunk = [("w", torch.full((8,), 1.5, dtype=torch.bfloat16)), ("b", torch.full((4,), 2.5))]
    plans = [stager.stage([(name, tensor.clone()) for name, tensor in chunk]).wire for _ in range(3)]

    assert builds == [2], f"the layout was built {len(builds)} times for three packs of one chunk"
    for wire in plans:
        _assert_packs_like_reference(wire, [tensor for _, tensor in chunk], PACKED_BUFFER_BYTES)
    stager.release()


def test_a_released_arena_leaves_no_plan_behind_that_a_later_chunk_could_read():
    """The plans are dropped with the arenas, so a chunk after a release packs into a fresh arena."""
    stager = PackedChunkStager()
    packed = [(f"a{i}", torch.full((8,), float(i + 1), dtype=torch.bfloat16)) for i in range(3)]
    staged = stager.stage(packed)
    chunk_signature = signature_of([tensor for _, tensor in packed])

    assert len(stager._plans) == 1
    first_plan = stager._plans.plan(chunk_signature, PACKED_BUFFER_BYTES)
    stager.release()

    assert len(stager._plans) == 0, "a released stager must not keep a plan"
    assert stager.staged_bytes == 0

    later = [(f"b{i}", torch.full((16,), float(i + 1), dtype=torch.bfloat16)) for i in range(2)]
    restaged = stager.stage(later)
    slot = stager._last_slot
    assert slot is not None

    assert len(stager._plans) == 1
    assert stager._plans.plan(signature_of([tensor for _, tensor in later]), PACKED_BUFFER_BYTES) is not first_plan
    assert restaged.wire[0].untyped_storage().data_ptr() == stager._arenas[slot].untyped_storage().data_ptr()
    assert restaged.wire[0].untyped_storage().data_ptr() != staged.wire[0].untyped_storage().data_ptr()
    _assert_packs_like_reference(restaged.wire, [tensor for _, tensor in later], PACKED_BUFFER_BYTES)
    _assert_packs_like_reference(staged.wire, [tensor for _, tensor in packed], PACKED_BUFFER_BYTES)
    with pytest.raises(ValueError, match="pack plan"):
        first_plan.copy_into([tensor for _, tensor in later], stager._arenas[slot])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
