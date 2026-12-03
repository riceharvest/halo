"""The chunk policies, and the claim they exist to settle: in wire order the chunk count is already maxed out.

``greedy`` is the streaming push's rule and the others are measurements against it. The tests pin what makes them
comparable — every member lands in exactly one chunk, no chunk passes the budget unless a single member does, and
``greedy`` never needs more chunks than the contiguous optimum, which is the ceiling for a policy that may not
reorder. ``sorted-desc`` is shown reaching fewer chunks only because it reorders, which the wire signature forbids.
"""

from __future__ import annotations

import random

import pytest

from halo.weight_sync.chunking import (
    CHUNK_POLICIES,
    chunk_fill_ratios,
    chunk_is_full,
    plan_chunks,
)

BUDGET = 1024


def _streaming_rule(members: list[tuple[str, int]], budget: int) -> list[list[int]]:
    """The partition the push itself makes: hand members over one at a time and flush when the next would pass."""
    chunks: list[list[int]] = []
    current: list[int] = []
    buffered = 0
    for index, (_, nbytes) in enumerate(members):
        if chunk_is_full(buffered, nbytes, budget):
            chunks.append(current)
            current, buffered = [], 0
        current.append(index)
        buffered += nbytes
    if current:
        chunks.append(current)
    return chunks


def _members(sizes: list[int]) -> list[tuple[str, int]]:
    return [(f"layers.{index}.weight", size) for index, size in enumerate(sizes)]


@pytest.mark.parametrize("policy", CHUNK_POLICIES)
def test_every_member_lands_in_exactly_one_chunk(policy: str):
    members = _members([10, 400, 500, 20, 600, 5, 300, 700, 1])
    chunks = plan_chunks(members, budget=BUDGET, policy=policy)

    flat = sorted(index for chunk in chunks for index in chunk)
    assert flat == list(range(len(members)))


@pytest.mark.parametrize("policy", CHUNK_POLICIES)
def test_no_chunk_passes_the_budget_unless_a_single_member_does(policy: str):
    members = _members([900, 200, 200, 200, 200, 200, 1500, 400])
    chunks = plan_chunks(members, budget=BUDGET, policy=policy)

    for chunk in chunks:
        total = sum(members[index][1] for index in chunk)
        oversized_alone = len(chunk) == 1 and members[chunk[0]][1] > BUDGET
        assert total <= BUDGET or oversized_alone, (policy, chunk, total)


def test_greedy_is_the_rule_the_streaming_push_already_applies():
    members = _members([300, 300, 500, 100, 900, 50])
    assert plan_chunks(members, budget=BUDGET, policy="greedy") == _streaming_rule(members, BUDGET)


@pytest.mark.parametrize("seed", range(8))
def test_greedy_never_needs_more_chunks_than_the_contiguous_optimum(seed: int):
    """Taking the longest prefix that fits is optimal for a contiguous partition: no other cut does better."""
    generator = random.Random(seed)
    members = _members([generator.randint(1, 300) for _ in range(120)])

    greedy = plan_chunks(members, budget=BUDGET, policy="greedy")
    optimal = plan_chunks(members, budget=BUDGET, policy="contiguous-optimal")

    assert len(greedy) == len(optimal)
    assert len(optimal) == len(_streaming_rule(members, BUDGET))


def test_the_optimal_partition_is_contiguous_and_unordered():
    """A contiguous policy may not reorder, so each chunk is a run of consecutive indices."""
    members = _members([700, 400, 400, 400, 150])
    chunks = plan_chunks(members, budget=BUDGET, policy="contiguous-optimal")

    for chunk in chunks:
        assert chunk == list(range(chunk[0], chunk[0] + len(chunk)))


def test_sorted_descending_is_the_policy_that_leaves_wire_order():
    """It is the only policy here that does, which is why its result is a measurement and not a plan to send: the
    packed-wire signature is per member in wire order. Its chunk count is measured on gpt-oss-20b's own member list by
    ``scripts/benchmarks/opt_gptoss_chunk_policy.py``; on synthetic lists it can be worse than greedy too, so nothing
    here claims it always wins."""
    members = _members([100, 600, 500, 400])

    sorted_desc = plan_chunks(members, budget=BUDGET, policy="sorted-desc")
    greedy = plan_chunks(members, budget=BUDGET, policy="greedy")

    assert sorted(index for chunk in sorted_desc for index in chunk) == list(range(4))
    assert [index for chunk in greedy for index in chunk] == list(range(4))
    assert [index for chunk in sorted_desc for index in chunk] != list(range(4))


def test_an_oversized_member_opens_its_own_chunk_under_every_policy():
    members = _members([10, 2000, 10])
    for policy in CHUNK_POLICIES:
        chunks = plan_chunks(members, budget=BUDGET, policy=policy)
        assert [1] in chunks, (policy, chunks)


def test_an_empty_member_list_plans_no_chunks():
    for policy in CHUNK_POLICIES:
        assert plan_chunks([], budget=BUDGET, policy=policy) == []


def test_an_unknown_policy_is_refused():
    with pytest.raises(ValueError, match="unknown chunk policy"):
        plan_chunks(_members([10]), budget=BUDGET, policy="first-fit")


def test_fill_ratios_report_the_tail_a_greedy_partition_leaves():
    members = _members([600, 300, 900])
    chunks = plan_chunks(members, budget=BUDGET, policy="greedy")

    ratios = chunk_fill_ratios(members, chunks, BUDGET)

    assert ratios == pytest.approx([900 / BUDGET, 900 / BUDGET])
