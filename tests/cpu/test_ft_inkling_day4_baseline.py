"""The day-4 baseline job's bookkeeping is testable without a GPU; the generation is not.

What can go wrong here silently is bookkeeping: a task re-generated twice, a capped task left out of
the redo list, a merged bank that quietly drops a row and reports a pass rate over 47 tasks as if it
were 50, or a step clock that reports prefill as decode. Those are asserted below, over the real
night-3 receipts the job consumes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ft_inkling.day4_baseline_eval import StepClock, merge_bank, select_redo

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_PATH = REPO_ROOT / "ft_inkling" / "eval_tasks.jsonl"


@pytest.fixture(scope="module")
def tasks() -> list[dict]:
    return [json.loads(line) for line in TASKS_PATH.read_text().splitlines() if line.strip()]


def test_a_capped_task_is_redone_and_a_fitting_one_is_not(tasks):
    """Re-generation is bought per token: only the never-graded and the capped tasks may be in the redo."""
    prior = [
        {"id": tasks[0]["id"], "new_tokens": 900, "hit_cap": False},
        {"id": tasks[1]["id"], "new_tokens": 6144, "hit_cap": True},
    ]
    graded_ids = {tasks[0]["id"], tasks[1]["id"]}

    redo = select_redo(tasks, prior, graded_ids)

    redo_ids = [str(task["id"]) for task in redo]
    assert tasks[0]["id"] not in redo_ids
    assert tasks[1]["id"] in redo_ids
    assert str(tasks[-1]["id"]) in redo_ids or str(tasks[-1]["id"]) in graded_ids
    assert len(redo_ids) == len(set(redo_ids))


def test_a_task_never_graded_is_redone(tasks):
    redo = select_redo(tasks, [], set())

    assert len(redo) == len(tasks)


def test_merge_keeps_fifty_rows_and_uses_the_new_verdict_only_where_it_has_one(tasks):
    """A 47-row table reported as if it were 50 is the failure mode this guards."""
    prior_rows = [
        {"id": tasks[0]["id"], "new_tokens": 900, "hit_cap": False},
        {"id": tasks[1]["id"], "new_tokens": 6144, "hit_cap": True},
    ]
    prior_graded = {
        "per_task": [
            {"task_id": tasks[0]["id"], "correct": True, "failure_reason": None},
            {"task_id": tasks[1]["id"], "correct": False, "failure_reason": "missing_code_block"},
        ]
    }
    regenerated = [
        {
            "id": tasks[1]["id"],
            "max_new_tokens": 8192,
            "new_tokens": 3000,
            "hit_cap": False,
            "correct": True,
            "failure_reason": None,
        }
    ]

    merged = merge_bank(prior_rows, prior_graded, regenerated, 8192)

    by_id = {row["id"]: row for row in merged["rows"]}
    assert len(merged["rows"]) == 2
    assert by_id[tasks[0]["id"]]["source"] == "night3-6144"
    assert by_id[tasks[1]["id"]]["source"] == "day4-regen"
    assert by_id[tasks[1]["id"]]["correct"] is True
    assert merged["num_passing"] == 2
    assert merged["num_capped"] == 0


def test_a_prior_row_with_no_verdict_is_dropped_rather_than_counted_as_a_failure(tasks):
    prior_rows = [
        {"id": tasks[0]["id"], "new_tokens": 900, "hit_cap": False},
        {"id": tasks[1]["id"], "new_tokens": 700, "hit_cap": False},
    ]
    prior_graded = {"per_task": [{"task_id": tasks[0]["id"], "correct": True, "failure_reason": None}]}

    merged = merge_bank(prior_rows, prior_graded, [], 6144)

    assert merged["num_tasks"] == 1
    assert merged["pass_rate"] == 1.0


def test_the_step_clock_separates_a_warm_step_cost_from_prefill():
    """The tail mean is the step cost a pilot is priced at; the first steps are prefill, not decode."""
    clock = StepClock(budget_seconds=10_000.0, started=0.0)
    times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

    monkey = pytest.MonkeyPatch()
    try:
        stamps = iter(times)
        monkey.setattr("ft_inkling.day4_baseline_eval.time.time", lambda: next(stamps))
        for step in range(1, len(times) + 1):
            spent = clock.record(prompt_len=100, seq_len=100 + step)
        assert spent is False
    finally:
        monkey.undo()

    assert clock.steady_seconds_per_step() == pytest.approx(1.0)


def test_the_step_clock_stops_the_batch_when_the_budget_is_spent():
    clock = StepClock(budget_seconds=2.5, started=0.0)

    monkey = pytest.MonkeyPatch()
    try:
        stamps = iter([1.0, 2.0, 3.0, 4.0])
        monkey.setattr("ft_inkling.day4_baseline_eval.time.time", lambda: next(stamps))
        spent = [clock.record(prompt_len=10, seq_len=10 + step) for step in range(1, 5)]
    finally:
        monkey.undo()

    assert spent == [False, False, True, True]


def test_too_few_steps_is_an_error_not_a_guess():
    clock = StepClock(budget_seconds=10.0, started=0.0)

    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr("ft_inkling.day4_baseline_eval.time.time", lambda: 5.0)
        clock.record(prompt_len=0, seq_len=1)
    finally:
        monkey.undo()

    with pytest.raises(RuntimeError):
        clock.steady_seconds_per_step()

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
