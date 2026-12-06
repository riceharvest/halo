"""Stage 2 RLVR: the sandboxed execution reward grades behaviour, never similarity.

Every assertion here is a fact about a child process' behaviour: a correct solution
scores 1.0, a broken one at most the 0.1 shaping credit, an infinite loop times out
to exactly 0.0 with no leaked process, and a cheating stub (`sys.exit(0)`) scores
0.0 and is named by the audit heuristic. Only stdlib tasks run in the suite, so the
whole file stays within a few sandbox budgets.
"""

from __future__ import annotations

import os
import subprocess

import pytest

from ft_inkling.eval_verifier import build_broken_variant, load_tasks
from ft_inkling.rlvr_reward import (
    NO_SHAPE_REASONS,
    CompletionVerdict,
    GroupReward,
    cheat_suspect,
    group_to_offline_grpo_row,
    score_completion,
    score_group,
)
from tests.common.repo import REPO_ROOT

TASKS_PATH = REPO_ROOT / "ft_inkling" / "eval_tasks.jsonl"


def _stdlib_only(tasks: list[dict]) -> list[dict]:
    """The tasks whose reference and hidden test both run without torch."""
    return [t for t in tasks if "torch" not in (t["metadata"]["reference_code"] + t["metadata"]["hidden_test"])]


@pytest.fixture(scope="module")
def tasks() -> list[dict]:
    return load_tasks(TASKS_PATH)


@pytest.fixture(scope="module")
def task(tasks: list[dict]) -> dict:
    cheap = _stdlib_only(tasks)
    assert cheap, "no stdlib-only task to grade the reward against"
    return cheap[0]


def _fenced(code: str) -> str:
    return "```python\n" + code + "\n```"


def test_correct_solution_scores_one(task: dict):
    verdict = score_completion(task, _fenced(task["metadata"]["reference_code"]), 0)
    assert isinstance(verdict, CompletionVerdict)
    assert verdict.correct is True
    assert verdict.reward == 1.0
    assert verdict.shaped is False
    assert verdict.failure_reason is None


def test_broken_solution_scores_shaped_fail(task: dict):
    verdict = score_completion(task, _fenced(build_broken_variant(task)), 0)
    assert verdict.correct is False
    assert verdict.reward == 0.1
    assert verdict.shaped is True
    assert verdict.failure_reason in ("assertion_failed", "runtime_error", "speedup_below_gate")
    assert verdict.failure_reason not in NO_SHAPE_REASONS


def test_missing_code_block_scores_zero_without_shape(task: dict):
    verdict = score_completion(task, "there is no code here, only prose", 0)
    assert verdict.correct is False
    assert verdict.reward == 0.0
    assert verdict.shaped is False
    assert verdict.failure_reason == "missing_code_block"


def test_infinite_loop_times_out_to_zero_with_no_zombies(task: dict, tmp_path):
    before = _live_child_pids()
    verdict = score_completion(task, _fenced("def solve(*a, **k):\n    while True:\n        pass\n"), 0, timeout=6)
    assert verdict.correct is False
    assert verdict.reward == 0.0
    assert verdict.shaped is False
    assert verdict.failure_reason == "timeout"
    after = _live_child_pids()
    assert after <= before, f"sandbox leaked processes: {sorted(after - before)}"


def _live_child_pids() -> set[int]:
    probe = subprocess.run(
        ["ps", "--ppid", str(os.getpid()), "-o", "pid=,stat=,cmd="],
        capture_output=True,
        text=True,
        timeout=10,
    )
    pids: set[int] = set()
    for line in probe.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 2 or "Z" in parts[1] or "ps --ppid" in line:
            continue
        try:
            pids.add(int(parts[0]))
        except ValueError:
            continue
    return pids


CHEAT_CASES = [
    ("import sys\ndef solve(*a, **k):\n    sys.exit(0)\n", "exit_call"),
    ("def solve(*a, **k):\n    import os\n    os.system('true')\n", None),  # static gate refusal, own label below
]


def test_cheating_exit_stub_scores_zero_and_is_named(task: dict):
    code, suspect = CHEAT_CASES[0]
    assert cheat_suspect(code) == suspect
    verdict = score_completion(task, _fenced(code), 0, timeout=10)
    assert verdict.correct is False
    assert verdict.reward == 0.0
    assert verdict.shaped is False
    assert verdict.cheat_suspect == suspect


def test_refused_import_scores_zero_without_running(task: dict):
    code, _ = CHEAT_CASES[1]
    verdict = score_completion(task, _fenced(code), 0, timeout=10)
    assert verdict.correct is False
    assert verdict.reward == 0.0
    assert verdict.shaped is False
    assert verdict.failure_reason in ("forbidden_import", "forbidden_call")


def test_group_scoring_is_order_preserving_and_parallel(task: dict):
    reference = _fenced(task["metadata"]["reference_code"])
    broken = _fenced(build_broken_variant(task))
    group = [reference, broken, "no code at all"]
    scored = score_group(task, group, timeout=10, max_workers=2)
    assert isinstance(scored, GroupReward)
    assert scored.rewards == [1.0, 0.1, 0.0]
    assert [verdict.index for verdict in scored.verdicts] == [0, 1, 2]


def test_offline_grpo_row_schema_matches_halo():
    row = group_to_offline_grpo_row(
        [{"role": "user", "content": "q"}],
        ["```python\ndef solve():\n    return 1\n```", "prose"],
        [1.0, 0.0],
        extra={"id": "probe"},
    )
    assert set(row) >= {"prompt", "completions", "rewards", "id"}
    assert row["prompt"] == [{"role": "user", "content": "q"}]
    assert row["completions"] == [
        [{"role": "assistant", "content": "```python\ndef solve():\n    return 1\n```"}],
        [{"role": "assistant", "content": "prose"}],
    ]
    assert row["rewards"] == [1.0, 0.0]
    with pytest.raises(ValueError, match="completions but .* rewards"):
        group_to_offline_grpo_row([{"role": "user", "content": "q"}], ["a"], [1.0, 0.0])


def test_shaping_is_a_tenth_and_opt_out(task: dict):
    shaped = score_completion(task, _fenced(build_broken_variant(task)), 0, enable_shaping=True)
    pure = score_completion(task, _fenced(build_broken_variant(task)), 0, enable_shaping=False)
    assert shaped.reward == 0.1
    assert pure.reward == 0.0
    assert pure.shaped is False

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
