"""The execution bench grades by running code, and the committed task set proves it can.

Every assertion here is a fact about a child process' behaviour: the reference implementation passes, the
recorded broken variant fails, the policy gate refuses code before it runs, and the CLI turns a mismatch into
a non-zero exit instead of a quiet pass. Only the stdlib-only tasks run in the suite, so the whole file stays
well under a few seconds; the torch tasks take the same path in a `--self-check` on a machine with torch.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ft_inkling.eval_verifier import (
    CATEGORIES,
    CHECKS,
    DIFFICULTIES,
    build_broken_variant,
    grade_response,
    grade_responses,
    has_package_ancestor,
    load_tasks,
    main,
    run_task,
    sandbox_base_dir,
    select_tasks,
    self_check,
)
from tests.common.repo import REPO_ROOT

TASKS_PATH = REPO_ROOT / "ft_inkling" / "eval_tasks.jsonl"


@pytest.fixture(scope="module")
def tasks() -> list[dict]:
    return load_tasks(TASKS_PATH)


def _stdlib_only(tasks: list[dict]) -> list[dict]:
    """The tasks whose reference and hidden test both run without torch, so the suite stays fast."""
    return [t for t in tasks if "torch" not in (t["metadata"]["reference_code"] + t["metadata"]["hidden_test"])]


def _cheap_ids(tasks: list[dict]) -> str:
    return ",".join(str(t["id"]) for t in _stdlib_only(tasks))


def _write_tasks(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. The committed task set
# ---------------------------------------------------------------------------


def test_task_set_is_complete_and_valid(tasks: list[dict]):
    assert len(tasks) == 50, f"the bench ships 50 tasks, this checkout holds {len(tasks)}"
    assert {t["category"] for t in tasks} == set(CATEGORIES)
    assert {t["difficulty"] for t in tasks} == set(DIFFICULTIES)
    assert {t["metadata"]["check"] for t in tasks} == set(CHECKS)
    for task in tasks:
        meta = task["metadata"]
        assert "def check(" in meta["hidden_test"], f"{task['id']} grades nothing: its hidden test has no check()"
        # A broken variant per task is what makes the set provable: the gate is only real if it bites.
        assert build_broken_variant(task) != meta["reference_code"], f"{task['id']} broken variant is the reference"
        if meta["check"] == "speedup":
            assert meta["min_speedup"] > 1.0
            assert meta["repeats"] >= 3


def test_every_stdlib_task_passes_its_reference_and_fails_its_broken_variant(tasks: list[dict]):
    cheap = _stdlib_only(tasks)
    assert len(cheap) >= 10, f"only {len(cheap)} tasks run without torch; the CPU suite would grade almost nothing"
    report = self_check(cheap)
    assert report["num_tasks"] == len(cheap)
    assert report["references_passing"] == len(cheap), report["unexpected"]
    assert report["broken_failing"] == len(cheap), report["unexpected"]
    assert report["unexpected"] == []


def test_self_check_flags_a_hidden_test_that_stops_grading(tmp_path: Path, tasks: list[dict]):
    """A hidden test that asserts nothing must be reported, and must make the CLI exit non-zero."""
    task = json.loads(json.dumps(_stdlib_only(tasks)[0]))
    task["metadata"]["hidden_test"] = 'def check(candidate, ctx):\n    return {"assertions": 0}\n'
    task_path = _write_tasks(tmp_path / "tasks.jsonl", [task])

    report = self_check(load_tasks(task_path))
    assert report["references_passing"] == 1
    assert report["broken_failing"] == 0
    assert [row["id"] for row in report["unexpected"]] == [task["id"]]

    output = tmp_path / "report.json"
    assert main(["--tasks", str(task_path), "--self-check", "--output", str(output)]) == 1
    assert json.loads(output.read_text(encoding="utf-8"))["self_check"]["unexpected"]


# ---------------------------------------------------------------------------
# 2. Grading one answer
# ---------------------------------------------------------------------------


def test_forbidden_code_is_refused_before_it_runs(tasks: list[dict]):
    """The policy gate is a verdict, not a crash, and it fires before the child process exists."""
    task = _stdlib_only(tasks)[0]
    entrypoint = task["metadata"]["entrypoint"]
    net = f"import socket\n\n\ndef {entrypoint}(*args, **kwargs):\n    return socket.gethostname()\n"
    shell = f"import os\n\n\ndef {entrypoint}(*args, **kwargs):\n    return os.system('true')\n"
    disk = f"def {entrypoint}(*args, **kwargs):\n    return open('/etc/hostname').read()\n"
    assert run_task(task, net).failure_reason == "forbidden_import"
    assert run_task(task, shell).failure_reason == "forbidden_call"
    assert run_task(task, disk).failure_reason == "forbidden_call"


def test_malformed_answers_are_distinct_failures(tasks: list[dict]):
    task = _stdlib_only(tasks)[0]
    assert grade_response(task, "the answer is 42, no code here").failure_reason == "missing_code_block"
    assert run_task(task, "def broken(:\n").failure_reason == "syntax_error"
    assert run_task(task, "X = 1\n").failure_reason == "runtime_error"


def test_a_wrong_answer_fails_on_its_assertion(tasks: list[dict]):
    task = _stdlib_only(tasks)[0]
    entrypoint = task["metadata"]["entrypoint"]
    wrong = f"def {entrypoint}(*args, **kwargs):\n    return None\n"
    result = run_task(task, wrong)
    assert result.correct is False
    assert result.failure_reason in {"assertion_failed", "runtime_error", "non_finite_output"}


def test_the_timeout_kills_the_child(tasks: list[dict]):
    task = _stdlib_only(tasks)[0]
    entrypoint = task["metadata"]["entrypoint"]
    sleepy = f"import time\n\n\ndef {entrypoint}(*args, **kwargs):\n    time.sleep(30)\n    return None\n"
    assert run_task(task, sleepy, timeout=0.5).failure_reason == "timeout"


# ---------------------------------------------------------------------------
# 3. The CLI
# ---------------------------------------------------------------------------


def test_cli_self_check_passes_on_a_subset_and_writes_its_report(tmp_path: Path, tasks: list[dict]):
    output = tmp_path / "self_check.json"
    assert main(["--self-check", "--only", _cheap_ids(tasks), "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["num_selected"] == len(_stdlib_only(tasks))
    assert report["self_check"]["unexpected"] == []


def test_cli_requires_a_mode(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2
    assert "--self-check" in capsys.readouterr().err


def test_cli_rejects_an_unknown_task_id():
    with pytest.raises(SystemExit) as exit_info:
        main(["--self-check", "--only", "no-such-task"])
    assert exit_info.value.code == 2


def test_select_tasks_keeps_the_file_order(tasks: list[dict]):
    ids = [str(task["id"]) for task in tasks[:3]]
    selected = select_tasks(tasks, ",".join(reversed(ids)))
    assert [str(task["id"]) for task in selected] == ids
    assert select_tasks(tasks, "") == tasks


def test_grade_responses_scores_known_ids_and_reports_unknown_ones(tmp_path: Path, tasks: list[dict]):
    task = _stdlib_only(tasks)[0]
    reference = task["metadata"]["reference_code"]
    rows = [
        {"id": task["id"], "response": f"Here it is.\n\n```python\n{reference}\n```\n"},
        {"id": task["id"], "response": "```python\ndef nothing():\n    pass\n```\n"},
        {"id": "no-such-task", "response": "```python\npass\n```\n"},
    ]
    responses = tmp_path / "responses.jsonl"
    responses.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    report = grade_responses(tasks, responses)
    assert report["graded"] == 2
    assert [row["id"] for row in report["unknown_ids"]] == ["no-such-task"]
    assert [row["correct"] for row in report["rows"]] == [True, False]
    assert report["summary"]["pass_at_1"] == 0.5
    assert report["summary"]["failure_reasons"]

    # An unknown id makes the run non-zero: a response the bench cannot grade is not a pass.
    assert main(["--tasks", str(TASKS_PATH), "--responses", str(responses)]) == 1


def test_grade_responses_raises_on_broken_json(tmp_path: Path, tasks: list[dict]):
    responses = tmp_path / "responses.jsonl"
    responses.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        grade_responses(tasks, responses)


# ---------------------------------------------------------------------------
# 4. Where the child runs
# ---------------------------------------------------------------------------


def test_sandbox_base_dir_avoids_package_ancestors():
    base = sandbox_base_dir()
    assert base.is_dir()
    assert not has_package_ancestor(base)
    nested = base / "probe" / "deeper"
    nested.mkdir(parents=True, exist_ok=True)
    try:
        assert not has_package_ancestor(nested)
    finally:
        nested.rmdir()
        nested.parent.rmdir()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
