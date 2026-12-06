"""The generation half of the bench: it asks, it saves, and it hands every answer to the verifier.

Nothing here talks to a network or a GPU. A transport stand-in returns the task's own reference
implementation behind a fence, so the whole path — render, ask, collect, grade by executing the code,
summarise — runs in-process and the assertions are about the harness, not about a model. The committed
task set is the input, restricted to the stdlib-only tasks so a run stays under a few seconds.
"""

from __future__ import annotations

import json

import pytest

from ft_inkling.eval_runner import (
    GenerationError,
    Usage,
    _post_json,
    answer_one,
    evaluate,
    generate_pass,
    main,
    without_answers,
    write_responses,
)
from ft_inkling.eval_verifier import load_tasks
from tests.common.repo import REPO_ROOT

TASKS_PATH = REPO_ROOT / "ft_inkling" / "eval_tasks.jsonl"


@pytest.fixture(scope="module")
def tasks() -> list[dict]:
    return load_tasks(TASKS_PATH)


def _stdlib_only(tasks: list[dict], limit: int = 3) -> list[dict]:
    """Cheap tasks whose reference and hidden test both run without torch."""
    picked = [t for t in tasks if "torch" not in (t["metadata"]["reference_code"] + t["metadata"]["hidden_test"])]
    return picked[:limit]


def _reply(content: str, *, prompt_tokens: int = 11, completion_tokens: int = 7) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def _fenced(code: str) -> str:
    return f"Some reasoning first.\n\n```python\n{code}\n```\n"


def _reference_transport(reference_by_prompt: dict[str, str]):
    """A transport that answers each task with its own reference implementation, keyed by the user turn."""

    def transport(url: str, payload: dict, headers: dict, timeout: float) -> dict:
        user = [m for m in payload["messages"] if m["role"] == "user"][-1]["content"]
        return _reply(_fenced(reference_by_prompt[user]))

    return transport


# ---------------------------------------------------------------------------
# 1. One answer
# ---------------------------------------------------------------------------


def test_answer_one_sends_the_task_messages_and_reads_the_usage(tasks: list[dict]):
    task = _stdlib_only(tasks)[0]
    seen: dict = {}

    def transport(url: str, payload: dict, headers: dict, timeout: float) -> dict:
        seen.update(url=url, payload=payload, headers=headers, timeout=timeout)
        return _reply("the answer", prompt_tokens=5, completion_tokens=9)

    content, usage = answer_one(
        task,
        base_url="http://example.test/v1/",
        model="served-model",
        seed=7,
        temperature=0.0,
        max_tokens=123,
        api_key="token",
        timeout=30.0,
        transport=transport,
    )

    assert content == "the answer"
    assert usage == Usage(prompt_tokens=5, completion_tokens=9, requests=1)
    assert seen["url"] == "http://example.test/v1/chat/completions"
    assert seen["payload"]["model"] == "served-model"
    assert seen["payload"]["seed"] == 7
    assert seen["payload"]["max_tokens"] == 123
    assert seen["payload"]["temperature"] == 0.0
    assert seen["payload"]["messages"] == task["messages"]
    assert seen["headers"]["Authorization"] == "Bearer token"
    assert seen["timeout"] == 30.0


def test_answer_one_refuses_a_reply_with_no_choices(tasks: list[dict]):
    task = _stdlib_only(tasks)[0]

    def transport(url: str, payload: dict, headers: dict, timeout: float) -> dict:
        return {"choices": []}

    with pytest.raises(GenerationError, match="no choices"):
        answer_one(
            task,
            base_url="http://example.test/v1",
            model="m",
            seed=1,
            temperature=0.0,
            max_tokens=10,
            transport=transport,
        )


def test_an_unreachable_endpoint_is_a_generation_error_before_any_request():
    with pytest.raises(GenerationError, match="unreachable"):
        _post_json("http://127.0.0.1:9/v1/chat/completions", {}, {}, timeout=2.0)


# ---------------------------------------------------------------------------
# 2. One pass over the task set
# ---------------------------------------------------------------------------


def test_generate_pass_keeps_the_answers_it_got_and_reports_the_ones_it_did_not(tasks: list[dict]):
    picked = _stdlib_only(tasks)
    failing = str(picked[0]["id"])
    failing_prompt = picked[0]["messages"][-1]["content"]

    def transport(url: str, payload: dict, headers: dict, timeout: float) -> dict:
        prompt = [m for m in payload["messages"] if m["role"] == "user"][-1]["content"]
        if prompt == failing_prompt:
            raise GenerationError("endpoint error 529: overloaded")
        return _reply(f"answer for {prompt[:8]}")

    answers, usage, errors = generate_pass(
        picked,
        base_url="http://example.test/v1",
        model="m",
        seed=42,
        temperature=0.0,
        max_tokens=10,
        concurrency=2,
        transport=transport,
    )

    assert sorted(errors) == [failing]
    assert failing not in answers
    assert sorted(answers) == sorted({str(task["id"]) for task in picked} - {failing})
    assert usage.requests == len(answers)


# ---------------------------------------------------------------------------
# 3. A full evaluate() over the committed task set
# ---------------------------------------------------------------------------


def _by_reference(tasks: list[dict]):
    return {task["messages"][-1]["content"]: str(task["metadata"]["reference_code"]) for task in tasks}


def test_evaluate_grades_the_references_as_passing_and_reproduces_itself(tasks: list[dict]):
    picked = _stdlib_only(tasks)
    report = evaluate(
        picked,
        base_url="http://example.test/v1",
        model="m",
        seeds=(42, 43),
        max_tokens=10,
        hardware_label="unit test",
        transport=_reference_transport(_by_reference(picked)),
    )

    assert report["mode"] == "generate-and-grade"
    assert report["hardware"] == "unit test"
    assert report["num_tasks"] == len(picked)
    assert report["seeds"] == [42, 43]
    assert [pass_["seed"] for pass_ in report["per_seed"]] == [42, 43]
    for pass_ in report["per_seed"]:
        assert pass_["num_correct"] == len(picked), pass_["rows"]
        assert pass_["pass_at_1"] == 1.0
        assert pass_["failure_reasons"] == {}
        assert pass_["generation_errors"] == {}
        assert {row["category"] for row in pass_["rows"]} <= set(pass_["per_category"])
    assert report["aggregate"]["pass_at_1_mean"] == 1.0
    assert report["aggregate"]["identical_answers_across_seeds"] is True
    assert report["aggregate"]["per_category_mean"]
    assert report["usage"]["requests"] == len(picked) * 2


def test_evaluate_reports_a_missing_code_block_instead_of_a_score(tasks: list[dict]):
    picked = _stdlib_only(tasks, limit=2)
    chatty = {task["messages"][-1]["content"]: "I would rather not write code." for task in picked}
    report = evaluate(
        picked,
        base_url="http://example.test/v1",
        model="m",
        seeds=(42,),
        transport=lambda url, payload, headers, timeout: _reply(chatty[payload["messages"][-1]["content"]]),
    )

    pass_ = report["per_seed"][0]
    assert pass_["num_correct"] == 0
    assert pass_["failure_reasons"] == {"missing_code_block": len(picked)}
    assert {row["failure_reason"] for row in pass_["rows"]} == {"missing_code_block"}


def test_evaluate_marks_an_unanswered_task_rather_than_scoring_it(tasks: list[dict]):
    picked = _stdlib_only(tasks, limit=2)

    def transport(url: str, payload: dict, headers: dict, timeout: float) -> dict:
        raise GenerationError("endpoint error 503: unavailable")

    report = evaluate(picked, base_url="http://example.test/v1", model="m", seeds=(42,), transport=transport)

    pass_ = report["per_seed"][0]
    assert pass_["num_correct"] == 0
    assert pass_["failure_reasons"] == {"generation_failed": len(picked)}
    assert sorted(pass_["generation_errors"]) == sorted(str(task["id"]) for task in picked)
    assert report["aggregate"]["pass_at_1_mean"] == 0.0


def test_evaluate_counts_a_wrong_answer_as_wrong_not_as_an_error(tasks: list[dict]):
    picked = _stdlib_only(tasks, limit=1)
    task = picked[0]
    reference = str(task["metadata"]["reference_code"])
    broken = _fenced(reference.replace("def ", "def broken_", 1))
    report = evaluate(
        picked,
        base_url="http://example.test/v1",
        model="m",
        seeds=(42,),
        transport=lambda url, payload, headers, timeout: _reply(broken),
    )

    row = report["per_seed"][0]["rows"][0]
    assert row["correct"] is False
    assert row["failure_reason"] in {"assertion_failed", "runtime_error", "parity", "syntax_error"}
    assert report["per_seed"][0]["generation_errors"] == {}


# ---------------------------------------------------------------------------
# 4. The two artefacts: a lean receipt and a responses file
# ---------------------------------------------------------------------------


def test_without_answers_drops_the_prose_and_keeps_every_verdict(tasks: list[dict]):
    picked = _stdlib_only(tasks, limit=2)
    report = evaluate(
        picked,
        base_url="http://example.test/v1",
        model="m",
        seeds=(42,),
        transport=_reference_transport(_by_reference(picked)),
    )

    lean = without_answers(report)
    assert all("answers" not in pass_ for pass_ in lean["per_seed"])
    assert [row["id"] for row in lean["per_seed"][0]["rows"]] == [row["id"] for row in report["per_seed"][0]["rows"]]
    assert lean["aggregate"] == report["aggregate"]
    assert "answers" in report["per_seed"][0]


def test_write_responses_writes_one_row_per_answer(tmp_path, tasks: list[dict]):
    picked = _stdlib_only(tasks, limit=2)
    report = evaluate(
        picked,
        base_url="http://example.test/v1",
        model="m",
        seeds=(42, 43),
        transport=_reference_transport(_by_reference(picked)),
    )

    path = tmp_path / "responses.jsonl"
    written = write_responses(report, path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    assert written == len(picked) * 2 == len(rows)
    assert {row["seed"] for row in rows} == {42, 43}
    assert {row["id"] for row in rows} == {str(task["id"]) for task in picked}
    assert all(row["response"].startswith("Some reasoning first.") for row in rows)


# ---------------------------------------------------------------------------
# 5. The CLI refuses a task id the file does not hold
# ---------------------------------------------------------------------------


def test_main_rejects_an_unknown_task_id(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--only", "not-a-real-task-id"])
    assert exit_info.value.code == 2
    assert "not-a-real-task-id" in capsys.readouterr().err

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
