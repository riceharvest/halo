"""CPU tests for the ft-gpt-oss generation harness: the server recipe, the request, and the grade.

The harness is the only part of the track that needs a GPU, so everything that can be wrong
without one is a test here: the argv serves the pinned image's recipe with the reasoning
plugin and the adapter, the request carries no completion cap and the highest reasoning
effort, decode settings come from the checkpoint's ``generation_config.json``, a run writes
``responses.jsonl`` and ``graded.json``, and a copied training prompt is reported beside the
full-bank score rather than in place of it. A fixture client stands in for the engine, so the
whole path is graded by the real verifier at zero cost.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ft_gpt_oss import eval_generate
from ft_gpt_oss.decontam import ngrams, task_text
from ft_gpt_oss.eval_generate import (
    CONTEXT_WINDOW,
    REASONING_EFFORT,
    REASONING_PARSER,
    REASONING_PARSER_PLUGIN,
    SERVED_MODEL_NAME,
    VLLM_IMAGE,
    chat_body,
    check_window,
    load_subset,
    messages_for,
    overlapping_task_ids,
    read_reply,
    regrade,
    resolve_sampling,
    run_bank,
    select_tasks,
    serve_command,
    stream_row,
    summarise,
    wait_until_ready,
    write_outputs,
)
from ft_gpt_oss.eval_verifier import load_reference_solutions, load_tasks


def _fenced(code: str) -> str:
    """The reply shape a passing answer takes, through the verifier's own extraction."""
    return f"```python\n{code}\n```"


def _fixture_client(tasks: list[dict[str, Any]], references: dict[str, dict[str, str]]):
    """A stand-in engine: task 0 and 1 answered correctly, 2 with the defect, 3 with prose."""

    def client(task: dict[str, Any], seed: int) -> dict[str, Any]:
        index = next(i for i, candidate in enumerate(tasks) if candidate["task_id"] == task["task_id"])
        reference = references[task["task_id"]]
        if index < 2:
            content, completion_tokens, finish = _fenced(reference["reference_code"]), 100 + index, "stop"
        elif index == 2:
            content, completion_tokens, finish = _fenced(reference["broken_code"]), 400, "stop"
        else:
            content, completion_tokens, finish = "I would pack the tensors greedily.", 900, "length"
        return {
            "choices": [
                {
                    "message": {"content": content, "reasoning_content": "analysis channel text"},
                    "finish_reason": finish,
                }
            ],
            "usage": {"prompt_tokens": 512, "completion_tokens": completion_tokens},
        }

    return client


def test_the_server_argv_is_the_pinned_recipe_with_the_plugin_and_the_adapter():
    """The engine is the release image's, the reasoning plugin is named, and the adapter is listed."""
    base = serve_command()
    assert base[:2] == ["vllm", "serve"]
    assert base[2] == eval_generate.DEFAULT_MODEL
    # The default window is the checkpoint's own 131,072, not a truncating budget of ours.
    assert base[base.index("--max-model-len") + 1] == str(CONTEXT_WINDOW) == "131072"
    assert base[base.index("--served-model-name") + 1] == SERVED_MODEL_NAME
    assert base[base.index("--reasoning-parser-plugin") + 1] == REASONING_PARSER_PLUGIN
    assert base[base.index("--reasoning-parser") + 1] == REASONING_PARSER
    assert "--enable-lora" not in base

    served = serve_command(lora_name="stage1", lora_path="/outputs/checkpoint-14")
    assert "--enable-lora" in served
    assert served[served.index("--max-lora-rank") + 1] == "16"
    assert served[served.index("--lora-modules") + 1] == "stage1=/outputs/checkpoint-14"
    # No completion cap is ever a server flag: the window is the only bound.
    assert not any(flag.startswith("--max-tokens") for flag in served)

    with pytest.raises(ValueError, match="adapter needs both"):
        serve_command(lora_name="stage1")
    assert VLLM_IMAGE == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"


def test_the_request_carries_no_completion_cap_and_the_highest_reasoning_effort():
    """No ``max_tokens`` unless pinned, ``high`` effort, and the verifier's own temperature."""
    task = load_tasks()[0]
    sampling = resolve_sampling({"top_p": 0.95, "top_k": 0})
    body = chat_body(SERVED_MODEL_NAME, messages_for(task), sampling=sampling, seed=42)
    assert "max_tokens" not in body
    assert body["chat_template_kwargs"] == {"reasoning_effort": REASONING_EFFORT}
    assert REASONING_EFFORT == "high"
    assert body["temperature"] == 0.0
    assert body["top_p"] == 0.95
    assert body["seed"] == 42
    assert body["model"] == SERVED_MODEL_NAME
    assert [turn["role"] for turn in body["messages"]] == ["system", "user"]
    assert body["messages"][1]["content"] == task["prompt"]

    # A pinned cap is the caller's and travels as given; the harness only refuses to invent one.
    assert (
        chat_body(SERVED_MODEL_NAME, messages_for(task), sampling=sampling, seed=42, max_tokens=64)["max_tokens"] == 64
    )


def test_decode_settings_come_from_the_generation_config_not_from_a_sample():
    """``top_p``/``top_k`` follow the checkpoint file; temperature stays greedy."""
    config = {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "eos_token_id": [200002, 200012]}
    sampling = resolve_sampling(config)
    assert sampling["temperature"] == 0.0, "a checkpoint's temperature would make pass@1 one sample"
    assert sampling["top_p"] == 0.95
    assert sampling["top_k"] == 0
    assert sampling["source"] == "generation_config.json"

    bare = resolve_sampling(None)
    assert bare == {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "source": "defaults"}
    assert resolve_sampling(config, top_p=0.5, top_k=8)["top_p"] == 0.5
    assert resolve_sampling(config, top_k=8)["top_k"] == 8


def test_a_run_writes_both_artefacts_and_grades_with_the_real_verifier(tmp_path: Path):
    """Four fixture replies: two pass, one defect and one prose answer are rejected, by name."""
    tasks = load_tasks()[:4]
    references = load_reference_solutions()
    client = _fixture_client(tasks, references)
    replies, receipt = run_bank(tasks, client, model=SERVED_MODEL_NAME, seeds=(42,), label="fixture")
    graded = summarise(receipt, replies, meta={"label": "fixture"}, tasks=tasks)
    responses_path, graded_path = write_outputs(tmp_path, replies, graded)

    payload = json.loads(graded_path.read_text(encoding="utf-8"))
    assert payload["pass_at_1"] == 0.5
    assert payload["summary"]["runs"] == 4
    assert payload["summary"]["tasks"] == 4
    assert payload["reason_histogram"]["passed"] == 2
    assert payload["reason_histogram"]["missing_code_block"] == 1
    assert sum(count for reason, count in payload["reason_histogram"].items() if reason != "passed") == 2
    # The defect's rejection is the bank's own named reason, not a harness guess.
    defect = next(row for row in payload["results"] if row["task_id"] == tasks[2]["task_id"])
    assert defect["passed"] is False
    assert defect["failure_reason"] in {"assertion_failed", "runtime_error"}

    assert payload["length_capped"] == 1
    assert payload["answered_in_final_channel"] == 4
    tokens = payload["completion_tokens"]
    assert tokens["count"] == 4
    assert (tokens["min"], tokens["max"], tokens["total"]) == (100, 900, 1501)
    assert tokens["median"] == 250.5

    rows = [json.loads(line) for line in responses_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 4
    assert {row["task_id"] for row in rows} == {task["task_id"] for task in tasks}
    assert all("```python" in row["response"] for row in rows[:3])
    assert [row["passed"] for row in rows] == [True, True, False, False]
    assert rows[3]["answer_channel"] == "final" and rows[3]["finish_reason"] == "length"


def test_a_reply_that_never_reached_its_final_channel_is_recorded_not_repaired():
    """The reasoning plugin's split is the grade: content empty, CoT present, scores zero."""
    reply = read_reply(
        {
            "choices": [
                {"message": {"content": "", "reasoning_content": "def f():\n    return 1"}, "finish_reason": "length"}
            ],
            "usage": {"completion_tokens": 2048, "prompt_tokens": 700},
        }
    )
    assert reply["content"] == ""
    assert reply["reasoning"] == "def f():\n    return 1"
    assert reply["finish_reason"] == "length"
    assert reply["completion_tokens"] == 2048

    tasks = load_tasks()[:1]
    replies, receipt = run_bank(
        tasks,
        lambda task, seed: {
            "choices": [{"message": {"content": "", "reasoning_content": "x"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 700, "completion_tokens": 29632},
        },
        model="m",
        seeds=(42,),
    )
    graded = summarise(receipt, replies, meta={}, tasks=tasks)
    assert graded["pass_at_1"] == 0.0
    assert graded["reason_histogram"] == {"missing_code_block": 1}
    assert graded["answered_in_final_channel"] == 0
    # The tokens it spent thinking are counted: an empty answer is not a free one.
    assert graded["completion_tokens"]["max"] == 29632
    assert graded["length_capped"] == 1


def test_a_copied_training_prompt_is_reported_beside_the_full_bank_score(tmp_path: Path):
    """With a leaked prompt, the decontaminated number is the honest one and both are written."""
    tasks = load_tasks()[:4]
    client = _fixture_client(tasks, load_reference_solutions())
    replies, receipt = run_bank(tasks, client, model="m", seeds=(42,))

    leaked = {"id": "row-0", "prompt": tasks[1]["prompt"]}
    dirty = [leaked]
    # A copied prompt reaches its own task and every variant that shares eight tokens with it,
    # which is the gate working: the variants are one prompt with a different number in it.
    flagged = overlapping_task_ids(dirty, tasks)
    assert tasks[1]["task_id"] in flagged
    by_id = {task["task_id"]: task for task in tasks}
    prompt_grams = ngrams(task_text(tasks[1]))
    for task_id in flagged:
        assert ngrams(task_text(by_id[task_id])) & prompt_grams, task_id

    graded = summarise(receipt, replies, meta={}, tasks=tasks, train_rows=dirty)
    assert graded["pass_at_1"] == 0.5
    assert graded["decontamination"]["exact_matches"] == 1
    assert graded["decontamination"]["excluded_tasks"] == sorted(flagged)
    kept = [row for row in replies if row["task_id"] not in flagged]
    expected = sum(1 for row in kept if row["passed"]) / len(kept) if kept else None
    assert graded["pass_at_1_decontaminated"] == expected
    assert graded["decontamination"]["is_the_honest_number"] is False

    clean = [{"id": "row-1", "prompt": "Compute the mean of a ragged reward batch without numpy."}]
    assert overlapping_task_ids(clean, tasks) == set()
    graded_clean = summarise(receipt, replies, meta={}, tasks=tasks, train_rows=clean)
    assert graded_clean["pass_at_1_decontaminated"] == graded_clean["pass_at_1"] == 0.5
    assert graded_clean["decontamination"]["is_the_honest_number"] is True


def test_a_stored_run_regrades_to_the_same_number_and_the_full_token_spread(tmp_path: Path):
    """The replies are the record: re-grading them is a pure function, and it costs no GPU."""
    tasks = load_tasks()[:4]
    client = _fixture_client(tasks, load_reference_solutions())
    replies, receipt = run_bank(tasks, client, model=SERVED_MODEL_NAME, seeds=(42,), label="fixture")
    live = summarise(receipt, replies, meta={"served_model": SERVED_MODEL_NAME}, tasks=tasks)

    again = regrade(replies, tasks=tasks, meta={"served_model": SERVED_MODEL_NAME})
    assert again["pass_at_1"] == live["pass_at_1"] == 0.5
    assert again["reason_histogram"] == live["reason_histogram"]
    assert again["completion_tokens"] == live["completion_tokens"]
    assert again["summary"]["mode"] == "regraded"
    assert again["meta"]["served_model"] == SERVED_MODEL_NAME

    # A reply naming a task the bank does not hold is refused rather than silently skipped.
    with pytest.raises(ValueError, match="tasks the bank does not hold"):
        regrade([{**replies[0], "task_id": "ft-gpt-oss/not-in-the-bank"}], tasks=tasks, meta={})


def test_the_window_check_refuses_a_shortened_server():
    """A server that reports another window stops the run instead of the model."""
    check_window({"id": SERVED_MODEL_NAME, "max_model_len": CONTEXT_WINDOW}, context_window=CONTEXT_WINDOW)
    with pytest.raises(RuntimeError, match="server window is 8192"):
        check_window({"id": SERVED_MODEL_NAME, "max_model_len": 8192}, context_window=CONTEXT_WINDOW)
    # A server that omits the field is not refused: the flag is what it was launched with.
    check_window({"id": SERVED_MODEL_NAME}, context_window=CONTEXT_WINDOW)


def test_an_adapter_the_server_does_not_list_is_a_named_stop(monkeypatch: pytest.MonkeyPatch):
    """An adapter-name mismatch fails here, before fifty tasks are scored against the base."""
    monkeypatch.setattr(
        eval_generate,
        "get_models",
        lambda base_url, timeout_s=30: {"data": [{"id": SERVED_MODEL_NAME, "max_model_len": CONTEXT_WINDOW}]},
    )
    assert wait_until_ready("http://127.0.0.1:8000/v1", timeout_s=30)["id"] == SERVED_MODEL_NAME
    with pytest.raises(TimeoutError, match="missing"):
        wait_until_ready("http://127.0.0.1:8000/v1", timeout_s=0.2, poll_s=0.01, require_models=("stage1",))

    monkeypatch.setattr(
        eval_generate,
        "get_models",
        lambda base_url, timeout_s=30: {
            "data": [
                {"id": SERVED_MODEL_NAME, "max_model_len": CONTEXT_WINDOW},
                {"id": "stage1", "max_model_len": CONTEXT_WINDOW},
            ]
        },
    )
    wait_until_ready("http://127.0.0.1:8000/v1", timeout_s=30, require_models=("stage1",))


def test_the_cli_dry_run_prints_the_served_recipe_without_a_gpu(capsys: pytest.CaptureFixture[str]):
    """``--dry-run`` is the $0 check that the argv and the first body are what the run sends."""
    status = eval_generate.main(
        [
            "--serve",
            "--lora-name",
            "stage1",
            "--lora-path",
            "/outputs/checkpoint-14",
            "--out",
            "/tmp/unused",
            "--dry-run",
            "--no-generation-config",
        ]
    )
    assert status == 0
    printed = capsys.readouterr().out
    argv = json.loads(printed.splitlines()[0])
    assert "--enable-lora" in argv and "stage1=/outputs/checkpoint-14" in argv
    body = json.loads("\n".join(printed.splitlines()[1:]))
    assert "max_tokens" not in body
    assert body["model"] == "stage1"
    assert body["chat_template_kwargs"]["reasoning_effort"] == "high"


def _budget_client(calls: list[int]):
    """A stand-in engine that answers with a fenced block and a fixed token count per turn."""

    def client(task: dict[str, Any], seed: int) -> dict[str, Any]:
        calls.append(1)
        return {
            "choices": [
                {"message": {"content": "```python\nprint(1)\n```", "reasoning_content": "x"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 400, "completion_tokens": 1000},
        }

    return client


def test_the_subset_file_names_the_tasks_a_run_covers(tmp_path: Path):
    """A subset is read from the file, in its own order, and an id the bank lacks stops the run."""
    bank = load_tasks()
    path = tmp_path / "subset.json"
    path.write_text(
        json.dumps(
            {
                "selected_key": "sampled_9",
                "sampled_9": [bank[9]["task_id"], bank[4]["task_id"]],
                "sampled_2": [bank[1]["task_id"]],
            }
        ),
        encoding="utf-8",
    )

    key, ids = load_subset(path)
    assert key == "sampled_9"
    assert ids == [bank[9]["task_id"], bank[4]["task_id"]]
    assert load_subset(path, key="sampled_2")[1] == [bank[1]["task_id"]]
    # The order is the file's, not the bank's: two runs of the same subset ask the same order.
    assert [task["task_id"] for task in select_tasks(bank, ids)] == ids

    with pytest.raises(ValueError, match="does not hold"):
        select_tasks(bank, [bank[0]["task_id"], "ft-gpt-oss/no-such-task"])
    with pytest.raises(ValueError, match="no id list"):
        load_subset(path, key="sampled_nothing")


def test_the_spend_stop_skips_a_task_instead_of_grading_it_a_zero():
    """Past the token budget no new turn starts, and what was skipped is named, not scored."""
    tasks = load_tasks()[:4]
    calls: list[int] = []
    budget: dict[str, Any] = {}
    replies, receipt = run_bank(
        tasks,
        _budget_client(calls),
        model="m",
        seeds=(42,),
        workers=1,
        max_total_tokens=1500,
        budget=budget,
    )

    # Two turns fit in 1,500 tokens at 1,000 each; the third starts only if the stop missed.
    assert len(calls) == 2
    assert len(replies) == 2 and len(receipt.results) == 2
    assert budget["completion_tokens_spent"] == 2000
    assert budget["max_total_tokens"] == 1500
    assert budget["stopped_early"] is True
    assert budget["skipped_tasks"] == sorted(task["task_id"] for task in tasks[2:])
    # The denominator is what was attempted, so a skipped task cannot pass or fail.
    assert summarise(receipt, replies, meta={"budget": budget}, tasks=tasks)["summary"]["runs"] == 2


def test_a_run_with_no_budget_stop_attempts_every_task():
    """Without a budget the same bank is four turns, and nothing is reported as skipped."""
    tasks = load_tasks()[:4]
    budget: dict[str, Any] = {}
    replies, receipt = run_bank(
        tasks, _budget_client([]), model="m", seeds=(42,), max_total_tokens=None, budget=budget
    )
    assert len(replies) == 4
    assert budget == {
        "max_total_tokens": None,
        "completion_tokens_spent": 4000,
        "stopped_early": False,
        "skipped_tasks": [],
    }


def test_the_fenced_block_count_reads_the_reply_not_the_grade():
    """Whether a reply holds code at all is counted straight out of text, beside the reasons."""
    tasks = load_tasks()[:3]

    def client(task: dict[str, Any], seed: int) -> dict[str, Any]:
        if task["task_id"] == tasks[0]["task_id"]:
            content, reasoning = "```python\\nprint(1)\\n```", ""
        elif task["task_id"] == tasks[1]["task_id"]:
            content, reasoning = "", "analysis that ends in ```python\\nprint(1)\\n```"
        else:
            content, reasoning = "prose only", "analysis with no code"
        return {
            "choices": [{"message": {"content": content, "reasoning_content": reasoning}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 400, "completion_tokens": 10},
        }

    replies, receipt = run_bank(tasks, client, model="m", seeds=(42,))
    graded = summarise(receipt, replies, meta={}, tasks=tasks)
    assert graded["fenced_block"] == {"replies": 3, "in_answer": 1, "in_any_channel": 2}
    # The count is independent of grading: a fence in the text is not a correct answer, and
    # the fence buried in analysis reaches no answer channel at all.
    assert graded["answered_in_final_channel"] == 2
    assert graded["pass_at_1"] == 0.0


def test_every_reply_reaches_disk_as_it_lands_not_at_the_end(tmp_path: Path):
    """A run the platform kills keeps the replies it already has: they stream, then get rewritten."""
    tasks = load_tasks()[:3]
    streamed: list[dict[str, Any]] = []
    replies, receipt = run_bank(
        tasks,
        _budget_client([]),
        model="m",
        seeds=(42,),
        on_row=lambda row, _result: streamed.append(row),
    )
    assert len(streamed) == 3
    # Rows land in completion order, which is the point: the file grows while the run is going.
    assert sorted(row["task_id"] for row in streamed) == sorted(task["task_id"] for task in tasks)

    for row in streamed:
        stream_row(tmp_path, row)
    lines = (tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    assert sorted(json.loads(line)["task_id"] for line in lines) == sorted(task["task_id"] for task in tasks)
    # The final write replaces the stream rather than duplicating it, and puts the rows back
    # in bank order so two runs of the same replies write the same file.
    write_outputs(tmp_path, replies, summarise(receipt, replies, meta={}, tasks=tasks))
    final = (tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["task_id"] for line in final] == [task["task_id"] for task in tasks]


def test_the_decode_settings_can_come_from_a_checkpoint_the_requests_do_not_name(
    monkeypatch: pytest.MonkeyPatch,
):
    """Under --base-url the model name is a served name; the decode still comes from the checkpoint."""
    asked: list[str] = []

    def fake_load(model: str, *, revision: str | None = None) -> dict[str, Any]:
        asked.append(model)
        return {"top_p": 1.0, "top_k": -1}

    monkeypatch.setattr(eval_generate, "load_generation_config", fake_load)
    status = eval_generate.main(
        [
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "stage1",
            "--generation-config-from",
            eval_generate.DEFAULT_MODEL,
            "--out",
            "/tmp/unused",
            "--dry-run",
        ]
    )
    assert status == 0
    assert asked == [eval_generate.DEFAULT_MODEL]


def test_a_killed_run_regrades_from_the_receipt_it_wrote_first(tmp_path: Path):
    """meta.json is written before the first reply, and a re-grade reuses it as the record."""
    tasks = load_tasks()[:2]
    replies, _receipt = run_bank(tasks, _budget_client([]), model="gpt-oss-20b", seeds=(42,))
    stored = tmp_path / "responses.jsonl"
    for row in replies:
        stream_row(tmp_path, row)
    meta = {"label": "base", "context_window": CONTEXT_WINDOW, "served_model": "gpt-oss-20b"}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    status = eval_generate.main(
        [
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--regrade",
            str(stored),
            "--previous",
            str(tmp_path / "meta.json"),
            "--out",
            str(tmp_path),
            "--no-generation-config",
        ]
    )
    assert status == 0
    payload = json.loads((tmp_path / "graded.json").read_text(encoding="utf-8"))
    assert payload["meta"]["context_window"] == CONTEXT_WINDOW
    assert payload["meta"]["served_model"] == "gpt-oss-20b"
    assert payload["summary"]["runs"] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
