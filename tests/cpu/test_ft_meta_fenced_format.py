"""The ft-meta format fix and the generation harness, proved on CPU for $0.

Two mechanical defects sat between a Stage-1 adapter and a number on night 3, and neither was a model
result: the training turns carried no code fence, so the verifier could only answer
``missing_code_block``, and the family's chat template emits the assistant's `` to=<recipient>`` header
as content, so an answer began `` to=userimport torch``. These tests hold the fix for both:

* the build in :mod:`ft_meta.build_fenced_dataset` fences each row's own ``solution``, leaves every
  other field byte-identical, and is idempotent;
* a fenced turn extracts through the unmodified verifier, and the unfenced one does not;
* :mod:`ft_meta.eval_generate` sends no ``max_tokens``, reads the sampler from the model, strips exactly
  one leading recipient header, and grades through ``grade_response`` with a fake transport.

The real 420-row bank and the 50-task eval bank are checked when they are on this machine, since a
competition checkout is where they live; the fixture path runs everywhere.
"""

from __future__ import annotations

import ast
import json
from itertools import count
from pathlib import Path

import pytest

from ft_meta.build_fenced_dataset import (
    FENCE_CLOSE,
    FENCE_OPEN,
    SYSTEM_DIRECTIVE,
    diff_summary,
    fence_code,
    fence_row,
    fence_rows,
    verify,
)
from ft_meta.eval_generate import (
    DEFAULT_CONTEXT,
    SYSTEM_PROMPT,
    Answer,
    DecodeSettings,
    GenerationError,
    answer_one,
    build_messages,
    generate_all,
    grade_all,
    serve_command,
    strip_recipient_header,
    summarise,
    write_outputs,
)
from ft_meta.eval_verifier import CodeBlockMissing, extract_code_block, grade_response

PARTNER_BANK = Path("/home/dario/halo-comp/partner-factory/ft_meta/train_verified.jsonl")
PARTNER_FENCED = Path("/home/dario/halo-comp/partner-factory/ft_meta/train_verified_fenced.jsonl")

SOLUTION = """import torch


def scale_by_mean(values: torch.Tensor) -> torch.Tensor:
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a torch.Tensor")
    mean = values.to(torch.float32).mean()
    return values * mean
"""
PROSE = "The reduction accumulates in float32 so a float16 input cannot overflow before the mean."
#: Module-level asserts, the shape the real bank uses: `run_task` runs this file as a script, so a
#: fixture that wrapped its checks in a `main()` would pass for a wrong answer, as a first draft did.
TEST_CODE = """import torch
import solution

got = solution.scale_by_mean(torch.tensor([1.0, 3.0]))
assert torch.allclose(got, torch.tensor([2.0, 6.0])), got
"""


def _row(task_id: str = "ft-meta/fixture/0001") -> dict:
    """A training row shaped like the factory's: system, user, an unfenced solution plus prose."""
    return {
        "track": "ft-meta",
        "domain": "pytorch",
        "source": {"provider": "fixture", "model": "fixture"},
        "task_id": task_id,
        "prompt": "Implement `scale_by_mean`.",
        "messages": [
            {"role": "system", "content": "You are a senior systems engineer.\n\nTrack: ft-meta."},
            {"role": "user", "content": "Implement `scale_by_mean`."},
            {"role": "assistant", "content": SOLUTION + "\n" + PROSE + "\n"},
        ],
        "completion": SOLUTION + "\n" + PROSE + "\n",
        "solution": SOLUTION,
        "self_test": TEST_CODE,
        "execution": {"passed": True},
        "tokens": {"completion": 120},
        "cost_usd": 0.0,
        "latency_ms": 1.0,
        "judge": {"winner": "A"},
        "candidates": [],
        "white_circle": {"clean": True},
    }


def _task(task_id: str = "ft-meta/fixture/0001") -> dict:
    """An eval task the verifier can execute: torch is present in the interpreter it runs children under."""
    return {
        "task_id": task_id,
        "prompt": "Implement `scale_by_mean`.",
        "entrypoint": "scale_by_mean",
        "starter_code": "",
        "test_code": TEST_CODE,
        "timeout_s": 60,
    }


def _reply(content: str, *, finish_reason: str = "stop", completion_tokens: int = 100, prompt_tokens: int = 50):
    """A fake `chat/completions` reply in the shape the harness reads."""

    def transport(url, payload, headers, timeout):
        return {
            "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        }

    return transport


def test_the_fenced_turn_is_the_rows_own_solution():
    row = _row()
    built = fence_row(row)
    content = built["messages"][-1]["content"]
    assert content.startswith(FENCE_OPEN)
    assert content.endswith(FENCE_CLOSE)
    assert content == fence_code(SOLUTION)
    assert PROSE not in content
    assert extract_code_block(content).rstrip("\n") == SOLUTION.rstrip("\n")


def test_every_other_field_is_byte_identical():
    row = _row()
    built = fence_row(row)
    assert built["solution"] == row["solution"]
    assert built["self_test"] == row["self_test"]
    assert built["prompt"] == row["prompt"]
    assert built["execution"] == row["execution"]
    assert built["judge"] == row["judge"]
    assert built["messages"][1] == row["messages"][1]
    assert built["completion"] == built["messages"][-1]["content"]


def test_the_system_turn_keeps_its_own_text_and_gains_the_directive():
    row = _row()
    built = fence_row(row)
    system = built["messages"][0]["content"]
    assert system.startswith(row["messages"][0]["content"])
    assert system.endswith(SYSTEM_DIRECTIVE)
    assert SYSTEM_DIRECTIVE in SYSTEM_PROMPT


def test_the_build_is_idempotent():
    once = fence_row(_row())
    twice = fence_row(once)
    assert twice == once
    assert twice["messages"][0]["content"].count(SYSTEM_DIRECTIVE) == 1
    assert twice["messages"][-1]["content"].count(FENCE_CLOSE) == 2


def test_a_row_whose_solution_is_not_its_code_is_refused():
    row = _row()
    row["solution"] = "print('some other code')\n"
    with pytest.raises(ValueError, match="not a prefix"):
        fence_row(row)


def test_a_whole_content_wrap_would_not_parse():
    """The reason the body is the `solution` field: the prose keeps a naive wrap out of `ast.parse`."""
    row = _row()
    with pytest.raises(SyntaxError):
        ast.parse(row["messages"][-1]["content"])
    ast.parse(extract_code_block(fence_row(row)["messages"][-1]["content"]))


def test_verify_and_diff_report_the_two_intended_edits():
    source = [_row("a"), _row("b")]
    built = fence_rows(source)
    report = verify(source, built)
    assert report["rows"] == 2
    assert report["fenced_blocks_ast_clean"] == 2
    assert set(report["fields_rewritten"]) == {"completion", "messages[-1].content", "messages[0].content"}
    assert "solution" in report["fields_byte_identical"]
    diff = diff_summary(source, built)
    assert set(diff["changed_fields"]) == {"messages", "completion"}
    assert "solution" in diff["unchanged_fields"]


def test_verify_refuses_a_row_that_went_back_to_unfenced():
    source = [_row()]
    built = fence_rows(source)
    built[0]["messages"][-1]["content"] = source[0]["messages"][-1]["content"]
    with pytest.raises(ValueError, match="verification failures"):
        verify(source, built)


def test_the_real_bank_fences_and_extracts_420_of_420():
    if not (PARTNER_BANK.exists() and PARTNER_FENCED.exists()):
        pytest.skip("the factory's 420-row bank is not on this machine")
    source = [json.loads(line) for line in PARTNER_BANK.open(encoding="utf-8")]
    built = [json.loads(line) for line in PARTNER_FENCED.open(encoding="utf-8")]
    assert len(source) == len(built) == 420
    report = verify(source, built)
    assert report["fenced_blocks_ast_clean"] == 420
    assert report["sha256"] == "d7adfac0d143de954b04ee01f0db855f922bca6bafb9c0b990e36ccf1fa21923"
    extracted = 0
    for row in built:
        extract_code_block(row["messages"][-1]["content"])
        extracted += 1
    assert extracted == 420
    # The harness renders this constant as the system turn, so training and evaluation must agree on it.
    assert {row["messages"][0]["content"] for row in built} == {SYSTEM_PROMPT}


def test_the_unfenced_bank_is_what_the_verifier_cannot_read():
    if not PARTNER_BANK.exists():
        pytest.skip("the factory's 420-row bank is not on this machine")
    source = [json.loads(line) for line in PARTNER_BANK.open(encoding="utf-8")]
    missing = 0
    for row in source:
        with pytest.raises(CodeBlockMissing):
            extract_code_block(row["messages"][-1]["content"])
        missing += 1
    assert missing == 420


def test_an_unfenced_answer_is_graded_missing_rather_than_wrong():
    verdict = grade_response(_task(), " to=user" + SOLUTION)
    assert verdict.correct is False
    assert verdict.failure_reason == "missing_code_block"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (" to=userimport torch", "import torch"),
        (" to=selfthinking first", "thinking first"),
        (" to=math.add(1)", "(1)"),
        ("\n  to=userimport torch", "import torch"),
        ("import torch", "import torch"),
        ("import torch  # to=user is a header, not content", "import torch  # to=user is a header, not content"),
        ("to=a tool, not a header", "to=a tool, not a header"),
    ],
)
def test_only_a_leading_recipient_header_is_stripped(content, expected):
    assert strip_recipient_header(content) == expected


def test_the_sent_prompt_is_the_sft_system_turn_plus_the_task():
    messages = build_messages(_task())
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["content"] == "Implement `scale_by_mean`."


def test_a_request_carries_the_models_sampler_and_no_output_cap():
    seen: dict = {}

    def transport(url, payload, headers, timeout):
        seen.update(payload)
        seen["url"] = url
        return {"choices": [{"message": {"content": " to=userimport torch"}, "finish_reason": "stop"}], "usage": {}}

    decode = DecodeSettings(temperature=1.0, top_p=0.95, top_k=64)
    answer = answer_one(
        _task(), base_url="http://127.0.0.1:8000/v1", model="stage1", decode=decode, transport=transport
    )
    assert "max_tokens" not in seen
    assert "max_completion_tokens" not in seen
    assert seen["temperature"] == 1.0
    assert seen["top_p"] == 0.95
    assert seen["top_k"] == 64
    assert seen["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert seen["url"].endswith("/chat/completions")
    assert answer.content == "import torch"
    assert answer.raw_len == len(" to=userimport torch")


def test_decode_settings_come_from_the_models_generation_config():
    decode = DecodeSettings.from_generation_config({"temperature": 1.0, "top_p": 0.95, "top_k": 64})
    assert decode.as_payload() == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    assert DecodeSettings.from_generation_config({}).as_payload() == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}


def test_the_serve_command_pins_the_context_and_the_parsers_without_an_output_cap():
    base = serve_command(model="meta-models/Muse-Glimmer-30B", revision="abc", port=8000)
    assert f"--max-model-len {DEFAULT_CONTEXT}" in base
    assert "--max-tokens" not in base
    assert "--reasoning-parser muse_glimmer" in base
    assert "--chat-template" in base
    assert "--enable-lora" not in base
    adapter = serve_command(
        model="meta-models/Muse-Glimmer-30B", revision="abc", port=8000, lora_path="/ckpt-50", served_name="stage1"
    )
    assert "--lora-modules stage1=/ckpt-50" in adapter
    assert "--served-model-name stage1" in adapter


def test_generation_keeps_task_order_and_grading_reads_the_fence():
    tasks = [_task("ft-meta/fixture/a"), _task("ft-meta/fixture/b")]

    def transport(url, payload, headers, timeout):
        prompt = payload["messages"][1]["content"]
        assert prompt == "Implement `scale_by_mean`."
        return {
            "choices": [{"message": {"content": fence_code(SOLUTION)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 90},
        }

    answers = generate_all(
        tasks,
        base_url="http://127.0.0.1:8000/v1",
        model="stage1",
        decode=DecodeSettings(),
        concurrency=2,
        transport=transport,
    )
    assert [answer.task_id for answer in answers] == ["ft-meta/fixture/a", "ft-meta/fixture/b"]
    graded = grade_all(tasks, answers)
    assert [row["correct"] for row in graded] == [True, True]
    report = summarise(answers, graded)
    assert report["passed"] == 2
    assert report["pass_at_1"] == 1.0
    assert report["failure_reasons"] == {}
    assert report["completion_tokens"] == {"min": 90, "median": 90, "max": 90}
    assert report["length_capped"] == 0


def test_a_wrong_answer_fails_with_a_loud_reason_and_a_capped_answer_is_counted():
    tasks = [_task()]
    answers = [
        Answer(
            task_id="ft-meta/fixture/0001",
            content=fence_code("def scale_by_mean(values):\n    return values\n"),
            raw_len=10,
            usage={"completion_tokens": DEFAULT_CONTEXT},
            finish_reason="length",
        )
    ]
    graded = grade_all(tasks, answers)
    assert graded[0]["correct"] is False
    assert graded[0]["failure_reason"] in {"assertion_failed", "runtime_error"}
    report = summarise(answers, graded)
    assert report["pass_at_1"] == 0.0
    assert report["length_capped"] == 1
    assert report["completion_tokens"]["max"] == DEFAULT_CONTEXT


def test_a_request_that_fails_keeps_the_other_answers_and_grades_missing():
    """A wedged draw must cost one answer, not the run: 49 answers and one named empty row."""
    tasks = [_task("ft-meta/fixture/a"), _task("ft-meta/fixture/b")]

    calls = count(1)

    def flaky(url, payload, headers, timeout):
        """The first request never returns; the second answers."""
        if next(calls) == 1:
            raise GenerationError("request exceeded its 900s wall clock")
        return {
            "choices": [{"message": {"content": fence_code(SOLUTION)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
        }

    answers = generate_all(
        tasks,
        base_url="http://127.0.0.1:8000/v1",
        model="stage1",
        decode=DecodeSettings(),
        concurrency=2,
        transport=flaky,
    )
    assert [answer.answered for answer in answers] == [False, True]
    graded = grade_all(tasks, answers)
    assert graded[0]["correct"] is False
    assert graded[0]["failure_reason"] == "missing_code_block"
    assert graded[1]["correct"] is True
    report = summarise(answers, graded)
    assert report["no_answer"] == 1
    assert report["no_answer_ids"] == ["ft-meta/fixture/a"]
    assert report["passed"] == 1


def test_answers_land_in_the_sink_as_they_finish(tmp_path):
    """A killed job keeps every answer it paid for."""
    tasks = [_task("ft-meta/fixture/a"), _task("ft-meta/fixture/b")]
    sink = tmp_path / "responses.jsonl"
    answers = generate_all(
        tasks,
        base_url="http://x/v1",
        model="stage1",
        decode=DecodeSettings(),
        concurrency=1,
        sink=sink,
        transport=_reply(fence_code(SOLUTION)),
    )
    rows = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert [row["task_id"] for row in rows] == [answer.task_id for answer in answers]


def test_the_written_outputs_carry_the_graded_number(tmp_path):
    tasks = [_task()]
    answers = generate_all(
        tasks,
        base_url="http://x/v1",
        model="stage1",
        decode=DecodeSettings(),
        transport=_reply(fence_code(SOLUTION), completion_tokens=120),
    )
    graded = grade_all(tasks, answers)
    responses, graded_path = write_outputs(
        tmp_path, answers, tasks, summarise(answers, graded), {"label": "fixture", "max_tokens": None}
    )
    row = json.loads(responses.read_text(encoding="utf-8").splitlines()[0])
    assert set(row) == {"task_id", "content", "raw_len", "usage", "finish_reason", "error"}
    report = json.loads(graded_path.read_text(encoding="utf-8"))
    assert report["pass_at_1"] == 1.0
    assert report["manifest"]["max_tokens"] is None
    assert report["completion_tokens"]["median"] == 120


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
