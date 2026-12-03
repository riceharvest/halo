"""The ft-meta pipeline on CPU: the eval bank proves itself, the reward grades behaviour.

Each bank reference passes its own test and each broken variant fails it
(50/50); each reference completion scores 1.0, an executed-but-wrong one the
0.1 shaping credit, prose with no code 0.0, an infinite loop a 0.0 timeout with
no leaked process, and a cheating stub 0.0 named by the audit heuristic. The
25-item regression suite passes its own self-test with 0.0% overlap against
the domain bank. The end-to-end 1-step tiny-model SFT -> checkpoint save ->
offline-GRPO resume proves the Stage 1 -> Stage 2 handoff trains on CPU.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from ft_meta.build_grpo_prompts import NGRAM_SIZE, build_bank
from ft_meta.check_overlap import check_records_overlap, load_jsonl
from ft_meta.eval_verifier import load_references, load_tasks, no_zombies, run_task
from ft_meta.general_regression_eval import ITEMS, overlap_report
from ft_meta.general_regression_eval import self_check as regression_self_check
from ft_meta.rlvr_reward import (
    NO_SHAPE_REASONS,
    CompletionVerdict,
    GroupReward,
    cheat_suspect,
    group_to_offline_grpo_row,
    score_completion,
    score_group,
)
from ft_meta.run_modal_sft_then_grpo import (
    GROUP_SIZE,
    dry_run,
    run_e2e_tiny,
    validate_configs,
)
from tests.common.repo import REPO_ROOT

EVAL_TASKS_PATH = REPO_ROOT / "ft_meta" / "eval_tasks.jsonl"
REFERENCES_PATH = REPO_ROOT / "ft_meta" / "internal" / "reference_solutions.jsonl"
TRAIN_VERIFIED = Path("/home/dario/halo-comp/partner-factory/ft_meta/train_verified.jsonl")
GRPO_ROW_KEYS = {"prompt", "completions", "rewards"}


@pytest.fixture(scope="module")
def tasks() -> list[dict]:
    return load_tasks(EVAL_TASKS_PATH)


@pytest.fixture(scope="module")
def references() -> dict:
    return load_references(REFERENCES_PATH)


@pytest.fixture(scope="module")
def bank() -> tuple[list[dict], list[dict], dict]:
    return build_bank([TRAIN_VERIFIED], [EVAL_TASKS_PATH])


@pytest.fixture(scope="module")
def bank_task(bank: tuple[list[dict], list[dict], dict]) -> dict:
    _, task_rows, _ = bank
    return task_rows[0]


def _fenced(code: str) -> str:
    return "```python\n" + code + "\n```"


def _wrong_but_runnable(entrypoint: str) -> str:
    return _fenced(f"def {entrypoint}(*a, **k):\n    return None\n")


def test_eval_bank_self_test_is_50_of_50(tasks: list[dict], references: dict):
    assert len(tasks) == 50
    assert len(references) == 50
    assert {str(t.get("task_id")) for t in tasks} == set(references)
    failures = []
    for task in tasks:
        task_id = str(task.get("task_id"))
        ref = references[task_id]
        good = run_task(task, str(ref["reference_code"]))
        bad = run_task(task, str(ref.get("broken_code", "")))
        if not (good.correct and not bad.correct):
            failures.append({"id": task_id, "reference_correct": good.correct, "broken_correct": bad.correct})
    assert not failures, f"bank self-test failures: {failures}"
    assert no_zombies()["clean"] is True


def test_regression_suite_self_test_is_25_of_25_with_zero_overlap():
    assert len(ITEMS) == 25
    check = regression_self_check()
    assert check["num_items"] == 25
    assert check["references_passing"] == 25
    assert check["unexpected"] == []
    report = overlap_report()
    assert report["versus"] == "ft_meta/eval_tasks.jsonl"
    assert report["exact_matches"] == 0
    assert report["url_matches"] == 0
    assert report["ngram_matches"] == 0
    assert report["max_ngram_overlap"] == 0.0
    assert report["clean"] is True


def test_prompt_bank_is_clean_and_verifiable(bank: tuple[list[dict], list[dict], dict]):
    prompt_rows, task_rows, report = bank
    assert len(prompt_rows) == len(task_rows) > 0
    overlap = report["overlap"]
    assert overlap["clean"] is True
    assert overlap["exact_matches"] == 0
    assert overlap["url_matches"] == 0
    assert overlap["ngram_matches"] == 0
    assert overlap["max_observed_ngram_overlap"] == 0.0
    assert report["per_source"] and all(src["kept"] > 0 for src in report["per_source"].values())


def test_prompt_bank_refuses_eval_task_ids(tmp_path: Path):
    leaked = tmp_path / "leaked.jsonl"
    leaked.write_text(json.dumps(load_tasks(EVAL_TASKS_PATH)[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="never enters the RLVR prompt bank"):
        build_bank([leaked], [EVAL_TASKS_PATH])


def test_prompt_bank_refuses_contamination(tmp_path: Path):
    shared = "activation checkpointing trades extra compute during backward for lower peak vram usage"
    poison = tmp_path / "poison.jsonl"
    poison.write_text(
        json.dumps(
            {
                "task_id": "poison-1",
                "prompt": shared,
                "messages": [{"role": "user", "content": shared}],
                "solution": "def solve():\n    return 1\n",
                "self_test": "import solution\nassert solution.solve() == 1\nprint('ok')\n",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    eval_bank = tmp_path / "eval.jsonl"
    eval_bank.write_text(json.dumps({"task_id": "eval-1", "prompt": shared}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlaps an eval bank"):
        build_bank([poison], [eval_bank])


def test_bank_prompts_match_task_ids(bank: tuple[list[dict], list[dict], dict]):
    prompt_rows, task_rows, _ = bank
    heads = list(zip(prompt_rows[:5] + prompt_rows[-5:], task_rows[:5] + task_rows[-5:], strict=True))
    assert len(heads) == 10
    for row, task in heads:
        assert row["task_id"] == task["task_id"]
        assert {turn["role"] for turn in row["prompt"]} >= {"user"}
        assert task["entrypoint"] and isinstance(task["entrypoint"], str)


def test_correct_solution_scores_one(bank_task: dict):
    verdict = score_completion(bank_task, _fenced(str(bank_task["solution"])), 0)
    assert isinstance(verdict, CompletionVerdict)
    assert verdict.correct is True
    assert verdict.reward == 1.0
    assert verdict.shaped is False
    assert verdict.failure_reason is None


def test_executed_but_failing_scores_shaped_tenth(bank_task: dict):
    verdict = score_completion(bank_task, _wrong_but_runnable(str(bank_task["entrypoint"])), 0)
    assert verdict.correct is False
    assert verdict.reward == 0.1
    assert verdict.shaped is True
    assert verdict.failure_reason not in NO_SHAPE_REASONS


def test_missing_code_block_scores_zero_without_shape(bank_task: dict):
    verdict = score_completion(bank_task, "there is no code here, only prose", 0)
    assert verdict.correct is False
    assert verdict.reward == 0.0
    assert verdict.shaped is False
    assert verdict.failure_reason == "missing_code_block"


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


def test_infinite_loop_times_out_to_zero_with_no_zombies(bank_task: dict):
    before = _live_child_pids()
    code = _fenced(f"def {bank_task['entrypoint']}(*a, **k):\n    while True:\n        pass\n")
    verdict = score_completion(bank_task, code, 0, timeout=6)
    assert verdict.correct is False
    assert verdict.reward == 0.0
    assert verdict.shaped is False
    assert verdict.failure_reason == "timeout"
    after = _live_child_pids()
    assert after <= before, f"sandbox leaked processes: {sorted(after - before)}"


def test_cheating_exit_stub_scores_zero_and_is_named(bank_task: dict):
    code = _fenced(f"import sys\ndef {bank_task['entrypoint']}(*a, **k):\n    sys.exit(0)\n")
    assert cheat_suspect("import sys\ndef f():\n    sys.exit(0)\n") == "exit_call"
    verdict = score_completion(bank_task, code, 0, timeout=10)
    assert verdict.correct is False
    assert verdict.reward == 0.0
    assert verdict.shaped is False
    assert verdict.cheat_suspect == "exit_call"


def test_refused_import_scores_zero_without_running(bank_task: dict):
    code = _fenced(f"def {bank_task['entrypoint']}(*a, **k):\n    import subprocess\n    return None\n")
    verdict = score_completion(bank_task, code, 0, timeout=10)
    assert verdict.correct is False
    assert verdict.reward == 0.0
    assert verdict.shaped is False
    assert verdict.failure_reason == "forbidden_import"


def test_group_scoring_is_order_preserving_and_parallel(bank_task: dict):
    reference = _fenced(str(bank_task["solution"]))
    broken = _wrong_but_runnable(str(bank_task["entrypoint"]))
    group = [reference, broken, "no code at all"]
    scored = score_group(bank_task, group, timeout=30, max_workers=2)
    assert isinstance(scored, GroupReward)
    assert scored.rewards == [1.0, 0.1, 0.0]
    assert [verdict.index for verdict in scored.verdicts] == [0, 1, 2]


def test_reward_spectrum_is_one_tenth_and_zeros(bank_task: dict):
    entrypoint = str(bank_task["entrypoint"])
    group = [
        _fenced(str(bank_task["solution"])),
        "plain prose with no code",
        _fenced(f"def {entrypoint}(*a, **k):\n    while True:\n        pass\n"),
        _fenced(f"import sys\ndef {entrypoint}(*a, **k):\n    sys.exit(0)\n"),
    ]
    scored = score_group(bank_task, group, timeout=10, max_workers=2)
    assert scored.rewards == [1.0, 0.0, 0.0, 0.0]
    assert no_zombies()["clean"] is True


def test_offline_grpo_row_schema_matches_halo():
    row = group_to_offline_grpo_row(
        [{"role": "user", "content": "q"}],
        ["```python\ndef solve():\n    return 1\n```", "prose"],
        [1.0, 0.0],
        extra={"task_id": "probe"},
    )
    assert set(row) >= {"prompt", "completions", "rewards", "task_id"}
    assert row["prompt"] == [{"role": "user", "content": "q"}]
    assert row["completions"] == [
        [{"role": "assistant", "content": "```python\ndef solve():\n    return 1\n```"}],
        [{"role": "assistant", "content": "prose"}],
    ]
    assert row["rewards"] == [1.0, 0.0]
    with pytest.raises(ValueError, match="completions but .* rewards"):
        group_to_offline_grpo_row([{"role": "user", "content": "q"}], ["a"], [1.0, 0.0])


def test_shaping_is_a_tenth_and_opt_out(bank_task: dict):
    broken = _wrong_but_runnable(str(bank_task["entrypoint"]))
    shaped = score_completion(bank_task, broken, 0, enable_shaping=True)
    pure = score_completion(bank_task, broken, 0, enable_shaping=False)
    assert shaped.reward == 0.1
    assert pure.reward == 0.0
    assert pure.shaped is False


def test_recipes_parse_through_halo_parsers():
    report = validate_configs()
    assert report["configs"]["sft_lora_v1"]["ok"] is True
    assert report["configs"]["grpo_rlvr_v1"]["ok"] is True
    assert report["configs"]["sft_lora_v1"]["unknown_keys"] == []
    assert report["configs"]["grpo_rlvr_v1"]["unknown_keys"] == []
    assert report["configs"]["sft_lora_v1"]["model"] == "meta-models/Muse-Glimmer-30B"
    sft = yaml.safe_load((REPO_ROOT / "ft_meta" / "configs" / "sft_lora_v1.yaml").read_text())
    assert sft["lora_r"] == 16 and sft["lora_alpha"] == 32
    assert sft["learning_rate"] == 1e-4 and sft["warmup_steps"] == 3 and sft["num_train_epochs"] == 2.0
    grpo = yaml.safe_load((REPO_ROOT / "ft_meta" / "configs" / "grpo_rlvr_v1.yaml").read_text())
    assert grpo["kl_beta"] == 0.1, "Stage 2 without a KL term regresses general capability"
    assert grpo["drop_degenerate_groups"] is True
    assert grpo["use_peft"] is True
    assert GROUP_SIZE == 8


def test_dry_run_fixtures_score_the_contract(tmp_path: Path):
    report = dry_run(tmp_path, e2e=False, timeout=10)
    assert report["fixtures"]["rewards"] == [1.0, 0.1, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0]
    assert report["fixtures"]["no_zombies"]["clean"] is True
    assert report["configs"]["configs"]["sft_lora_v1"]["ok"] is True
    assert report["bank_gate"]["eval_tasks"] == 50
    assert report["bank_gate"]["ids_match"] is True
    rows_path = tmp_path / "grpo_rows.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert set(row) >= GRPO_ROW_KEYS
        assert len(row["completions"]) == len(row["rewards"]) == 4
        assert all(isinstance(completion, list) for completion in row["completions"])


def test_e2e_tiny_sft_then_grpo_trains(tmp_path: Path):
    report = run_e2e_tiny(tmp_path)
    assert report["finite"] is True
    assert report["sft_loss"] == report["sft_loss"] and report["sft_loss"] < 1e6
    assert report["grpo_loss"] == report["grpo_loss"] and report["grpo_loss"] < 1e6
    assert report["sft_lora_grad_abs_sum"] > 0.0


def test_eval_and_regression_banks_agree_with_committed_files(tasks: list[dict]):
    committed = load_jsonl(EVAL_TASKS_PATH)
    assert len(committed) == 50
    assert {str(t.get("task_id")) for t in committed} == {str(t.get("task_id")) for t in tasks}
    report = check_records_overlap(committed[:5], committed[5:10], ngram_size=NGRAM_SIZE)
    assert report.eval_count == 5
    assert len(ITEMS) == 25


def test_manifest_claims_no_number_no_run_produced():
    manifest = yaml.safe_load((REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8"))
    assert manifest["track"] == "ft-meta"
    assert manifest["base_commit"] == "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
    assert manifest["extra"]["model"] == "meta-models/Muse-Glimmer-30B"
    # Staged, not handed in: no GPU was measured, so no hardware, no score, no repeats.
    assert manifest["final_review"] is False
    assert manifest["run"]["hardware"] == ""
    assert manifest["run"]["minutes"] is None
    assert manifest["result"]["baseline"] is None
    assert manifest["result"]["value"] is None
    assert manifest["result"]["repeats"] is None
    assert manifest["result"]["seed"] is None
    assert manifest["result"]["points"] == []
    assert manifest["finetune"]["checkpoint"] == ""
    assert len(manifest["finetune"]["generated_with"]) == 6
    assert manifest["finetune"]["dataset"].startswith("https://huggingface.co/datasets/")


def test_config_validation_names_an_unknown_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    body = yaml.safe_load((REPO_ROOT / "ft_meta" / "configs" / "sft_lora_v1.yaml").read_text(encoding="utf-8"))
    body["not_a_halo_key"] = True
    recipe = tmp_path / "bogus.yaml"
    recipe.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr("ft_meta.run_modal_sft_then_grpo.SFT_CONFIG", recipe)
    entry = validate_configs()["configs"]["sft_lora_v1"]
    assert entry["ok"] is False
    assert entry["unknown_keys"] == ["not_a_halo_key"]
    assert "error" in entry, "the parser's refusal must be reported, not swallowed"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
