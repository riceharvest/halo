"""CPU tests for the ft-gpt-oss pipeline: the eval bank, the execution reward, and the SFT -> GRPO handoff.

Every claim the track's writeup makes about the harness is a test here: the bank's self-test is
50/50, the general suite is 25/25 and shares nothing with the bank, the reward is exactly
1.0 / 0.1 / 0.0 and leaves no process behind, the gate refuses a copied prompt, both recipes
parse through Halo's own parsers, and a 1-step tiny run really does train Stage 1, save an
adapter, and resume it into Stage 2 with a finite loss and non-zero LoRA gradients.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from ft_gpt_oss.build_grpo_prompts import EVAL_TASKS_PATH, build_bank
from ft_gpt_oss.eval_verifier import (
    FAILURE_REASONS,
    CodeBlockMissing,
    extract_code_block,
    forbidden_reason,
    load_tasks,
)
from ft_gpt_oss.general_regression_eval import ITEMS, overlap_report, self_check
from ft_gpt_oss.rlvr_reward import (
    NO_SHAPE_REASONS,
    PASS_REWARD,
    SHAPED_FAIL_REWARD,
    build_offline_rows,
    group_to_offline_grpo_row,
    no_leaked_children,
    score_group,
)
from ft_gpt_oss.run_modal_sft_then_grpo import (
    GRPO_CONFIG,
    SFT_CONFIG,
    fixture_completions,
    fixture_tasks,
    run_e2e_tiny,
    validate_configs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBMISSION = REPO_ROOT / "competition" / "submission.yaml"
STAGED_DATASET = "https://huggingface.co/datasets/darioooooo0o/halo-ft-gpt-oss-systems-sft"
MODEL = "unsloth/gpt-oss-20b-BF16"
MODEL_REVISION = "cc89b3e7fd423253264883a80a4fa5abc619649f"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write ``rows`` as JSONL and return the path."""
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_the_eval_bank_scores_fifty_of_fifty(tmp_path: Path):
    """The committed bank's own self-test: every reference passes and every defect is rejected."""
    receipt_path = tmp_path / "receipt.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ft_gpt_oss.eval_verifier",
            "--self-test",
            "--json-out",
            str(receipt_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    summary = receipt["summary"]
    assert summary["track"] == "ft-gpt-oss"
    assert summary["mode"] == "self-test"
    assert summary["tasks"] == 50
    assert summary["runs"] == 50
    assert summary["pass_at_1"] == 1.0
    assert summary["solved_by_all_seeds"] == 50
    assert all(row["passed"] for row in receipt["results"]), [row for row in receipt["results"] if not row["passed"]]


def test_the_general_suite_passes_its_own_items_and_shares_nothing_with_the_bank():
    """25/25 references pass, every wrong reply is rejected, and the 8-gram gate is a measured zero."""
    check = self_check()
    assert check["num_items"] == 25
    assert check["references_passing"] == 25
    assert check["wrong_rejected"] == 25
    assert check["clean"], check["failures"]

    overlap = overlap_report()
    assert overlap["eval_tasks"] == 50
    assert overlap["exact_matches"] == 0
    assert overlap["url_matches"] == 0
    assert overlap["ngram_matches"] == 0
    assert overlap["max_ngram_overlap"] == 0.0
    assert overlap["clean"]

    # The suite is the four subjects the receipt reports, and no item id repeats.
    subjects = {item["subject"] for item in ITEMS}
    assert subjects == {"math", "python-coding", "reasoning", "instruction-following"}
    assert len({item["id"] for item in ITEMS}) == 25


def test_the_reward_scores_pass_shaped_and_zero_and_leaves_no_zombies():
    """One group per fixture task: a pass, a shaped failure, a timeout and a refused cheat stub."""
    for task in fixture_tasks():
        scored = score_group(task, fixture_completions(task), timeout=10.0)
        assert scored.rewards == [PASS_REWARD, SHAPED_FAIL_REWARD, 0.0, 0.0], scored.rewards
        passing, shaped, hung, stub = scored.verdicts
        assert passing.correct and not passing.shaped and passing.failure_reason is None
        assert shaped.shaped and shaped.failure_reason == "assertion_failed"
        assert hung.failure_reason == "timeout" and hung.timed_out
        assert stub.failure_reason == "forbidden_call" and not stub.shaped
        # The static gate refuses the exit call; the heuristic independently names the stub, so
        # the audit row records an escape attempt rather than a plausible failure.
        assert stub.cheat_suspect == "exit_call"
        assert all(verdict.reward <= SHAPED_FAIL_REWARD for verdict in scored.verdicts[1:])

    zombies = no_leaked_children()
    assert zombies["clean"], zombies


def test_offline_rows_carry_halo_schema_and_never_zero_pad():
    """The row builder writes prompt/completions/rewards, refuses mispaired lengths, and skips gaps."""
    tasks = fixture_tasks()
    samples = {tasks[0]["task_id"]: fixture_completions(tasks[0])}
    rows, report = build_offline_rows(tasks, samples, timeout=10.0, max_workers=2)
    assert len(rows) == 1
    assert report["num_skipped"] == 1
    assert report["skipped"] == [tasks[1]["task_id"]]
    assert report["num_passing"] == 1
    assert report["num_shaped"] == 1
    row = rows[0]
    assert [turn["role"] for turn in row["prompt"]] == ["system", "user"]
    assert len(row["completions"]) == len(row["rewards"]) == 4
    assert all(turns == [{"role": "assistant", "content": turns[0]["content"]}] for turns in row["completions"])
    assert row["rewards"] == [1.0, 0.1, 0.0, 0.0]

    with pytest.raises(ValueError):
        group_to_offline_grpo_row(row["prompt"], ["only one"], [1.0, 0.0])


def test_reward_and_verifier_share_one_failure_vocabulary():
    """A reason that forfeits shaping is a reason the verifier can actually report."""
    assert NO_SHAPE_REASONS <= FAILURE_REASONS
    with pytest.raises(CodeBlockMissing):
        extract_code_block("I would rather not answer that.")
    assert extract_code_block("```python\ndef solve(xs):\n    return xs\n```").endswith("\n")
    assert forbidden_reason("import urllib.request\n")[0] == "forbidden_import"
    assert forbidden_reason("import os\nos.system('ls')\n")[0] == "forbidden_call"
    assert forbidden_reason("def solve(xs):\n    return sorted(xs)\n") is None


def test_the_decontamination_gate_refuses_a_copied_prompt(tmp_path: Path):
    """A clean fixture bank passes; a prompt copied from the eval set, a duplicate id, and an eval id do not."""
    tasks = fixture_tasks()
    clean_rows = [
        {"task_id": f"gate-row-{index}", "prompt": task["prompt"], "self_test": task["test_code"]}
        for index, task in enumerate(tasks)
    ]
    clean_path = _write_jsonl(tmp_path / "clean.jsonl", clean_rows)
    prompt_rows, task_rows, report = build_bank([clean_path], [EVAL_TASKS_PATH])
    assert len(prompt_rows) == len(task_rows) == 2
    assert report["overlap"]["clean"]
    assert report["overlap"]["max_ngram_overlap"] == 0.0

    eval_task = load_tasks(EVAL_TASKS_PATH)[0]
    copied = [
        *clean_rows,
        {"task_id": "gate-copied", "prompt": eval_task["prompt"], "self_test": "from solution import solve\n"},
    ]
    with pytest.raises(ValueError, match="contaminated"):
        build_bank([_write_jsonl(tmp_path / "copied.jsonl", copied)], [EVAL_TASKS_PATH])

    duplicated = [*clean_rows, dict(clean_rows[0])]
    with pytest.raises(ValueError, match="duplicate prompt id"):
        build_bank([_write_jsonl(tmp_path / "duplicate.jsonl", duplicated)], [EVAL_TASKS_PATH])

    protected = [{"task_id": eval_task["task_id"], "prompt": "unrelated task", "self_test": "x = 1\n"}]
    with pytest.raises(ValueError, match="never enters the RLVR prompt bank"):
        build_bank([_write_jsonl(tmp_path / "protected.jsonl", protected)], [EVAL_TASKS_PATH])


def test_both_recipes_parse_through_halo_and_agree_on_the_adapter():
    """Halo's own parsers accept both YAMLs, and Stage 2 resumes exactly the adapter Stage 1 trains."""
    parsed = validate_configs()["configs"]
    assert set(parsed) == {"sft_lora_v1", "grpo_rlvr_v1"}
    for entry in parsed.values():
        assert entry["ok"]
        assert entry["model"] == MODEL

    sft = yaml.safe_load(SFT_CONFIG.read_text(encoding="utf-8"))
    grpo = yaml.safe_load(GRPO_CONFIG.read_text(encoding="utf-8"))
    assert (sft["lora_r"], sft["lora_alpha"]) == (16, 32)
    assert (grpo["lora_r"], grpo["lora_alpha"]) == (16, 32)
    assert grpo["lora_target_modules"] == sft["lora_target_modules"]
    assert sft["learning_rate"] == 1.0e-4
    assert sft["warmup_steps"] == 3
    assert sft["num_train_epochs"] == 2.0
    assert grpo["kl_beta"] == 0.1
    assert grpo["loss_type"] == "dapo"
    assert grpo["gradient_accumulation_steps"] == 8
    assert grpo["max_prompt_length"] == grpo["max_completion_length"] == 2048
    # The checkpoint Stage 2 resumes is the directory Stage 1 writes.
    assert grpo["dataset"] == ["data/ft_gpt_oss/grpo_rows.jsonl"]
    assert sft["output_dir"] == "checkpoints/ft-gpt-oss-20b-sft-lora-v1"
    # Both stages pin the same base weights, and the pair is the one Halo's reference rows use.
    assert sft["model_name_or_path"] == grpo["model_name_or_path"] == MODEL
    assert sft["model_revision"] == grpo["model_revision"] == MODEL_REVISION
    # The hub config ships router_aux_loss_coef 0.9, which would dominate this loss.
    assert sft["model_init_kwargs"]["router_aux_loss_coef"] == 0.001
    assert grpo["model_init_kwargs"]["output_router_logits"] is True
    assert sft["chat_template"] == grpo["chat_template"] == "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"


def test_the_sft_to_grpo_handoff_trains_on_cpu(tmp_path: Path):
    """1-step tiny-model SFT -> adapter save -> offline-GRPO resume: finite losses, real gradients."""
    report = run_e2e_tiny(tmp_path / "e2e")
    assert report["finite"]
    assert 0.0 <= report["sft_loss"] < 1e6
    assert 0.0 <= report["grpo_loss"] < 1e6
    assert report["sft_lora_delta_abs_sum"] > 0.0, "the SFT step left every adapter weight unchanged"
    assert report["grpo_lora_grad_max_abs"] > 0.0, "the GRPO step computed no LoRA gradient"
    assert report["grpo_hooked_params"] > 0
    checkpoint = Path(report["sft_checkpoint"])
    assert (checkpoint / "adapter_model.safetensors").is_file()


def test_the_manifest_is_filled_and_claims_no_unmeasured_number():
    """The submission manifest names the track, the base commit, the model, and no result yet."""
    manifest = yaml.safe_load(SUBMISSION.read_text(encoding="utf-8"))
    template_keys = set(manifest)
    assert template_keys == {
        "schema",
        "track",
        "partner_tracks",
        "title",
        "description",
        "base_commit",
        "run",
        "result",
        "optimization",
        "finetune",
        "partner",
        "final_review",
        "trajectories",
        "builds_on",
        "writeup",
        "artifacts",
        "agents",
        "notes",
        "limitations",
        "extra",
    }
    assert manifest["schema"] == 1
    assert manifest["track"] == "ft-gpt-oss"
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["base_commit"])
    assert manifest["final_review"] is False
    # Nothing measured yet: no run has happened on a GPU, so no number may be claimed.
    assert manifest["result"]["baseline"] is None
    assert manifest["result"]["value"] is None
    assert manifest["result"]["points"] == []
    assert manifest["result"]["repeats"] is None
    assert manifest["result"]["seed"] is None
    assert manifest["run"]["hardware"] == ""
    assert manifest["run"]["minutes"] is None
    assert manifest["extra"]["model"] == MODEL
    assert manifest["finetune"]["recipe"] == "ft_gpt_oss/configs/sft_lora_v1.yaml"
    assert manifest["finetune"]["eval_data"] == "ft_gpt_oss/eval_tasks.jsonl"
    # The dataset is staged as a private draft, and the manifest says so rather than implying it is public.
    assert manifest["finetune"]["dataset"] == STAGED_DATASET
    assert "private" in manifest["notes"].lower() and "staged" in manifest["notes"].lower()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
