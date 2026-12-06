"""Stage 1 SFT -> Stage 2 GRPO/RLVR handoff: the prompt bank, the recipes, the e2e.

The committed eval task set is read-only for this module's sibling
(`ft_inkling/eval_tasks.jsonl` carries behaviour the RLVR bank must never train
on), so every test below builds from embedded fixtures or the public hard-bank
copy outside the checkout — never from the file the decontamination daemon reads.
"""

from __future__ import annotations

import json
import shutil

import pytest
import yaml

from ft_inkling.build_grpo_prompts import NGRAM_SIZE, build_bank
from ft_inkling.eval_verifier import load_tasks
from ft_inkling.run_modal_sft_then_grpo import (
    GROUP_SIZE,
    dry_run,
    run_e2e_tiny,
    validate_configs,
)
from tests.common.repo import REPO_ROOT

GRPO_ROW_KEYS = {"prompt", "completions", "rewards"}


def test_prompt_bank_from_hard_tasks_is_clean_and_verifiable(tmp_path):
    source = REPO_ROOT.parent / "ft-inkling-hard" / "batch_A.jsonl"
    if not source.is_file():
        pytest.skip("ft-inkling-hard/batch_A.jsonl not present beside the checkout")
    # Copy outside the checkout contract: build_bank only reads, never writes back.
    local = tmp_path / "batch_A.jsonl"
    shutil.copy(source, local)
    eval_bank = tmp_path / "eval.jsonl"
    eval_bank.write_text(
        '{"id": "unrelated-eval", "messages": [{"role": "user", "content": "Evaluate purely imaginary widgets with no shared wording whatsoever."}], "metadata": {}}\n',
        encoding="utf-8",
    )
    rows, tasks, report = build_bank([local], [eval_bank])
    assert report["clean"] is True
    assert report["ngram_size"] == NGRAM_SIZE
    assert report["num_verifiable"] == len(rows) == len(tasks) > 0
    assert all(row["verifiable"] is True for row in rows)
    for row, task in zip(rows, tasks, strict=True):
        assert row["id"] == task["id"]
        assert set(row["prompt"][0]) >= {"role", "content"}
    digest = report["bank_digest"]
    assert isinstance(digest, str) and len(digest) == 16


def test_prompt_bank_refuses_eval_task_ids(tmp_path):
    pytest.importorskip("ft_inkling.eval_verifier")

    eval_path = REPO_ROOT / "ft_inkling" / "eval_tasks.jsonl"
    leaked = tmp_path / "leaked.jsonl"
    leaked.write_text(json.dumps(load_tasks(eval_path)[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="never enters the RLVR prompt bank"):
        build_bank([leaked], [eval_path])


def test_prompt_bank_refuses_contamination(tmp_path):
    poison = tmp_path / "poison.jsonl"
    shared = "the quick brown fox jumps over the lazy dog near the river bank daily"
    poison.write_text(
        json.dumps(
            {
                "id": "poison-1",
                "messages": [{"role": "user", "content": shared}],
                "metadata": {
                    "hidden_test": "def check(c, ctx):\n    return {}\n",
                    "reference_code": "def solve():\n    return 1\n",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    eval_bank = tmp_path / "eval.jsonl"
    eval_bank.write_text(
        json.dumps({"id": "eval-1", "messages": [{"role": "user", "content": shared}]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prompt bank contaminated"):
        build_bank([poison], [eval_bank])


def test_recipes_parse_through_halo_parsers():
    report = validate_configs()
    assert report["configs"]["sft_lora_v2"]["ok"] is True
    assert report["configs"]["grpo_rlvr_v1"]["ok"] is True
    assert report["configs"]["sft_lora_v2"]["unknown_keys"] == []
    assert report["configs"]["grpo_rlvr_v1"]["unknown_keys"] == []
    grpo = yaml.safe_load((REPO_ROOT / "ft_inkling" / "configs" / "grpo_rlvr_v1.yaml").read_text())
    assert grpo["kl_beta"] > 0, "Stage 2 without a KL term regresses general capability"
    assert grpo["drop_degenerate_groups"] is True
    assert GROUP_SIZE == 8


def test_dry_run_fixtures_score_the_contract(tmp_path):
    report = dry_run(tmp_path, e2e=False, timeout=10)
    assert report["fixtures"]["rewards"] == [1.0, 0.1, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0]
    assert report["fixtures"]["no_zombies"]["clean"] is True
    assert report["configs"]["configs"]["sft_lora_v2"]["ok"] is True
    rows_path = tmp_path / "grpo_rows.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert set(row) >= GRPO_ROW_KEYS
        assert len(row["completions"]) == len(row["rewards"]) == 4
        assert all(isinstance(completion, list) for completion in row["completions"])


def test_e2e_tiny_sft_then_grpo_trains(tmp_path):
    report = run_e2e_tiny(tmp_path)
    assert report["finite"] is True
    assert report["sft_loss"] < 1e6
    assert report["grpo_loss"] < 1e6
    assert report["sft_lora_grad_abs_sum"] > 0.0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
