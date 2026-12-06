"""The GRPO pilot's scoring, gate and before/after comparison, all on CPU over the real bank shape.

The pilot's expensive mistake is training on rows that carry no group-relative signal, so the gate is
tested with the same shapes the run produces: a group where one completion passes and the rest do not
(non-degenerate, carries gradient), a group where everything fails (degenerate, dropped), and a scoring
pass whose "before" and "after" numbers come from the same code path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ft_inkling.day4_grpo_pilot import build_rows, main, reward_histogram, score_answers

#: A task in the shape `day4_pilot_bank` produces: parity check against a reference module.
TASK = {
    "id": "unit-pilot-total",
    "category": "pytorch-correctness",
    "difficulty": "hard",
    "messages": [
        {"role": "system", "content": "Reply with exactly one fenced python code block."},
        {"role": "user", "content": "Implement solve(xs) returning the sum of xs."},
    ],
    "starter_code": "",
    "metadata": {
        "check": "parity",
        "entrypoint": "solve",
        "hidden_test": (
            "import evalkit\n\ndef check(candidate, ctx):\n"
            "    ref = ctx['reference']\n"
            "    for xs in ([1, 2, 3], [], [0.5, -0.5]):\n"
            "        evalkit.parity(candidate.solve(list(xs)), ref.solve(list(xs)), rtol=1e-9, atol=1e-9)\n"
        ),
        "reference_code": "def solve(xs):\n    return sum(xs)\n",
        "rtol": 1e-9,
        "atol": 1e-9,
        "timeout_s": 20.0,
    },
}

PASSING = "```python\ndef solve(xs):\n    return sum(xs)\n```"
FAILING = "```python\ndef solve(xs):\n    return 0\n```"
PROSE = "We need answer with exactly one fenced python code block, so first let us reason about the sum."


def test_the_reference_passes_so_the_bank_is_gradeable():
    receipt = score_answers([TASK], [{"id": TASK["id"], "completions": [PASSING], "new_tokens": [12]}])

    assert receipt["num_tasks"] == 1
    assert receipt["num_passing"] == 1
    assert receipt["pass_rate"] == 1.0


def test_a_wrong_answer_and_a_refusal_both_fail_with_their_own_reason():
    receipt = score_answers(
        [TASK],
        [
            {"id": TASK["id"], "completions": [FAILING], "new_tokens": [12]},
        ],
    )
    refused = score_answers([TASK], [{"id": TASK["id"], "completions": [PROSE], "new_tokens": [40]}])

    assert receipt["num_passing"] == 0
    assert receipt["failure_reasons"] == {"assertion_failed": 1}
    assert refused["failure_reasons"] == {"missing_code_block": 1}


def test_an_answer_for_a_task_outside_the_bank_is_refused():
    with pytest.raises(ValueError, match="no task in the bank"):
        score_answers([TASK], [{"id": "not-in-bank", "completions": [PASSING]}])


def test_rows_carry_halos_offline_schema_and_the_reward_triple():
    rows, report = build_rows([TASK], [{"id": TASK["id"], "completions": [PASSING, FAILING, PROSE, FAILING]}])

    assert len(rows) == 1
    row = rows[0]
    assert set(row) >= {"prompt", "completions", "rewards"}
    assert len(row["completions"]) == len(row["rewards"]) == 4
    assert row["rewards"][0] == 1.0
    assert report["num_scored"] == 1
    assert report["non_degenerate_groups"] == 1


def test_a_group_that_scores_all_alike_is_degenerate_and_carries_no_gradient():
    _, report = build_rows([TASK], [{"id": TASK["id"], "completions": [PROSE, PROSE, PROSE, PROSE]}])

    assert report["degenerate_groups"] == 1
    assert report["non_degenerate_groups"] == 0
    assert report["gradient_sequences"] == 0
    assert report["reward_histogram"] == {"0.0": 4}


def test_the_histogram_separates_a_pass_from_shaping_credit():
    """0.1 is executed-but-wrong, 0.0 is nothing to credit: the row set must not blur them."""
    rows, _ = build_rows(
        [TASK],
        [{"id": TASK["id"], "completions": [PASSING, FAILING, PROSE, FAILING]}],
    )
    histogram = reward_histogram(rows)

    assert histogram["reward_histogram"]["1.0"] == 1
    assert histogram["reward_histogram"]["0.1"] == 2
    assert histogram["reward_histogram"]["0.0"] == 1
    assert histogram["num_completions"] == 4


def test_shaping_can_be_switched_off_to_reproduce_the_pure_binary_signal():
    _, report = build_rows(
        [TASK],
        [{"id": TASK["id"], "completions": [PASSING, FAILING, PROSE, FAILING]}],
        enable_shaping=False,
    )

    assert report["reward_histogram"] == {"0.0": 3, "1.0": 1}


def test_a_pair_of_groups_reports_the_fraction_the_trainer_would_drop():
    other = json.loads(json.dumps(TASK))
    other["id"] = "unit-pilot-total-2"
    rows, report = build_rows(
        [TASK, other],
        [
            {"id": TASK["id"], "completions": [PASSING, FAILING, PROSE, FAILING]},
            {"id": other["id"], "completions": [PROSE, PROSE, PROSE, PROSE]},
        ],
    )

    assert report["num_groups"] == 2
    assert report["degenerate_groups"] == 1
    assert report["degenerate_fraction"] == 0.5
    assert len(rows) == 2


def test_the_cli_gate_refuses_a_bank_with_too_few_live_groups(tmp_path):
    bank = tmp_path / "bank.jsonl"
    bank.write_text(json.dumps(TASK) + "\n", encoding="utf-8")
    samples = tmp_path / "samples.jsonl"
    samples.write_text(
        json.dumps({"id": TASK["id"], "completions": [PROSE, PROSE, PROSE, PROSE]}) + "\n", encoding="utf-8"
    )
    out = tmp_path / "rows.jsonl"

    code = main(["rows", "--bank", str(bank), "--samples", str(samples), "--out", str(out), "--min-groups", "1"])

    assert code == 3
    assert out.exists()


def test_the_cli_gate_admits_a_bank_with_enough_live_groups(tmp_path):
    bank = tmp_path / "bank.jsonl"
    bank.write_text(json.dumps(TASK) + "\n", encoding="utf-8")
    samples = tmp_path / "samples.jsonl"
    samples.write_text(
        json.dumps({"id": TASK["id"], "completions": [PASSING, FAILING, PROSE, FAILING]}) + "\n", encoding="utf-8"
    )
    out = tmp_path / "rows.jsonl"

    code = main(["rows", "--bank", str(bank), "--samples", str(samples), "--out", str(out), "--min-groups", "1"])

    assert code == 0
    assert Path(out).read_text(encoding="utf-8").strip()

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
