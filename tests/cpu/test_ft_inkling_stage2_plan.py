"""Stage 2's cost model is arithmetic: these tests pin the arithmetic, not a GPU.

Every number the Stage-2 spend decision rests on is derived here from a measured decode triple, a
graded receipt, and the $5.00/hr H200 rate. The tests assert the derivations that would silently
mis-price a pilot if they drifted: lockstep rounding up (a remainder batch costs a full batch), the
i.i.d. versus greedy-is-rate degenerate split, which passing completions a length bound would cut,
and the rule that an unaffordable length pass is not run.
"""

from __future__ import annotations

import json

import pytest

from ft_inkling.stage2_plan import (
    Decode,
    affordable_new_tokens,
    bound_cuts,
    cost_usd,
    dry_run,
    iid_projection,
    non_degenerate_groups,
    observed_projection,
    observed_report,
    passing_tokens,
    pilot_plan,
    sensitivity_table,
    token_histogram,
)


def test_night3_decode_reproduces_the_measured_sequence_rate():
    """The fixture is night 3's own job: 12 sequences, a 6144-token cap, 1115 s of lockstep decode."""
    decode = Decode(batch=12, new_tokens=6144, wall_seconds=1115.0)

    assert decode.seconds_per_step == pytest.approx(0.18148, abs=1e-5)
    assert decode.sequences_per_minute == pytest.approx(0.6457, abs=1e-3)
    assert decode.tokens_per_second == pytest.approx(66.12, abs=1e-2)


def test_prefill_is_not_charged_to_the_step_cost():
    """Prefill is paid once per call, a decode step is paid per token: mixing them over-prices length."""
    with_prefill = Decode(batch=8, new_tokens=1000, wall_seconds=200.0, prefill_seconds=20.0)

    assert with_prefill.decode_seconds == pytest.approx(180.0)
    assert with_prefill.seconds_per_step == pytest.approx(0.18)
    assert with_prefill.tokens_per_second == pytest.approx(40.0)


def test_a_remainder_batch_costs_a_whole_batch():
    """Lockstep means an unfilled batch costs the same shape, so the plan rounds up, never down."""
    plan = pilot_plan(tasks=9, group=4, batch=32, new_tokens=2048, seconds_per_step=0.2, load_seconds=300.0)

    assert plan["sequences"] == 36
    assert plan["batches"] == 2
    assert plan["sampling_seconds"] == pytest.approx(2 * 2048 * 0.2)
    assert plan["cost_usd"] == pytest.approx(cost_usd(300.0 + 2 * 2048 * 0.2), abs=1e-3)


def test_full_four_x_thirtytwo_pilot_is_the_seventeen_dollars_night3_implied():
    """The number that stopped Stage 2 on night 3, reproduced from the measurement rather than quoted."""
    plan = pilot_plan(
        tasks=32,
        group=4,
        batch=12,
        new_tokens=6144,
        seconds_per_step=Decode(batch=12, new_tokens=6144, wall_seconds=1115.0).seconds_per_step,
        load_seconds=0.0,
    )

    assert plan["batches"] == 11
    assert plan["cost_usd"] == pytest.approx(17.03, abs=0.01)


def test_batch_scaling_is_the_whole_cost_question():
    """A step cost that tracks batch buys nothing; a flat one is a 2.7x throughput win at B=32."""
    flat = pilot_plan(tasks=16, group=4, batch=32, new_tokens=2048, seconds_per_step=0.1815, load_seconds=0.0)
    tracking = pilot_plan(
        tasks=16, group=4, batch=32, new_tokens=2048, seconds_per_step=0.1815 * 32 / 12, load_seconds=0.0
    )

    assert flat["cost_usd"] == pytest.approx(1.03, abs=0.01)
    assert tracking["cost_usd"] == pytest.approx(2.75, abs=0.01)


def test_degenerate_groups_need_one_pass_and_one_fail():
    """`drop_degenerate_groups` keeps a group only when its rewards differ."""
    assert non_degenerate_groups([1.0, 0.0], 4) == pytest.approx(0.0)
    assert non_degenerate_groups([0.5], 4) == pytest.approx(1.0 - 0.5**4 - 0.5**4)
    assert non_degenerate_groups([0.0, 1.0], 4) == pytest.approx(0.0)


def test_iid_projection_is_optimistic_and_greedy_is_pessimistic():
    """The two bounds the report quotes: 83% of groups carry gradient i.i.d., 0% if greedy is the rate."""
    optimistic = iid_projection(0.625, group=4, tasks=16)
    pessimistic = observed_projection([True] * 10 + [False] * 6, group=4)

    assert optimistic["expected_non_degenerate"] == pytest.approx(16 * (1 - 0.625**4 - 0.375**4), abs=1e-3)
    assert 13.0 < optimistic["expected_non_degenerate"] < 13.5
    assert pessimistic["expected_non_degenerate"] == 0.0
    assert pessimistic["degenerate_fraction"] == 1.0


def test_sensitivity_covers_the_rates_a_pilot_could_land_on():
    """The decision table the pilot's abort rule reads: mid-difficulty is what makes G=4 worth its money."""
    table = sensitivity_table(group=4, tasks=16)

    assert [row["pass_rate"] for row in table] == [0.3, 0.5, 0.7, 0.9]
    by_rate = {row["pass_rate"]: row for row in table}
    assert by_rate[0.5]["expected_non_degenerate"] == pytest.approx(16 * (1 - 2 * 0.5**4))
    # A near-certain pass is nearly as degenerate as a certain failure: 0.9 buys a third of the groups.
    assert by_rate[0.9]["expected_non_degenerate"] < by_rate[0.5]["expected_non_degenerate"]


def test_a_length_bound_cuts_passing_completions_and_says_how_many():
    """The 2048 question: night 3's bank loses five passes there, all of them long think-then-code answers."""
    tokens = [348, 925, 1724, 2100, 2100, 2600, 3100, 6144]
    flags = [True, True, True, True, True, False, True, False]

    cut = bound_cuts(2048, flags, tokens)

    assert cut["num_fitting"] == 3
    assert cut["num_passing_fitting"] == 3
    assert cut["passing_above_bound"] == 3
    assert passing_tokens(flags, tokens) == [348, 925, 1724, 2100, 2100, 3100]


def test_token_histogram_counts_what_each_bound_would_cut():
    histogram = token_histogram([100, 2048, 2049, 6144, 9000])

    assert histogram["over_bound"]["2048"] == 3
    assert histogram["over_bound"]["6144"] == 1
    assert histogram["median"] == 2049


def test_an_unaffordable_length_pass_is_refused_rather_than_run():
    """A 1500s budget at night-3's step cost affords ~8264 tokens; below the floor, the pass is pointless."""
    rich = affordable_new_tokens(1900.0, 0.1815)
    poor = affordable_new_tokens(400.0, 0.1815, load_seconds=300.0)

    assert rich["affordable"] is True
    assert rich["tokens"] == 8192
    assert poor["affordable"] is False
    assert poor["tokens"] == 0


def test_affordable_length_moves_with_the_measured_step_cost():
    """The same budget buys 8k at a flat step cost and 4.8k at a batch-tracking one: the decision's hinge."""
    flat = affordable_new_tokens(1900.0, 0.1815)
    tracking = affordable_new_tokens(1900.0, 0.1815 * 21 / 12)

    assert flat["tokens"] > tracking["tokens"]
    assert flat["affordable"] is True
    assert tracking["affordable"] is False


def test_dry_run_needs_no_file_network_or_gpu():
    report = dry_run()

    assert report["mode"] == "dry-run"
    assert report["night3_decode"]["seconds_per_step"] == pytest.approx(0.18148, abs=1e-5)
    assert report["full_g4x32_at_6144_batch12"]["cost_usd"] == pytest.approx(17.45, abs=0.01)
    json.dumps(report)


def test_observed_report_joins_the_receipt_and_the_completions(tmp_path):
    """A graded receipt and a full-decode JSONL are joined by task id; a missing verdict is not a fail."""
    tasks = [{"id": "a", "new_tokens": 900, "hit_cap": False}, {"id": "b", "new_tokens": 6144, "hit_cap": True}]
    graded = {
        "num_generated": 2,
        "per_task": [
            {"task_id": "a", "correct": True, "failure_reason": None},
            {"task_id": "b", "correct": False, "failure_reason": "missing_code_block"},
        ],
    }
    eval_jsonl = tmp_path / "decode.jsonl"
    eval_jsonl.write_text("\n".join(json.dumps(row) for row in tasks) + "\n", encoding="utf-8")
    graded_json = tmp_path / "graded.json"
    graded_json.write_text(json.dumps(graded), encoding="utf-8")

    report = observed_report(eval_jsonl, graded_json)

    assert report["num_graded"] == 2
    assert report["num_passing"] == 1
    assert report["num_capped"] == 1
    assert report["capped_task_ids"] == ["b"]
    assert report["missing_verdicts"] == []
    assert report["bounds"][0]["pass_rate_fitting"] == 1.0


def test_a_verdict_with_no_completion_is_reported_not_swallowed(tmp_path):
    graded = {"per_task": [{"task_id": "a", "correct": True}]}
    eval_jsonl = tmp_path / "decode.jsonl"
    eval_jsonl.write_text(json.dumps({"id": "a", "new_tokens": 10}) + "\n", encoding="utf-8")
    graded_json = tmp_path / "graded.json"
    graded_json.write_text(json.dumps(graded), encoding="utf-8")

    report = observed_report(eval_jsonl, graded_json)

    assert report["num_graded"] >= 1
    assert report["tokens_all"]["num_completions"] == 1


@pytest.mark.parametrize("bad", [{"batch": 0}, {"new_tokens": 0}, {"wall_seconds": 0.0}])
def test_a_decode_measurement_must_be_physical(bad):
    kwargs = {"batch": 4, "new_tokens": 8, "wall_seconds": 10.0, **bad}

    with pytest.raises(ValueError):
        Decode(**kwargs)


def test_prefill_cannot_exceed_the_wall_clock():
    with pytest.raises(ValueError):
        Decode(batch=2, new_tokens=8, wall_seconds=10.0, prefill_seconds=10.0)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
