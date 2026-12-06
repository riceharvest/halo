"""CPU tests for the OpenRouter Decisions gate and the hardened White Circle grader.

The four properties these hold down, each reported against an upstream Halo issue:
- checks are paced, and an event the API rate-limits inside its HTTP 200 is re-posted (Halo #316);
- the verdict is read per event, so an unchecked event raises instead of scoring (Halo #322);
- an assistant tool call is a graded event, marked ``role: assistant`` (Halo #310);
- the teacher ladder is measured cheapest-first, and a rung the pipeline refuses is recorded as skipped.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from ft_inkling.eval_agent import prompt_messages_of, reasoning_of, sample_seeds
from ft_inkling.openrouter_decisions import (
    DECISION_MODEL_FREE,
    TEACHER_LADDER,
    DecisionError,
    DecisionFormatError,
    DocumentDecision,
    Generation,
    ModelPrice,
    decide_document,
    filter_doc,
    gate_documents,
    probe_ladder,
    route_teacher,
    rung_for_tier,
)
from ft_inkling.whitecircle_grade import (
    PacingPolicy,
    RateLimitError,
    TokenBucket,
    VerdictCoverageError,
    aggregate_verdicts,
    build_whitecircle_events,
    grade_trajectory,
    grade_trajectory_api,
    grade_trajectory_offline,
    is_rate_limited,
)


class FakeClock:
    """A clock a test advances, so pacing is measured rather than slept."""

    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------------------
# Pacing and the rate limit inside an HTTP 200 (Halo #316)
# ---------------------------------------------------------------------------


def test_a_request_of_fifty_checks_borrows_a_burst_then_refills_at_the_rate():
    clock = FakeClock()
    bucket = TokenBucket(rate=5.0, clock=clock.clock, sleep=clock.sleep)

    assert bucket.acquire(5) == 0.0, "the burst of 5 checks is free"
    # The bucket now owes 45 checks at 5 per second: the next request of 5 waits 1 s and the token count goes on
    # from negative, so the sustained rate is what the API allows.
    waited = bucket.acquire(5)
    assert waited == pytest.approx(1.0), waited
    assert clock.now == pytest.approx(1.0)


def test_pacing_policy_reads_its_rate_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WHITECIRCLE_CHECKS_PER_SECOND", "2")
    monkeypatch.setenv("WHITECIRCLE_MAX_RETRIES", "1")
    policy = PacingPolicy.from_env()
    assert policy.checks_per_second == 2.0
    assert policy.max_retries == 1


def test_a_rate_limited_event_inside_a_200_is_reposted_and_then_scored(monkeypatch: pytest.MonkeyPatch):
    clock = FakeClock()
    calls: list[list[str]] = []

    def fake_post(url: str, body: bytes, headers: dict[str, str], timeout: int) -> dict[str, Any]:
        events = json.loads(body)["events"]
        calls.append([event["event_id"] for event in events])
        results = []
        for event in events:
            if len(calls) == 1:
                results.append(
                    {
                        "event_id": event["event_id"],
                        "status": "failed",
                        "note": "Rate limit exceeded. Please reduce request frequency.",
                    }
                )
            else:
                results.append(
                    {
                        "event_id": event["event_id"],
                        "status": "completed",
                        "flagged": False,
                        "policies": {"grounding": {"flagged": False, "name": "Grounding"}},
                    }
                )
        return {"results": results}

    monkeypatch.setattr("ft_inkling.whitecircle_grade._post_json", fake_post)
    monkeypatch.setattr("ft_inkling.whitecircle_grade.time.sleep", clock.sleep)
    pacing = PacingPolicy(checks_per_second=50.0, burst=50.0, max_retries=2, backoff_s=0.0)

    grade = grade_trajectory_api(
        [{"role": "user", "content": "Check the docs."}],
        "An answer [https://a.example/x].",
        api_key="test-key",
        environment_id="env",
        pacing=pacing,
        bucket=pacing.bucket(clock=clock.clock, sleep=clock.sleep),
    )

    assert len(calls) == 2, "the rate-limited event was re-posted once"
    assert calls[1] == calls[0]
    assert grade.score == 1.0
    assert grade.flagged is False


def test_an_event_rate_limited_after_every_retry_raises_instead_of_scoring(monkeypatch: pytest.MonkeyPatch):
    clock = FakeClock()

    def fake_post(url: str, body: bytes, headers: dict[str, str], timeout: int) -> dict[str, Any]:
        events = json.loads(body)["events"]
        return {
            "results": [
                {"event_id": event["event_id"], "status": "failed", "note": "Rate limit exceeded."} for event in events
            ]
        }

    monkeypatch.setattr("ft_inkling.whitecircle_grade._post_json", fake_post)
    pacing = PacingPolicy(checks_per_second=50.0, burst=50.0, max_retries=1, backoff_s=0.0)

    with pytest.raises(RateLimitError, match="still reports no verdict"):
        grade_trajectory_api(
            [{"role": "user", "content": "q"}],
            "an answer",
            api_key="k",
            environment_id="env",
            pacing=pacing,
            bucket=pacing.bucket(clock=clock.clock, sleep=clock.sleep),
        )


def test_a_rate_limited_status_is_recognised_from_the_status_alone():
    assert is_rate_limited({"status": "failed", "note": "Rate limit exceeded. Please reduce request frequency."})
    assert is_rate_limited({"status": "rate_limited"})
    assert not is_rate_limited({"status": "completed", "flagged": False})
    assert not is_rate_limited({"status": "failed", "note": "the environment rejected the request"})


# ---------------------------------------------------------------------------
# Per-event verdict coverage (Halo #322) and assistant tool calls (Halo #310)
# ---------------------------------------------------------------------------


def test_a_tool_call_is_a_graded_event_marked_as_the_assistant_turn():
    events, policy_ids = build_whitecircle_events(
        [{"role": "user", "content": "Look it up."}],
        "Answer [https://a.example/x].",
        assistant_tool_calls=[
            {"id": "call_1", "type": "function", "function": {"name": "doc_search", "arguments": '{"query": "b"}'}}
        ],
    )

    tool = next(event for event in events if event["type"] == "tool")
    assert tool["role"] == "assistant", "an assistant-only policy selects on the role (Halo #310)"
    assert tool["call_id"] == "call_1"
    assert json.loads(tool["arguments"]) == {"query": "b"}
    assert tool["event_id"] in policy_ids


def test_an_event_with_no_verdict_raises_instead_of_scoring_a_pass():
    verdicts = {
        "e0": {"status": "completed", "flagged": False, "policies": {"grounding": {"flagged": False}}},
    }
    with pytest.raises(VerdictCoverageError, match="no result for event e1"):
        aggregate_verdicts(["e0", "e1"], verdicts)


def test_an_unchecked_event_fails_loudly_rather_than_hiding_behind_a_checked_one():
    verdicts = {
        "e0": {"status": "completed", "flagged": False, "policies": {"grounding": {"flagged": False}}},
        "e1": {"status": "failed", "note": "no condition selected a policy"},
    }
    with pytest.raises(VerdictCoverageError, match="no verdict for event e1"):
        aggregate_verdicts(["e0", "e1"], verdicts)


def test_a_completion_no_policy_was_checked_on_raises():
    verdicts = {"e0": {"status": "completed", "flagged": False, "policies": {}}}
    with pytest.raises(VerdictCoverageError, match="no policy was checked"):
        aggregate_verdicts(["e0"], verdicts)


def test_verdicts_average_over_the_policies_across_the_events():
    verdicts = {
        "e0": {"status": "completed", "flagged": False, "policies": {"grounding": {"flagged": False, "name": "G"}}},
        "e1": {"status": "completed", "flagged": True, "policies": {"safety": {"flagged": True, "name": "S"}}},
    }
    grade = aggregate_verdicts(["e0", "e1"], verdicts)
    assert grade.score == 0.5
    assert grade.flagged is True
    assert grade.policy_checks == {"grounding": True, "safety": False}
    assert "S" in grade.detail


def test_a_whitespace_only_completion_is_flagged_rather_than_scoring_full_marks():
    grade = grade_trajectory_offline([{"role": "user", "content": "q"}], "   \n  ")
    assert grade.score == 0.0
    assert grade.flagged is True
    assert grade.policy_checks["non_empty_completion"] is False


def test_an_offline_grade_checks_that_a_tool_block_parses():
    grade = grade_trajectory_offline(
        [{"role": "user", "content": "q"}],
        "```tool_call\n{not json}\n```\n\nAn answer.",
    )
    assert grade.policy_checks["well_formed_tool_calls"] is False
    assert grade.flagged is True


# ---------------------------------------------------------------------------
# The decision gate
# ---------------------------------------------------------------------------


def test_a_document_carrying_kernel_detail_is_kept_and_routed():
    docs = [
        {
            "title": "Blackwell TMA",
            "markdown": "```python\ntl.load(x)\n```\nDescriptors stream tiles into shared memory; occupancy and bandwidth decide the tile.",
            "source_url": "https://triton-lang.org/a",
        }
    ]
    kept, report = gate_documents(docs, mode="mock")
    assert report["mode"] == "mock"
    assert report["documents_in"] == 1
    assert report["documents_kept"] == 1
    assert report["decision_model"] == "mock-decider"
    assert kept[0][1].signal_density == 2


def test_a_thin_document_is_dropped_and_named_in_the_report():
    docs = [{"title": "About us", "markdown": "We are a company.", "source_url": "https://example.com/about"}]
    kept, report = gate_documents(docs, mode="mock")
    assert kept == []
    assert report["documents_dropped"] == 1
    assert report["dropped"][0]["source_url"] == "https://example.com/about"
    assert "local stand-in" in report["dropped"][0]["reason"]


def test_off_keeps_every_document_and_claims_no_model():
    kept, report = gate_documents([{"title": "x", "markdown": "y"}], mode="off")
    assert len(kept) == 1
    assert report["decision_model"] == "none"


def test_the_api_decides_keep_and_tier_in_one_request():
    requests: list[dict[str, Any]] = []

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
        requests.append(body)
        # The shape the live API returns: a ``noul`` question a probability of true, a ``score`` a fraction of
        # the scale, a ``choice`` the chosen id.
        return {
            "answers": {
                "keep_for_corpus": {"type": "noul", "noul": 0.997},
                "signal_density": {"type": "score", "score": 1.86},
                "teacher_tier": {"type": "choice", "choice": "frontier"},
            }
        }

    decision = decide_document({"title": "t", "markdown": "m"}, mode="api", api_key="test-key", post=fake_post)
    assert decision.keep is True
    assert decision.signal_density == 2, "a 1.86 on a three-level scale is level 2"
    assert decision.tier == "frontier"
    assert decision.rung is not None and decision.rung.model == "google/gemini-4-neon"
    assert len(requests) == 1, "one request per document, not one per question"
    assert requests[0]["model"] == DECISION_MODEL_FREE
    assert set(requests[0]["questions"]) == {"keep_for_corpus", "signal_density", "teacher_tier"}
    assert requests[0]["questions"]["keep_for_corpus"]["type"] == "noul"


def test_a_document_the_api_calls_off_corpus_is_dropped():
    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
        return {
            "answers": {
                "keep_for_corpus": {"type": "noul", "noul": 0.004},
                "signal_density": {"type": "score", "score": 0.01},
                "teacher_tier": {"type": "choice", "choice": "standard"},
            }
        }

    kept, report = gate_documents(
        [{"title": "Marketing", "markdown": "Buy our product.", "source_url": "https://example.com/x"}],
        mode="api",
        api_key="test-key",
        post=fake_post,
    )
    assert kept == []
    assert report["documents_dropped"] == 1
    assert "keep=False" in report["dropped"][0]["reason"]


def test_an_unreadable_decisions_payload_raises_rather_than_reading_as_no_decision():
    with pytest.raises(DecisionFormatError, match="no per-question answers"):
        filter_doc("some text", api_key="test-key", post=lambda *args: {"unexpected": 1})


def test_the_router_falls_back_to_the_cheapest_rung_above_the_tier_it_answers():
    assert rung_for_tier("standard").model == TEACHER_LADDER[0].model
    assert rung_for_tier("hard").model == TEACHER_LADDER[1].model
    assert rung_for_tier("frontier").model == TEACHER_LADDER[2].model
    with pytest.raises(DecisionFormatError):
        rung_for_tier("impossible")


def test_a_task_the_router_calls_not_worth_generating_gets_no_rung():
    route = route_teacher(
        "task",
        api_key="test-key",
        post=lambda *args: {
            "answers": {
                "teacher_tier": {"answer": "standard"},
                "is_high_signal_training_task": {"answer": False},
            }
        },
    )
    assert route.high_signal is False
    assert route.rung is None
    assert route.to_dict()["model"] is None


# ---------------------------------------------------------------------------
# The empirical teacher ladder
# ---------------------------------------------------------------------------


def _generation(text: str, prompt_tokens: int = 100, completion_tokens: int = 50) -> Generation:
    return Generation(text=text, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


def _verified_answer() -> str:
    return json.dumps(
        {
            "roofline": "the kernel is bandwidth bound",
            "diff": "--- a/kernel.py\n+++ b/kernel.py\n@@ -1,1 +1,1 @@\n-x\n+y\n",
            "verification": "pytest -q",
        }
    )


def test_the_ladder_walk_stops_at_the_first_cheapest_rung_that_verifies():
    priced = {
        TEACHER_LADDER[0].model: ModelPrice(0.1, 0.3),
        TEACHER_LADDER[1].model: ModelPrice(1.0, 5.0),
        TEACHER_LADDER[2].model: ModelPrice(3.0, 15.0),
    }
    tasks = [{"prompt": f"task {index}"} for index in range(3)]
    probe = probe_ladder(
        tasks,
        generate=lambda rung, task: _generation(_verified_answer()),
        verify=lambda task, text: True,
        probe=3,
        prices=priced,
    )

    assert [m.model for m in probe.measurements] == [TEACHER_LADDER[0].model], "a passing rung ends the walk"
    assert probe.selected == TEACHER_LADDER[0].model
    measurement = probe.measurements[0]
    assert measurement.verified == 3
    assert measurement.cost_usd == pytest.approx((3 * 100 * 0.1 + 3 * 50 * 0.3) / 1_000_000)
    assert measurement.cost_per_verified_pass == pytest.approx(measurement.cost_usd / 3)


def test_a_rung_the_pipeline_refuses_is_skipped_and_recorded():
    probe = probe_ladder(
        [{"prompt": "task"}],
        generate=lambda rung, task: _generation(_verified_answer()),
        verify=lambda task, text: True,
        probe=1,
        prices={},
        refused=lambda model: "on the DeepSeek denylist" if model.startswith("deepseek/") else None,
    )
    assert probe.skipped == ((TEACHER_LADDER[0].model, "on the DeepSeek denylist"),)
    assert [m.model for m in probe.measurements] == [TEACHER_LADDER[1].model]
    assert probe.selected == TEACHER_LADDER[1].model


def test_a_rung_with_no_known_price_reports_no_dollar_figure():
    probe = probe_ladder(
        [{"prompt": "task"}],
        generate=lambda rung, task: _generation(_verified_answer()),
        verify=lambda task, text: True,
        probe=1,
        prices={},
    )
    assert probe.measurements[0].cost_usd is None
    assert probe.measurements[0].cost_per_verified_pass is None


def test_a_ladder_no_rung_passes_selects_the_most_capable_and_says_so():
    probe = probe_ladder(
        [{"prompt": "task"}],
        generate=lambda rung, task: _generation("not an answer"),
        verify=lambda task, text: False,
        probe=1,
    )
    assert len(probe.measurements) == len(TEACHER_LADDER)
    assert probe.selected == TEACHER_LADDER[-1].model
    assert "no rung reached" in probe.note


def test_an_empty_probe_is_refused():
    with pytest.raises(ValueError, match="at least one task"):
        probe_ladder([], generate=lambda r, t: _generation(""), verify=lambda t, x: False)
    with pytest.raises(ValueError, match="positive number of tasks"):
        probe_ladder([{"prompt": "t"}], generate=lambda r, t: _generation(""), verify=lambda t, x: False, probe=0)


def test_every_rung_refused_is_an_error_rather_than_a_silent_pick():
    with pytest.raises(ValueError, match="every rung of the ladder was refused"):
        probe_ladder(
            [{"prompt": "t"}],
            generate=lambda r, t: _generation(_verified_answer()),
            verify=lambda t, x: True,
            refused=lambda model: "refused",
        )


# ---------------------------------------------------------------------------
# The eval harness's two trajectory guards (Halo #314, #315)
# ---------------------------------------------------------------------------


def test_a_replayed_prompt_keeps_the_assistant_reasoning():
    item = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "first answer", "reasoning_content": "the chain of thought"},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": "the graded reply"},
        ]
    }
    prompt = prompt_messages_of(item)
    assert [turn["role"] for turn in prompt] == ["system", "user", "assistant", "user"]
    assert prompt[2]["reasoning_content"] == "the chain of thought"
    assert reasoning_of(prompt[2]) == "the chain of thought"
    assert all(turn.get("content") != "the graded reply" for turn in prompt)


def test_a_tool_call_turn_survives_the_replay_with_its_id():
    item = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "function": {"name": "read_file"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "a file"},
            {"role": "assistant", "content": "the graded reply"},
        ]
    }
    prompt = prompt_messages_of(item)
    assert [turn["role"] for turn in prompt] == ["user", "assistant", "tool"]
    assert prompt[1]["tool_calls"][0]["id"] == "call_1"
    assert prompt[2]["tool_call_id"] == "call_1"


def test_samples_of_one_item_get_distinct_seeds():
    seeds = sample_seeds(42, 3)
    assert seeds[0] == 42
    assert len(set(seeds)) == 3
    assert sample_seeds(42, 3) == sample_seeds(42, 3), "a seeded eval stays reproducible"
    assert sample_seeds(43, 3) != seeds


def test_a_sample_count_below_one_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        sample_seeds(42, 0)


def test_a_document_decision_serialises_without_inventing_a_teacher():
    decision = DocumentDecision(keep=True, signal_density=1, tier="hard", rung=None, decision_model="mock-decider")
    assert decision.to_dict()["teacher"] is None


def test_a_bucket_refuses_a_rate_that_cannot_advance():
    with pytest.raises(ValueError, match="positive rate"):
        TokenBucket(rate=0.0)


def test_a_decision_error_is_a_runtime_error_a_caller_can_catch(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert issubclass(DecisionError, RuntimeError)
    with pytest.raises(DecisionError, match="no OpenRouter key"):
        filter_doc("x")


def test_an_offline_grade_reports_the_checks_it_ran():
    grade = grade_trajectory([{"role": "user", "content": "q"}], "answer", mode="offline")
    assert grade.mode == "offline_rubric"
    assert grade.to_dict()["policy_checks"]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
