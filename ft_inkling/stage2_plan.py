#!/usr/bin/env python3
"""The Stage 2 cost model as arithmetic, so the plan is a script and not prose.

Stage 2 on `ft-inkling` is offline GRPO: the trainer never rolls out, so every GPU-second of
Stage 2 is bought twice -- once to sample the completions (`transformers.generate`, because no
pinned engine serves Inkling 2) and once to train on them. The sampled side is the whole cost
model, and it is dominated by one fact measured on night 3: `generate` decodes a batch in
lockstep, so a batch of `B` sequences costs `B x max_new_tokens` decode steps and exactly one
sequence hitting the length bound determines the wall clock for all of them.

This module turns that measurement into the numbers a spend decision needs, and nothing more:

* decode cost -- `seconds_per_step` from a measured `(batch, new_tokens, wall)` triple, the
  sequence and token rate it implies, and the wall clock and dollars a pilot of a given shape
  would cost on an H200 at `$5.00/hr`;
* the length bound -- how many already-passing completions a candidate `max_new_tokens` would
  cut, and the longest bound a wall-clock budget can afford at a measured step cost;
* group signal -- how many of the `G`-per-prompt groups would carry gradient, computed both as
  an i.i.d. projection and from the observed per-task greedy outcomes, because the two differ
  by a factor that decides whether training can move the policy at all.

Pure arithmetic: no file is read unless a caller names one, no network, no GPU, no `torch`.
`--dry-run` runs the whole plan over committed fixtures, which is what the tests assert.

Usage::

    python -m ft_inkling.stage2_plan --dry-run
    python -m ft_inkling.stage2_plan \
        --eval-jsonl evals/ft-inkling-full-decode/stage1_eval50_full_decode.jsonl \
        --graded-json evals/ft-inkling-full-decode/stage1_eval_graded.json \
        --seconds-per-step 0.184 --batch 32 --group 4 --tasks 16 --budget-seconds 1500
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: H200 on-demand rate the competition's job ledger is priced at.
USD_PER_HOUR_H200 = 5.0

#: Hard wall-clock floor a `generate` call cannot go below: model load plus adapter attach.
DEFAULT_LOAD_SECONDS = 300.0

JSON = dict[str, Any]


@dataclass(frozen=True)
class Decode:
    """One measured `generate` call, reduced to the two numbers that scale.

    ``wall_seconds`` is the whole call. ``prefill_seconds`` is the part spent before the first
    new token (prompt encoding); it is subtracted so ``seconds_per_step`` is a pure per-token
    decode cost. A lockstep batch's step count is ``new_tokens``: the longest sequence in it.
    """

    batch: int
    new_tokens: int
    wall_seconds: float
    prefill_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.batch < 1:
            raise ValueError(f"batch must be >= 1, got {self.batch}")
        if self.new_tokens < 1:
            raise ValueError(f"new_tokens must be >= 1, got {self.new_tokens}")
        if self.wall_seconds <= 0:
            raise ValueError(f"wall_seconds must be > 0, got {self.wall_seconds}")
        if not 0 <= self.prefill_seconds < self.wall_seconds:
            raise ValueError(
                f"prefill_seconds ({self.prefill_seconds}) must be in [0, wall_seconds={self.wall_seconds})"
            )

    @property
    def decode_seconds(self) -> float:
        """The decode part of the call: wall clock minus prompt encoding."""
        return self.wall_seconds - self.prefill_seconds

    @property
    def seconds_per_step(self) -> float:
        """Wall clock of one decode step for the whole batch. Length-independent while the KV stays small."""
        return self.decode_seconds / self.new_tokens

    @property
    def sequences_per_minute(self) -> float:
        """Sequences finished per minute: the number the night-3 12-per-18.6-minute figure is."""
        return self.batch / (self.wall_seconds / 60.0)

    @property
    def tokens_per_second(self) -> float:
        """Aggregate token rate over the call, one sequence's worth per decode step."""
        return (self.batch * self.new_tokens) / self.wall_seconds

    def to_dict(self) -> JSON:
        return {
            "batch": self.batch,
            "new_tokens": self.new_tokens,
            "wall_seconds": round(self.wall_seconds, 3),
            "prefill_seconds": round(self.prefill_seconds, 3),
            "seconds_per_step": round(self.seconds_per_step, 5),
            "sequences_per_minute": round(self.sequences_per_minute, 4),
            "tokens_per_second": round(self.tokens_per_second, 3),
        }


def cost_usd(seconds: float, usd_per_hour: float = USD_PER_HOUR_H200) -> float:
    """Dollars for a wall-clock duration at a per-hour rate."""
    if seconds < 0:
        raise ValueError(f"seconds must be >= 0, got {seconds}")
    return seconds / 3600.0 * usd_per_hour


def pilot_plan(
    *,
    tasks: int,
    group: int,
    batch: int,
    new_tokens: int,
    seconds_per_step: float,
    load_seconds: float = DEFAULT_LOAD_SECONDS,
    usd_per_hour: float = USD_PER_HOUR_H200,
) -> JSON:
    """Wall clock and dollars for `tasks x group` sampled completions at one decode shape.

    Sequences are packed into full batches of ``batch``; lockstep means one batch's wall clock is
    ``new_tokens x seconds_per_step`` whatever its members emit. A remainder batch costs the same
    shape, so the cost is ``ceil(sequences / batch)`` batches, and rounding up is the honest
    number -- an unlucky remainder is not free.
    """
    if tasks < 1 or group < 1 or batch < 1:
        raise ValueError(f"tasks, group and batch must all be >= 1, got {tasks}, {group}, {batch}")
    sequences = tasks * group
    batches = -(-sequences // batch)
    per_batch = new_tokens * seconds_per_step
    sampling_seconds = batches * per_batch
    total = sampling_seconds + load_seconds
    return {
        "tasks": tasks,
        "group": group,
        "sequences": sequences,
        "batch": batch,
        "batches": batches,
        "new_tokens": new_tokens,
        "seconds_per_step": seconds_per_step,
        "seconds_per_batch": round(per_batch, 3),
        "sampling_seconds": round(sampling_seconds, 3),
        "sampling_minutes": round(sampling_seconds / 60.0, 2),
        "load_seconds": load_seconds,
        "total_seconds": round(total, 3),
        "total_minutes": round(total / 60.0, 2),
        "cost_usd": round(cost_usd(total, usd_per_hour), 4),
        "sequences_per_minute": round(sequences / (total / 60.0), 4),
    }


def non_degenerate_groups(pass_probs: Sequence[float], group: int) -> float:
    """Expected number of `G`-per-prompt groups whose rewards are not all alike.

    A group carries group-relative signal only when at least one completion passes and at least one
    fails, so with per-task pass probability ``p`` its chance is ``1 - p**G - (1 - p)**G``. Summed
    over tasks this is the count `drop_degenerate_groups` would keep, and it is the number that
    decides whether a pilot can move the policy at all.
    """
    if group < 2:
        raise ValueError(f"a group needs at least 2 completions to vary, got {group}")
    total = 0.0
    for p in pass_probs:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"pass probability must be in [0, 1], got {p}")
        total += 1.0 - p**group - (1.0 - p) ** group
    return total


def iid_projection(rate: float, group: int, tasks: int) -> JSON:
    """Degenerate-group split if every task passed at the same rate: the optimistic bound."""
    expected = non_degenerate_groups([rate] * tasks, group)
    return {
        "assumption": "i.i.d.",
        "pass_rate": rate,
        "group": group,
        "tasks": tasks,
        "expected_non_degenerate": round(expected, 3),
        "degenerate_fraction": round(1.0 - expected / tasks, 4),
        "gradient_sequences": round(expected * group, 2),
    }


def observed_projection(pass_flags: Sequence[bool], group: int) -> JSON:
    """Degenerate-group split if each task's greedy verdict *is* its sampling rate: the pessimistic bound.

    Greedy is a point estimate: a task that passes greedily is taken as ``p = 1`` and one that fails
    as ``p = 0``, and both are perfectly degenerate at any ``G``. This is why a mixed task list is not
    enough and a *mid-difficulty* one is required, and why the pilot measures the real split before it
    pays for a training step.
    """
    probs = [1.0 if flag else 0.0 for flag in pass_flags]
    expected = non_degenerate_groups(probs, group)
    return {
        "assumption": "greedy-is-rate",
        "tasks": len(pass_flags),
        "num_passing": sum(1 for flag in pass_flags if flag),
        "group": group,
        "expected_non_degenerate": round(expected, 3),
        "degenerate_fraction": round(1.0 - expected / max(1, len(pass_flags)), 4),
        "gradient_sequences": round(expected * group, 2),
    }


def sensitivity_table(group: int, tasks: int, rates: Sequence[float] = (0.3, 0.5, 0.7, 0.9)) -> list[JSON]:
    """Non-degenerate groups per assumed uniform pass rate, for the report's decision table."""
    return [iid_projection(rate, group, tasks) for rate in rates]


def token_histogram(tokens: Sequence[int], bounds: Sequence[int] = (1024, 2048, 4096, 6144, 8192, 12288)) -> JSON:
    """How many completions exceed each candidate length bound: what a bound would cut."""
    return {
        "num_completions": len(tokens),
        "min": min(tokens) if tokens else 0,
        "median": sorted(tokens)[len(tokens) // 2] if tokens else 0,
        "max": max(tokens) if tokens else 0,
        "over_bound": {str(bound): sum(1 for value in tokens if value > bound) for bound in bounds},
    }


def passing_tokens(pass_flags: Sequence[bool], tokens: Sequence[int]) -> list[int]:
    """The token counts of the completions that passed, the ones a length bound must not cut."""
    if len(pass_flags) != len(tokens):
        raise ValueError(f"{len(pass_flags)} verdicts but {len(tokens)} token counts")
    return [count for flag, count in zip(pass_flags, tokens, strict=True) if flag]


def bound_cuts(bound: int, pass_flags: Sequence[bool], tokens: Sequence[int]) -> JSON:
    """What `max_new_tokens = bound` costs in passing completions, and how it re-scores the bank.

    A bound does not change a completion that fits; it turns one that does not into a truncated
    string that cannot yield its code block, which is exactly the `missing_code_block` failure the
    night-3 run already measured for every completion that reached its cap.
    """
    kept = [flag for flag, count in zip(pass_flags, tokens, strict=True) if count <= bound]
    return {
        "bound": bound,
        "num_fitting": len(kept),
        "num_passing_fitting": sum(1 for flag in kept if flag),
        "pass_rate_fitting": round(sum(1 for flag in kept if flag) / max(1, len(kept)), 4),
        "passing_above_bound": sum(
            1 for flag, count in zip(pass_flags, tokens, strict=True) if flag and count > bound
        ),
    }


def affordable_new_tokens(
    budget_seconds: float,
    seconds_per_step: float,
    *,
    load_seconds: float = DEFAULT_LOAD_SECONDS,
    floor: int = 6144,
    ceiling: int = 12288,
    quantum: int = 1024,
) -> JSON:
    """The longest decode bound a wall-clock budget affords, rounded down to a multiple of ``quantum``.

    Used to size a re-generation pass *before* it starts: when the affordable bound is not above the
    ``floor``, paying for the pass buys no new length and the right answer is not to run it.
    """
    if seconds_per_step <= 0:
        raise ValueError(f"seconds_per_step must be > 0, got {seconds_per_step}")
    spendable = budget_seconds - load_seconds
    if spendable <= 0:
        return {
            "affordable": False,
            "reason": f"no budget left after a {load_seconds:.0f}s load (budget {budget_seconds:.0f}s)",
            "seconds_per_step": seconds_per_step,
            "tokens": 0,
        }
    tokens = int(spendable / seconds_per_step)
    rounded = (tokens // quantum) * quantum
    chosen = max(floor, min(ceiling, rounded))
    return {
        "affordable": rounded >= floor,
        "spendable_seconds": round(spendable, 3),
        "seconds_per_step": seconds_per_step,
        "tokens_affordable": tokens,
        "tokens": chosen if rounded >= floor else 0,
        "reason": (
            f"{spendable:.0f}s / {seconds_per_step:.4f}s per step = {tokens} tokens, "
            f"rounded to {rounded} at a {quantum}-token quantum"
            if rounded >= floor
            else f"{spendable:.0f}s affords only {tokens} new tokens, below the {floor} floor: the pass buys no length"
        ),
    }


def load_decodes(path: Path) -> dict[str, bool]:
    """Read a graded eval receipt into `task_id -> passed`.

    The receipt is `stage1_eval_graded.json` beside `stage1_eval50_full_decode.jsonl`; both are
    written by the eval job, and a task present in one and absent from the other is a broken
    receipt, not a zero.
    """
    graded = json.loads(path.read_text(encoding="utf-8"))
    return {str(row["task_id"]): bool(row["correct"]) for row in graded["per_task"]}


def load_completions(path: Path) -> list[JSON]:
    """Read a full-decode JSONL: one `{id, new_tokens, hit_cap}` row per graded answer."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def observed_report(eval_jsonl: Path, graded_json: Path) -> JSON:
    """The measured distribution of one graded eval pass, joined by task id."""
    verdicts = load_decodes(graded_json)
    rows = load_completions(eval_jsonl)
    flags: list[bool] = []
    tokens: list[int] = []
    missing: list[str] = []
    for row in rows:
        task_id = str(row["id"])
        if task_id not in verdicts:
            missing.append(task_id)
            continue
        flags.append(verdicts[task_id])
        tokens.append(int(row["new_tokens"]))
    histogram = token_histogram(tokens)
    return {
        "num_graded": len(flags),
        "num_passing": sum(1 for flag in flags if flag),
        "pass_rate": round(sum(1 for flag in flags if flag) / max(1, len(flags)), 4),
        "num_capped": sum(1 for row in rows if row.get("hit_cap")),
        "capped_task_ids": [str(row["id"]) for row in rows if row.get("hit_cap")],
        "missing_verdicts": missing,
        "tokens_all": histogram,
        "tokens_passing": token_histogram(passing_tokens(flags, tokens)),
        "bounds": [bound_cuts(bound, flags, tokens) for bound in (2048, 4096, 6144, 8192, 12288)],
    }


def fixture_decode() -> Decode:
    """A decode measured on night 3's H200 job: 12 sequences, 6144-token cap, 1115 s wall clock.

    The four batches of that run took 1115/1143/1106/1169 s and each held at least one capped
    sequence, so 1115 s is a real lockstep batch at `B=12`, not an average with idle batches in it.
    Prompt encoding is not separately instrumented in that job, so it is left at zero: every
    `seconds_per_step` this module reports from the fixture is therefore a slight *over*-estimate,
    which is the safe direction for a spend decision.
    """
    return Decode(batch=12, new_tokens=6144, wall_seconds=1115.0)


def dry_run() -> JSON:
    """The whole plan over fixtures: no files, no network, no GPU. What the tests assert."""
    night3 = fixture_decode()
    return {
        "mode": "dry-run",
        "night3_decode": night3.to_dict(),
        "night3_sequences_per_minute": round(night3.sequences_per_minute, 4),
        "full_g4x32_at_6144_batch12": pilot_plan(
            tasks=32, group=4, batch=12, new_tokens=6144, seconds_per_step=night3.seconds_per_step
        ),
        "pilot_g4x16_at_2048_batch32_optimistic": pilot_plan(
            tasks=16, group=4, batch=32, new_tokens=2048, seconds_per_step=night3.seconds_per_step
        ),
        "pilot_g4x16_at_2048_batch32_pessimistic": pilot_plan(
            tasks=16, group=4, batch=32, new_tokens=2048, seconds_per_step=night3.seconds_per_step * 32 / 12
        ),
        "degenerate_iid_0625": iid_projection(0.625, 4, 16),
        "degenerate_greedy_29of47": observed_projection([True] * 29 + [False] * 18, 4),
        "sensitivity": sensitivity_table(4, 16),
        "affordable_12288": affordable_new_tokens(1500.0, night3.seconds_per_step),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: print the plan, from fixtures or from a measured eval receipt."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_inkling.stage2_plan",
        description="Offline-GRPO cost arithmetic for ft-inkling Stage 2: no GPU, no network.",
    )
    parser.add_argument("--dry-run", action="store_true", help="run the plan over committed fixtures")
    parser.add_argument("--eval-jsonl", type=Path, default=None, help="full-decode JSONL from an eval job")
    parser.add_argument("--graded-json", type=Path, default=None, help="graded receipt beside that JSONL")
    parser.add_argument("--seconds-per-step", type=float, default=None, help="measured decode step cost")
    parser.add_argument("--batch", type=int, default=32, help="decode batch size to price")
    parser.add_argument("--group", type=int, default=4, help="completions per prompt")
    parser.add_argument("--tasks", type=int, default=16, help="prompts in the pilot")
    parser.add_argument("--new-tokens", type=int, default=2048, help="decode bound to price")
    parser.add_argument("--budget-seconds", type=float, default=1500.0, help="wall clock to fit the length pass in")
    args = parser.parse_args(argv)

    if args.eval_jsonl is not None and args.graded_json is not None:
        report: JSON = {"mode": "observed", "eval": observed_report(args.eval_jsonl, args.graded_json)}
        if args.seconds_per_step is not None:
            report["pilot"] = pilot_plan(
                tasks=args.tasks,
                group=args.group,
                batch=args.batch,
                new_tokens=args.new_tokens,
                seconds_per_step=args.seconds_per_step,
            )
            report["affordable_length"] = affordable_new_tokens(args.budget_seconds, args.seconds_per_step)
    elif args.dry_run:
        report = dry_run()
    else:
        parser.error("pass --dry-run, or both --eval-jsonl and --graded-json")

    print(json.dumps(report, indent=2))  # noqa: T201 - CLI output is the interface
    return 0


__all__ = [
    "USD_PER_HOUR_H200",
    "Decode",
    "affordable_new_tokens",
    "bound_cuts",
    "cost_usd",
    "dry_run",
    "iid_projection",
    "main",
    "non_degenerate_groups",
    "observed_projection",
    "observed_report",
    "passing_tokens",
    "pilot_plan",
    "sensitivity_table",
    "token_histogram",
]

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
