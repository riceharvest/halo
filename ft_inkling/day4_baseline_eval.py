#!/usr/bin/env python3
"""Day-4 H200 job: finish the Stage-1 baseline ceiling and measure the rollout shape Stage 2 must live in.

Two questions, one paid H200-hour apiece if split, so they share one job:

1. **The honest ceiling.** Night 3 graded 48 of 50 tasks at a 6144-token cap: 30 passed, 18 scored
   ``missing_code_block`` and every one of those 18 had hit the cap. The 62.5 % is therefore a
   statement about truncation, not about capability, and the only way to say what the adapter can do
   is to re-generate the tasks that were cut -- plus the two that never generated -- at a longer
   bound. This script does that at the longest bound the wall-clock budget affords, and reports how
   many are still capped at whatever length it reached. The 29 answers that already fit are carried
   over from night 3 rather than regenerated: same verifier, same protocol, no new GPU time.

2. **The rollout shape.** Offline GRPO's cost is entirely the sampling loop (`transformers.generate`,
   because no pinned engine serves Inkling 2), and night 3 measured 12 sequences per 18.6 minutes at
   batch 12. Whether batch 32 buys throughput or only costs the same total decides if Stage 2 can
   happen at all. This script measures it with per-step timestamps, ``do_sample``/``temperature``
   taken from the model's own ``generation_config.json``, and prints the arithmetic both ways.

Wall clock is the budget: every phase is bounded by ``--wall-budget-seconds`` measured from process
start, so the job cannot outrun its allowance, and a phase whose useful work does not fit is skipped
with the arithmetic that says why rather than half-run.

Usage (inside the Halo image, one H200)::

    python -m ft_inkling.day4_baseline_eval \\
        --prior-jsonl /outputs/evals/ft-inkling-day4/inputs/stage1_eval50_full_decode.jsonl \\
        --prior-graded /outputs/evals/ft-inkling-day4/inputs/stage1_eval_graded.json \\
        --adapter /outputs/checkpoints/ft-inkling-sft-lora-v2/inkling2-mini-sft-lora-v2/checkpoint-30 \\
        --out /tmp/out --wall-budget-seconds 2100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ft_inkling.eval_verifier import grade_response, load_tasks
from ft_inkling.stage2_plan import (
    Decode,
    affordable_new_tokens,
    cost_usd,
    iid_projection,
    observed_projection,
    pilot_plan,
)

JSON = dict[str, Any]

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
#: Night-3 settings, kept identical so the two passes are comparable: greedy, this cap, one pass.
NIGHT3_MAX_NEW = 6144
#: Prompt truncation night 3 used; the bank's longest prompt is ~3.4k characters, so it never cuts.
PROMPT_MAX_LENGTH = 4096
#: Seconds held back from the eval phase for grading, merging and the receipt.
RESERVE_SECONDS = 240.0


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)  # noqa: T201 - job progress goes to the log


class StepClock:
    """Record the wall clock after every decode step so one call yields a step cost, not one estimate.

    HuggingFace calls a ``StoppingCriteria`` once per generated token with the full ``input_ids``, so
    the time series it accumulates separates prefill from decode, shows whether the step cost drifts
    as the KV cache grows, and lets a call stop at a wall-clock bound instead of running to
    ``max_new_tokens`` past the job's allowance.
    """

    def __init__(self, budget_seconds: float, started: float) -> None:
        self.budget_seconds = budget_seconds
        self.started = started
        self.samples: list[tuple[int, float]] = []

    def record(self, prompt_len: int, seq_len: int) -> bool:
        """Note the clock at this step and say whether the budget is spent."""
        elapsed = time.time() - self.started
        self.samples.append((seq_len - prompt_len, elapsed))
        return elapsed > self.budget_seconds

    def steady_seconds_per_step(self, tail_fraction: float = 0.75) -> float:
        """Mean step cost over the tail of the call, where prefill and cache growth are behind it."""
        if len(self.samples) < 4:
            raise RuntimeError(f"only {len(self.samples)} decode steps recorded; too few for a step cost")
        keep = max(2, int(len(self.samples) * tail_fraction))
        (steps_a, time_a), (steps_b, time_b) = self.samples[-keep], self.samples[-1]
        if steps_b <= steps_a:
            raise RuntimeError("decode steps did not advance; the step cost is not measurable")
        return (time_b - time_a) / (steps_b - steps_a)


def wall_stop(clock: StepClock, prompt_len: int) -> Any:
    """A ``StoppingCriteria`` that feeds ``clock`` and stops the batch when the budget is spent."""
    from transformers import StoppingCriteria  # noqa: PLC0415 - keeps this module importable without transformers

    class WallBudgetStop(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            return clock.record(prompt_len, int(input_ids.shape[1]))

    return WallBudgetStop()


def prompt_messages(task: JSON) -> list[JSON]:
    """The task's user-facing turns, the same selection the night-3 eval made."""
    messages = task.get("messages")
    if messages:
        return [dict(turn) for turn in messages if turn.get("role") in ("system", "user")]
    return [{"role": "user", "content": str(task.get("prompt", ""))}]


def load_model(adapter: str) -> tuple[Any, Any, JSON]:
    """Base model at bf16 on the visible GPU plus the Stage-1 adapter, and the decode recipe to sample with."""
    import torch  # noqa: PLC0415 - GPU-only dependency, kept out of the module import
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    _say("loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    _say("loading base model (bf16, cuda)...")
    base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")
    _say(f"loading adapter {adapter}...")
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()

    generation = getattr(model, "generation_config", None)
    recipe = {
        "source": "the model's generation_config.json",
        "do_sample": bool(getattr(generation, "do_sample", False)),
        "temperature": float(getattr(generation, "temperature", 1.0) or 1.0),
        "top_p": getattr(generation, "top_p", None),
        "top_k": getattr(generation, "top_k", None),
    }
    if not recipe["do_sample"]:
        raise RuntimeError(
            "the model's generation_config does not sample (`do_sample: false`), so a group would hold "
            f"one repeated greedy string: {recipe}"
        )
    _say(f"rollout decode recipe: {json.dumps(recipe)}")
    return model, tokenizer, recipe


def encode(tokenizer: Any, texts: Sequence[str]) -> Any:
    """Left-padded batch encoding at night 3's prompt budget."""
    return tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=PROMPT_MAX_LENGTH).to(
        "cuda"
    )


def measure_prefill(model: Any, tokenizer: Any, texts: Sequence[str]) -> float:
    """Seconds to encode the batch and emit one token: the part a per-token step cost must not include."""
    import torch  # noqa: PLC0415

    encoded = encode(tokenizer, texts)
    torch.cuda.synchronize()
    started = time.time()
    with torch.no_grad():
        model.generate(**encoded, max_new_tokens=1, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize()
    return time.time() - started


def throughput_probe(
    model: Any,
    tokenizer: Any,
    tasks: Sequence[JSON],
    *,
    num_prompts: int,
    group: int,
    budget_seconds: float,
    recipe: JSON,
) -> JSON:
    """Time `num_prompts x group` sampled completions at one decode bound, with per-step timestamps."""
    import torch  # noqa: PLC0415

    chosen = list(tasks[:num_prompts])
    texts = [
        tokenizer.apply_chat_template(prompt_messages(task), tokenize=False, add_generation_prompt=True)
        for task in chosen
    ]
    batch = len(texts) * group
    _say(f"throughput probe: {len(texts)} prompts x G={group} = {batch} sequences, cap {NIGHT3_MAX_NEW} tokens")

    prefill_seconds = measure_prefill(model, tokenizer, texts)
    torch.cuda.reset_peak_memory_stats()
    encoded = encode(tokenizer, texts)
    prompt_len = int(encoded["input_ids"].shape[1])
    clock = StepClock(budget_seconds, time.time())
    with torch.no_grad():
        out = model.generate(
            **encoded,
            max_new_tokens=NIGHT3_MAX_NEW,
            do_sample=True,
            temperature=recipe["temperature"],
            num_return_sequences=group,
            pad_token_id=tokenizer.pad_token_id,
            stopping_criteria=[wall_stop(clock, prompt_len)],
        )
    torch.cuda.synchronize()
    wall = time.time() - clock.started
    steps = int(out.shape[1]) - prompt_len
    decode = Decode(
        batch=batch, new_tokens=max(1, steps), wall_seconds=wall, prefill_seconds=min(prefill_seconds, wall * 0.99)
    )
    s_step = clock.steady_seconds_per_step()
    extrapolated = NIGHT3_MAX_NEW * s_step
    stride = max(1, len(clock.samples) // 20)
    return {
        "decode_recipe": recipe,
        "prompts": len(texts),
        "group": group,
        "batch": batch,
        "cap_new_tokens": NIGHT3_MAX_NEW,
        "steps_completed": steps,
        "stopped_at_wall_budget": steps < NIGHT3_MAX_NEW,
        "wall_seconds": round(wall, 3),
        "prefill_seconds": round(prefill_seconds, 3),
        "seconds_per_step_steady": round(s_step, 5),
        "measured": decode.to_dict(),
        "extrapolated_full_cap_seconds": round(extrapolated, 2),
        "extrapolated_full_cap_cost_usd": round(cost_usd(extrapolated), 4),
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "tokens_per_second_measured": round((batch * steps) / wall, 3),
        "sequences_per_minute_measured": round(batch / (wall / 60.0), 4),
        "tokens_per_second_at_full_cap": round((batch * NIGHT3_MAX_NEW) / extrapolated, 3),
        "sequences_per_minute_at_full_cap": round(batch / (extrapolated / 60.0), 4),
        "step_times": [(step, round(elapsed, 3)) for step, elapsed in clock.samples[::stride]],
    }


def length_pass(
    model: Any, tokenizer: Any, tasks: Sequence[JSON], *, max_new_tokens: int, budget_seconds: float
) -> tuple[list[JSON], JSON]:
    """Re-generate `tasks` greedily at `max_new_tokens`, one lockstep call, graded as it goes.

    Greedy and one pass, exactly night 3's protocol, so a row that passes here passed under the same
    decision rule and the two passes are comparable row by row.
    """
    import torch  # noqa: PLC0415

    texts = [
        tokenizer.apply_chat_template(prompt_messages(task), tokenize=False, add_generation_prompt=True)
        for task in tasks
    ]
    _say(f"length pass: {len(texts)} tasks at max_new_tokens={max_new_tokens}, budget {budget_seconds:.0f}s")
    encoded = encode(tokenizer, texts)
    prompt_len = int(encoded["input_ids"].shape[1])
    clock = StepClock(budget_seconds, time.time())
    with torch.no_grad():
        out = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            stopping_criteria=[wall_stop(clock, prompt_len)],
        )
    torch.cuda.synchronize()
    wall = time.time() - clock.started
    steps = int(out.shape[1]) - prompt_len
    answers = tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
    new_tokens = [int((row != tokenizer.pad_token_id).sum()) for row in out[:, prompt_len:]]
    stopped = steps < max_new_tokens
    rows: list[JSON] = []
    for task, answer, count in zip(tasks, answers, new_tokens, strict=True):
        graded = grade_response(task, answer, timeout=None).to_dict()
        rows.append(
            {
                "id": str(task["id"]),
                "max_new_tokens": max_new_tokens,
                "new_tokens": count,
                "hit_cap": count >= max_new_tokens,
                "stopped_at_wall_budget": stopped,
                "correct": bool(graded["correct"]),
                "failure_reason": graded.get("failure_reason"),
                "detail": (graded.get("detail") or "")[:300],
                "response": answer,
            }
        )
        _say(f"  {task['id']}: {'PASS' if graded['correct'] else graded.get('failure_reason')} at {count} tokens")
    receipt = {
        "tasks": len(tasks),
        "max_new_tokens": max_new_tokens,
        "wall_budget_seconds": budget_seconds,
        "wall_seconds": round(wall, 3),
        "steps_completed": steps,
        "stopped_at_wall_budget": stopped,
        "num_passing": sum(1 for row in rows if row["correct"]),
        "num_hit_cap": sum(1 for row in rows if row["hit_cap"]),
        "cost_usd": round(cost_usd(wall), 4),
    }
    return rows, receipt


def select_redo(tasks: Sequence[JSON], prior_rows: Sequence[JSON], graded_ids: set[str]) -> list[JSON]:
    """The tasks to re-generate: the ones night 3 never graded, plus those that hit its cap."""
    capped = {str(row["id"]) for row in prior_rows if row.get("hit_cap")}
    redo = {str(task["id"]) for task in tasks if str(task["id"]) not in graded_ids or str(task["id"]) in capped}
    return [task for task in tasks if str(task["id"]) in redo]


def merge_bank(
    prior_rows: Sequence[JSON], prior_graded: JSON, regenerated: Sequence[JSON], max_new_tokens: int
) -> JSON:
    """One 50-task table: night 3's verdicts for the rows that fit, this job's for the ones it redid."""
    verdicts = {str(row["task_id"]): row for row in prior_graded["per_task"]}
    redone = {str(row["id"]) for row in regenerated}
    merged: list[JSON] = []
    for row in prior_rows:
        task_id = str(row["id"])
        verdict = verdicts.get(task_id)
        if task_id in redone or verdict is None:
            continue
        merged.append(
            {
                "id": task_id,
                "max_new_tokens": NIGHT3_MAX_NEW,
                "new_tokens": int(row["new_tokens"]),
                "hit_cap": bool(row.get("hit_cap")),
                "correct": bool(verdict["correct"]),
                "failure_reason": verdict.get("failure_reason"),
                "source": "night3-6144",
            }
        )
    for row in regenerated:
        carried = {key: row[key] for key in ("id", "max_new_tokens", "new_tokens", "hit_cap", "correct")}
        merged.append({**carried, "failure_reason": row.get("failure_reason"), "source": "day4-regen"})
    merged.sort(key=lambda item: item["id"])
    passed = sum(1 for item in merged if item["correct"])
    return {
        "num_tasks": len(merged),
        "num_passing": passed,
        "pass_rate": round(passed / max(1, len(merged)), 4),
        "num_capped": sum(1 for item in merged if item["hit_cap"]),
        "capped_task_ids": [item["id"] for item in merged if item["hit_cap"]],
        "regen_max_new_tokens": max_new_tokens,
        "protocol": (
            f"greedy (do_sample=False), one pass, prompt truncated at {PROMPT_MAX_LENGTH}; "
            f"night-3 rows at {NIGHT3_MAX_NEW} new tokens, re-generated rows at {max_new_tokens}"
        ),
        "rows": merged,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: finish the baseline ceiling and measure the rollout shape inside one wall-clock budget."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_inkling.day4_baseline_eval",
        description="Day-4 ft-inkling baseline: the honest ceiling and the Stage-2 rollout shape, one job.",
    )
    parser.add_argument("--tasks", type=Path, default=Path("ft_inkling/eval_tasks.jsonl"))
    parser.add_argument("--prior-jsonl", type=Path, required=True, help="night-3 full-decode JSONL")
    parser.add_argument("--prior-graded", type=Path, required=True, help="night-3 graded receipt")
    parser.add_argument("--adapter", required=True, help="Stage-1 adapter directory to load")
    parser.add_argument("--out", type=Path, default=Path("/tmp/out"))
    parser.add_argument("--wall-budget-seconds", type=float, default=2100.0, help="GPU work, load included")
    parser.add_argument("--probe-seconds", type=float, default=600.0)
    parser.add_argument("--probe-prompts", type=int, default=8)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument(
        "--seconds-per-step",
        type=float,
        default=None,
        help="a step cost measured by an earlier job; with it the throughput probe is skipped",
    )
    parser.add_argument(
        "--length-tokens",
        type=int,
        default=None,
        help="force the length pass to this bound instead of the longest the budget affords (still budget-capped)",
    )
    args = parser.parse_args(argv)

    import torch  # noqa: F401, PLC0415 - the import is the "is this the image?" check

    started = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args.tasks)
    prior_rows = [json.loads(line) for line in args.prior_jsonl.read_text().splitlines() if line.strip()]
    prior_graded = json.loads(args.prior_graded.read_text())
    graded_ids = {str(row["task_id"]) for row in prior_graded["per_task"]}
    to_redo = select_redo(tasks, prior_rows, graded_ids)
    _say(f"eval bank {len(tasks)}; night-3 graded {len(graded_ids)}; re-generating {len(to_redo)}")

    model, tokenizer, recipe = load_model(args.adapter)
    _say(f"loaded in {time.time() - started:.0f}s")

    probe_seconds = min(args.probe_seconds, max(120.0, args.wall_budget_seconds * 0.35))
    if args.seconds_per_step is not None:
        probe = {
            "skipped": True,
            "reason": "a step cost measured by an earlier job on the same shape",
            "seconds_per_step_steady": args.seconds_per_step,
        }
        _say(f"throughput probe skipped, pricing at {args.seconds_per_step} s/step")
    else:
        probe = throughput_probe(
            model,
            tokenizer,
            tasks,
            num_prompts=args.probe_prompts,
            group=args.group,
            budget_seconds=probe_seconds,
            recipe=recipe,
        )
        _say(json.dumps({key: probe[key] for key in probe if key != "step_times"}, indent=2))

    remaining = args.wall_budget_seconds - (time.time() - started) - RESERVE_SECONDS
    affordable = affordable_new_tokens(remaining, probe["seconds_per_step_steady"])
    if args.length_tokens is not None:
        fits = remaining / probe["seconds_per_step_steady"] >= args.length_tokens
        affordable = {
            **affordable,
            "affordable": fits,
            "tokens": args.length_tokens if fits else 0,
            "reason": (
                f"forced to {args.length_tokens} tokens by --length-tokens; {remaining:.0f}s affords "
                f"{remaining / probe['seconds_per_step_steady']:.0f}"
            ),
        }
    _say(f"length-pass arithmetic: {json.dumps(affordable)}")

    regenerated: list[JSON] = []
    pass_receipt: JSON = {"skipped": True, "reason": affordable["reason"]}
    if affordable["affordable"]:
        regenerated, pass_receipt = length_pass(
            model, tokenizer, to_redo, max_new_tokens=int(affordable["tokens"]), budget_seconds=remaining
        )
    else:
        _say(f"length pass skipped: {affordable['reason']}")

    regen_length = int(affordable["tokens"] or NIGHT3_MAX_NEW)
    merged = merge_bank(prior_rows, prior_graded, regenerated, regen_length)
    s_step = probe["seconds_per_step_steady"]
    tracking = s_step * 32 / 12
    pilots = {
        "g4x16_at_2048_batch32_flat_step": pilot_plan(
            tasks=16, group=4, batch=32, new_tokens=2048, seconds_per_step=s_step, load_seconds=0.0
        ),
        "g4x16_at_2048_batch32_tracking_step": pilot_plan(
            tasks=16, group=4, batch=32, new_tokens=2048, seconds_per_step=tracking, load_seconds=0.0
        ),
        "g4x32_at_6144_batch32_flat_step": pilot_plan(
            tasks=32, group=4, batch=32, new_tokens=6144, seconds_per_step=s_step, load_seconds=0.0
        ),
        "g4x32_at_6144_batch32_tracking_step": pilot_plan(
            tasks=32, group=4, batch=32, new_tokens=6144, seconds_per_step=tracking, load_seconds=0.0
        ),
    }
    flags = [bool(row["correct"]) for row in merged["rows"]]
    receipt: JSON = {
        "job": "ft-inkling day4 baseline",
        "base_model": BASE_MODEL,
        "adapter": args.adapter,
        "rollout_decode_recipe": recipe,
        "wall_seconds_total": round(time.time() - started, 1),
        "throughput_probe": probe,
        "length_pass": pass_receipt,
        "merged_bank": {key: value for key, value in merged.items() if key != "rows"},
        "degenerate_projection": {
            "greedy_is_rate": observed_projection(flags, args.group),
            "iid_at_observed_pass_rate": iid_projection(merged["pass_rate"], args.group, len(flags)),
        },
        "pilot_costs": pilots,
    }
    (args.out / "throughput_probe.json").write_text(json.dumps(probe, indent=2) + "\n", encoding="utf-8")
    (args.out / "stage1_eval50_merged.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    with (args.out / "stage1_eval50_merged.jsonl").open("w", encoding="utf-8") as handle:
        for row in merged["rows"]:
            handle.write(json.dumps(row) + "\n")
    with (args.out / "stage1_eval50_regen.jsonl").open("w", encoding="utf-8") as handle:
        for row in regenerated:
            handle.write(json.dumps(row) + "\n")
    (args.out / "day4_baseline_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _say("=== RECEIPT ===")
    _say(
        json.dumps(
            {
                "merged": receipt["merged_bank"],
                "length_pass": receipt["length_pass"],
                "pilot_costs_usd": {name: plan["cost_usd"] for name, plan in pilots.items()},
            },
            indent=2,
        )
    )
    _say(f"total wall {receipt['wall_seconds_total']}s = ${cost_usd(receipt['wall_seconds_total']):.2f}")
    return 0


__all__ = ["StepClock", "length_pass", "main", "merge_bank", "select_redo", "throughput_probe"]

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
