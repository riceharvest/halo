#!/usr/bin/env python3
"""Day-4 GRPO pilot: sample, score, gate, train, and re-measure on one bank.

Offline GRPO needs `(prompt, G completions, G rewards)` rows, and this module produces and consumes
them in three steps that a shell script can bound and a receipt can audit:

``rollouts``  draw ``G`` completions per prompt at the config's own ``max_completion_length``, or one
              greedy completion for the before/after comparison, from a prompt bank produced by
              :mod:`ft_inkling.day4_pilot_bank`.
``rows``      score every group with :mod:`ft_inkling.rlvr_reward` and write Halo's offline-GRPO
              schema, then report the reward histogram and how many groups are degenerate. This is the
              gate: a bank whose groups all score alike carries no group-relative signal, and the
              script exits non-zero so the shell never pays for a training step on it.
``score``     grade a greedy pass against the same bank, for the same-protocol before/after number.

The length bound is a *training-shape* decision, not an eval cap: ``--max-new-tokens`` is the config's
``max_completion_length``, so a completion is never truncated on its way into the trainer (Halo
tokenizes completions with the tokenizer's own truncation side, which would cut a trailing code block
away). What the bound costs is reported as the number of completions that would have needed more --
measured, not assumed.

Why the pilot is small: at the measured 0.21424 s/step at batch 32, 16 prompts x G=4 at 2048 tokens is
2 batches = 14.6 minutes, and every further 8 prompts costs another 7.3. The pilot buys mechanics and
a reward histogram, not a capability jump, and says so instead of implying otherwise.

Usage (inside the Halo image, one H200)::

    python -m ft_inkling.day4_grpo_pilot rollouts --bank <bank.jsonl> --adapter <ckpt> --mode sample \\
        --max-new-tokens 2048 --group 4 --out /tmp/out/rollouts.jsonl
    python -m ft_inkling.day4_grpo_pilot rows --bank <bank.jsonl> --samples /tmp/out/rollouts.jsonl \\
        --out /tmp/out/grpo_rows.jsonl --min-groups 6
    python -m ft_inkling.day4_grpo_pilot score --bank <bank.jsonl> --answers <greedy.jsonl> --out <receipt.json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ft_inkling.day4_baseline_eval import encode, load_model, prompt_messages
from ft_inkling.stage2_plan import cost_usd

JSON = dict[str, Any]

#: Prompts per `generate` call when sampling a group. At 8 prompts x G=4 the batch is 32 sequences,
#: the shape whose 0.21424 s/step was measured; a bigger call raises the prefill logits spike without
#: buying step throughput.
PROMPTS_PER_CALL = 8
#: The pilot's own gate: below this many non-degenerate groups the objective has nothing to weight.
DEFAULT_MIN_GROUPS = 6


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)  # noqa: T201 - job progress goes to the log


def load_bank(path: Path) -> list[JSON]:
    """Read a prompt bank: one task-shaped row per prompt."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} holds no tasks")
    return rows


def load_generation(path: Path) -> list[JSON]:
    """Read a generation receipt: one row per prompt (or per completion) with its text."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} holds no generations")
    return rows


#: Files a resumed adapter needs, and the SFT trainer's own state files a fresh GRPO run must not inherit.
ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "chat_template.jinja",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
)
#: The SFT run's optimizer/scheduler/RNG state. Inheriting them would continue a finished cosine schedule
#: at its final (near-zero) learning rate under an optimizer built for a different objective.
DROPPED_STATE_FILES = ("optimizer.pt", "scheduler.pt", "rng_state.pth")


def stage_adapter(source: Path, destination: Path) -> JSON:
    """Copy an adapter for a *weight-only* resume: the weights and the tokenizer, none of the SFT optimizer.

    The trainer's resume path needs `trainer_state.json` (Halo treats it as the save's completeness
    marker, transformers reads the step count from it), so it is written fresh with the step and epoch
    counters at zero: the GRPO run continues the *weights* and nothing else. Every copied and dropped
    name is reported, so a receipt says exactly what the resumed run inherited.
    """
    import shutil  # noqa: PLC0415

    weights = [name for name in ("adapter_model.safetensors", "adapter_model.bin") if (source / name).is_file()]
    if not weights:
        raise ValueError(f"{source} holds no adapter weights; nothing to resume from")
    if not (source / "adapter_config.json").is_file():
        raise ValueError(f"{source} holds no adapter_config.json; PEFT cannot rebuild the adapter")
    destination.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in ADAPTER_FILES:
        origin = source / name
        if origin.is_file():
            shutil.copy2(origin, destination / name)
            copied.append(name)
    dropped = [name for name in DROPPED_STATE_FILES if (source / name).is_file()]
    state_path = source / "trainer_state.json"
    reset = False
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["global_step"] = 0
        state["epoch"] = 0.0
        state["log_history"] = []
        state["max_steps"] = 0
        state["best_model_checkpoint"] = None
        (destination / "trainer_state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        copied.append("trainer_state.json")
        reset = True
    return {
        "source": str(source),
        "destination": str(destination),
        "copied": copied,
        "dropped_state": dropped,
        "trainer_state_reset": reset,
        "note": "weights-only resume: the SFT optimizer, scheduler and RNG state are not inherited",
    }


def generate_chunks(
    model: Any,
    tokenizer: Any,
    tasks: Sequence[JSON],
    *,
    max_new_tokens: int,
    group: int,
    temperature: float,
    per_call: int = PROMPTS_PER_CALL,
) -> tuple[list[JSON], float]:
    """Draw `group` completions per prompt (or one, when `group` is 1): one row per prompt, plus decode seconds."""
    import torch  # noqa: PLC0415

    rows: list[JSON] = []
    decode_seconds = 0.0
    for start in range(0, len(tasks), per_call):
        chunk = list(tasks[start : start + per_call])
        texts = [
            tokenizer.apply_chat_template(prompt_messages(task), tokenize=False, add_generation_prompt=True)
            for task in chunk
        ]
        encoded = encode(tokenizer, texts)
        prompt_len = int(encoded["input_ids"].shape[1])
        started = time.time()
        with torch.no_grad():
            out = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=group > 1,
                temperature=temperature,
                num_return_sequences=group,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        wall = time.time() - started
        decode_seconds += wall
        decoded = tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
        counts = [int((row != tokenizer.pad_token_id).sum()) for row in out[:, prompt_len:]]
        for index, task in enumerate(chunk):
            span = slice(index * group, (index + 1) * group)
            rows.append(
                {
                    "id": str(task["id"]),
                    "max_new_tokens": max_new_tokens,
                    "group": group,
                    "completions": decoded[span],
                    "new_tokens": counts[span],
                    "hit_cap": [count >= max_new_tokens for count in counts[span]],
                    "wall_seconds": round(wall, 2),
                    "batch": len(chunk) * group,
                }
            )
        _say(f"  {len(rows)}/{len(tasks)} prompts, {len(chunk) * group} sequences in {wall:.0f}s")
    return rows, decode_seconds


def reward_histogram(rows: Sequence[JSON]) -> JSON:
    """The reward distribution and how many groups can carry gradient, from the row set itself."""
    histogram: dict[str, int] = {}
    degenerate = 0
    for row in rows:
        rewards = [float(value) for value in row["rewards"]]
        for value in rewards:
            histogram[str(value)] = histogram.get(str(value), 0) + 1
        if len(set(rewards)) == 1:
            degenerate += 1
    return {
        "num_groups": len(rows),
        "num_completions": sum(len(row["rewards"]) for row in rows),
        "reward_histogram": dict(sorted(histogram.items())),
        "degenerate_groups": degenerate,
        "non_degenerate_groups": len(rows) - degenerate,
        "degenerate_fraction": round(degenerate / max(1, len(rows)), 4),
        "gradient_sequences": sum(len(row["rewards"]) for row in rows if len(set(row["rewards"])) > 1),
    }


def build_rows(
    bank: Sequence[JSON], generation: Sequence[JSON], *, enable_shaping: bool = True
) -> tuple[list[JSON], JSON]:
    """Score every sampled group and pack Halo's offline-GRPO rows."""
    from ft_inkling.rlvr_reward import build_offline_rows  # noqa: PLC0415 - the sandbox is the expensive import

    samples = {str(row["id"]): [str(text) for text in row["completions"]] for row in generation}
    rows, report = build_offline_rows(bank, samples, enable_shaping=enable_shaping)
    return rows, {**report, **reward_histogram(rows)}


def score_answers(bank: Sequence[JSON], answers: Sequence[JSON]) -> JSON:
    """Grade one greedy pass against the bank: the before/after number, same protocol on both sides."""
    from ft_inkling.eval_verifier import grade_response  # noqa: PLC0415

    by_id = {str(task["id"]): task for task in bank}
    rows: list[JSON] = []
    for answer in answers:
        task = by_id.get(str(answer["id"]))
        if task is None:
            raise ValueError(f"answer for {answer['id']!r} has no task in the bank")
        text = answer["completions"][0] if isinstance(answer.get("completions"), list) else answer.get("response", "")
        verdict = grade_response(task, str(text))
        rows.append(
            {
                "id": str(answer["id"]),
                "correct": bool(verdict.correct),
                "failure_reason": verdict.failure_reason,
                "new_tokens": (answer.get("new_tokens") or [None])[0],
            }
        )
    passed = sum(1 for row in rows if row["correct"])
    reasons: dict[str, int] = {}
    for row in rows:
        if row["correct"]:
            continue
        reasons[str(row["failure_reason"])] = reasons.get(str(row["failure_reason"]), 0) + 1
    return {
        "num_tasks": len(rows),
        "num_passing": passed,
        "pass_rate": round(passed / max(1, len(rows)), 4),
        "failure_reasons": dict(sorted(reasons.items())),
        "rows": rows,
    }


def cmd_rollouts(args: argparse.Namespace) -> int:
    """Draw completions from one bank with one adapter and write the receipt."""
    bank = load_bank(args.bank)
    model, tokenizer, recipe = load_model(args.adapter)
    _say(f"{args.mode} rollouts: {len(bank)} prompts, G={args.group}, cap {args.max_new_tokens} new tokens")
    rows, decode_seconds = generate_chunks(
        model,
        tokenizer,
        bank,
        max_new_tokens=args.max_new_tokens,
        group=args.group,
        temperature=float(recipe["temperature"]),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    all_tokens = [count for row in rows for count in row["new_tokens"]]
    payload = {
        "mode": args.mode,
        "adapter": args.adapter,
        "bank": str(args.bank),
        "max_new_tokens": args.max_new_tokens,
        "group": args.group,
        "decode_recipe": recipe,
        "prompts": len(rows),
        "sequences": sum(len(row["completions"]) for row in rows),
        "hit_cap_sequences": sum(sum(1 for flag in row["hit_cap"] if flag) for row in rows),
        "completion_tokens_min": min(all_tokens),
        "completion_tokens_median": sorted(all_tokens)[len(all_tokens) // 2],
        "completion_tokens_max": max(all_tokens),
        "decode_seconds": round(decode_seconds, 1),
        "decode_cost_usd": round(cost_usd(decode_seconds), 4),
    }
    (args.out.with_suffix(".json")).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _say(json.dumps(payload, indent=2))
    return 0


def cmd_rows(args: argparse.Namespace) -> int:
    """Score the sampled groups and gate on how much group-relative signal they carry."""
    bank = load_bank(args.bank)
    generation = load_generation(args.samples)
    rows, report = build_rows(bank, generation, enable_shaping=not args.no_shape)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    # The trainer reads only the groups that carry signal. Halo's `drop_degenerate_groups` would drop the
    # rest anyway; writing them out means the file the trainer reads is the set the gate approved, and an
    # eval slice of it cannot land on an all-alike group and abort the run.
    live = [row for row in rows if len(set(row["rewards"])) > 1]
    train_out = args.train_out or args.out.with_name(args.out.stem + ".train.jsonl")
    with train_out.open("w", encoding="utf-8") as handle:
        for row in live:
            handle.write(json.dumps(row) + "\n")
    report["train_rows_written"] = len(live)
    report["train_out"] = str(train_out)
    (args.out.with_suffix(".report.json")).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _say(json.dumps(report, indent=2))
    if report["num_scored"] < args.min_groups or report["non_degenerate_groups"] < args.min_groups:
        _say(
            f"GATE FAILED: {report['non_degenerate_groups']} non-degenerate groups and "
            f"{report['num_scored']} scored groups, threshold {args.min_groups}. The objective would weight "
            "too few sequences to move anything; not training."
        )
        return 3
    _say(f"gate passed: {report['non_degenerate_groups']} non-degenerate groups of {report['num_scored']}")
    return 0


def cmd_stage_adapter(args: argparse.Namespace) -> int:
    """Stage the Stage-1 adapter for a weights-only GRPO resume."""
    receipt = stage_adapter(args.source, args.destination)
    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _say(json.dumps(receipt, indent=2))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """Grade one greedy pass: the before/after number, same decode protocol on both sides."""
    bank = load_bank(args.bank)
    receipt = score_answers(bank, load_generation(args.answers))
    receipt.update({"labelled": args.label, "bank": str(args.bank), "answers": str(args.answers)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _say(json.dumps({key: receipt[key] for key in ("labelled", "num_tasks", "num_passing", "pass_rate")}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: sample, score and gate the Stage-2 pilot."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_inkling.day4_grpo_pilot",
        description="Stage-2 offline-GRPO pilot: rollouts, reward rows, and the before/after comparison.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    rollouts = sub.add_parser("rollouts", help="draw completions from a prompt bank")
    rollouts.add_argument("--bank", type=Path, required=True)
    rollouts.add_argument("--adapter", required=True)
    rollouts.add_argument("--mode", choices=("sample", "greedy"), default="sample")
    rollouts.add_argument("--group", type=int, default=4)
    rollouts.add_argument("--max-new-tokens", type=int, default=2048)
    rollouts.add_argument("--out", type=Path, required=True)
    rollouts.set_defaults(func=cmd_rollouts)

    rows = sub.add_parser("rows", help="score sampled groups into offline-GRPO rows")
    rows.add_argument("--bank", type=Path, required=True)
    rows.add_argument("--samples", type=Path, required=True)
    rows.add_argument("--out", type=Path, required=True)
    rows.add_argument("--min-groups", type=int, default=DEFAULT_MIN_GROUPS)
    rows.add_argument("--train-out", type=Path, default=None, help="where the non-degenerate rows go")
    rows.add_argument("--no-shape", action="store_true", help="score pure 0/1, dropping the 0.1 shaping credit")
    rows.set_defaults(func=cmd_rows)

    stage = sub.add_parser("stage-adapter", help="copy an adapter for a weights-only resume")
    stage.add_argument("--source", type=Path, required=True)
    stage.add_argument("--destination", type=Path, required=True)
    stage.add_argument("--receipt", type=Path, default=None)
    stage.set_defaults(func=cmd_stage_adapter)

    score = sub.add_parser("score", help="grade a greedy pass against the bank")
    score.add_argument("--bank", type=Path, required=True)
    score.add_argument("--answers", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--label", default="")
    score.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return int(args.func(args))


__all__ = [
    "DEFAULT_MIN_GROUPS",
    "PROMPTS_PER_CALL",
    "build_rows",
    "generate_chunks",
    "main",
    "reward_histogram",
    "score_answers",
    "stage_adapter",
]

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
