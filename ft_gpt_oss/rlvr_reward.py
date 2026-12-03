#!/usr/bin/env python3
"""Sandboxed execution reward for Stage 2 Halo GRPO / RLVR on `ft-gpt-oss`.

Stage 1 LoRA SFT teaches the answer format; Stage 2 has to teach *behaviour*: the policy
earns ``1.0`` only when the module it writes actually passes the task's hidden checks.
This module is the bridge between a model's free-form completions and Halo's offline-GRPO
rows::

    prompt + G sampled completions  ->  rlvr_reward  ->  prompt/completions/rewards row

It scores through :mod:`ft_gpt_oss.eval_verifier`, so the reward the trainer optimises and the
number the bench reports are the same program. The grading contract is therefore:

* ``1.0`` — every hidden assertion passed.
* ``0.0`` — anything that never ran to a check verdict: no extractable block, a syntax
  error, a refused import or call, a timeout, or a harness failure.
* ``0.1`` — shaping credit, strictly bounded, for code that *executed and failed its
  checks* (``assertion_failed``, ``runtime_error``). The gap between any failure (``<= 0.1``)
  and a pass (``1.0``) stays a full order of magnitude, so the gradient always prefers
  fixing behaviour over polishing format. Shaping is opt-in (``--no-shape``) and counted
  per row, so an auditor can reproduce the pure 0/1 signal by dropping the flag.

Cheating resistance is layered. The static AST gate in the verifier refuses network,
process and eval machinery before anything runs — which is what stops a stub from calling
``sys.exit(0)`` to look like a pass. The child interpreter is the real jail: scrubbed
environment, temp-dir cwd, one thread, hard wall-clock budget, killed as a process group on
expiry. :func:`cheat_suspect` adds named, auditable heuristics for shapes that slip the gate
(monkey-patching a test framework, reaching into builtins); a suspect still runs and its
execution verdict still owns the pass reward, but it forfeits the shaping credit.

Process hygiene: a prompt group is graded in a bounded thread pool, each completion in its
own workdir and child interpreter, so a ``G=8`` group never holds more than ``max_workers``
children at once and no zombie outlives its budget (:func:`no_leaked_children` checks).

Usage as a reward hook (offline GRPO row builder)::

    python -m ft_gpt_oss.rlvr_reward \\
        --tasks data/ft_gpt_oss/grpo_prompts_tasks.jsonl \\
        --responses data/ft_gpt_oss/grpo_samples.jsonl \\
        --output data/ft_gpt_oss/grpo_rows.jsonl --report data/ft_gpt_oss/grpo_rewards.json

``--responses`` carries one ``{"id", "completions": [...]}`` row per prompt with ``G`` raw
model strings. The output row is Halo's offline-GRPO schema — ``prompt`` (message list),
``completions`` (each a one-assistant-turn message list), ``rewards`` (parallel floats) —
as :func:`halo.entrypoints.rejection_sampling.build_offline_grpo_result` writes it, so
``scripts/training/grpo/offline.py`` trains it with no translation layer. Standalone scoring
of one group is :func:`score_group`.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import subprocess
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ft_gpt_oss.eval_verifier import (
    DEFAULT_MAX_TOKENS,
    FAILURE_REASONS,
    SOLVER_SYSTEM,
    CodeBlockMissing,
    extract_code_block,
    load_tasks,
    run_task,
)

#: Reward for a fully passing completion: the one number the policy must chase.
PASS_REWARD = 1.0
#: Reward for a failing completion with no shaping credit.
FAIL_REWARD = 0.0
#: Shaping credit for code that executed and failed its checks. A tenth of a pass, so no
#: amount of format polish outranks one behaviour fix.
SHAPED_FAIL_REWARD = 0.1
#: Per-completion wall-clock budget when the caller names none.
DEFAULT_COMPLETION_TIMEOUT_S = 20.0
#: Default grading width: threads only supervise, the children do the work.
DEFAULT_MAX_WORKERS = 4

#: Verdict reasons that forfeit shaping credit: the code never ran to a check verdict
#: (nothing to credit) or was refused before it ran. Only executed-and-failed code earns 0.1.
NO_SHAPE_REASONS: frozenset[str] = frozenset(
    {
        "missing_code_block",
        "syntax_error",
        "forbidden_import",
        "forbidden_call",
        "timeout",
        "harness_error",
    }
)

#: Heuristic trip-wires for stub shapes the static gate does not cover on its own. Any hit
#: annotates the row and forfeits the shaping credit; the execution verdict owns the pass.
_CHEAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("exit_call", re.compile(r"\b(sys\s*\.\s*exit|exit|quit)\s*\(")),
    ("monkeypatch_framework", re.compile(r"\b(pytest|unittest|inspect|builtins|sys)\s*\.\s*\w+\s*=[^=]")),
    ("builtins_escape", re.compile(r"(__builtins__|vars\s*\(\s*\)\s*\.update|globals\s*\(\s*\)\s*\[)")),
    ("file_tamper", re.compile(r"""["'](result\.json|test_solution\.py|solution\.py|hidden|reference)["']""")),
)


@dataclass
class CompletionVerdict:
    """What one sampled completion earned, and every fact behind it."""

    index: int
    reward: float
    correct: bool
    shaped: bool
    failure_reason: str | None = None
    detail: str = ""
    cheat_suspect: str | None = None
    extracted_chars: int = 0
    duration_ms: float = 0.0
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        """The audit row for this completion."""
        return asdict(self)


@dataclass
class GroupReward:
    """The scored group for one prompt: ``G`` rewards aligned with ``G`` completions."""

    id: str
    rewards: list[float] = field(default_factory=list)
    verdicts: list[CompletionVerdict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """The compact group receipt: the id and its rewards."""
        return {"id": self.id, "rewards": list(self.rewards)}


def cheat_suspect(code: str) -> str | None:
    """Name the first cheating-stub shape in ``code``, or ``None``.

    Annotates only: the code still runs in the sandbox and the execution verdict owns the
    pass reward. It gates shaping credit, so an escape attempt never earns format credit.
    """
    for name, pattern in _CHEAT_PATTERNS:
        if pattern.search(code):
            return name
    return None


def _valid_python(code: str) -> bool:
    """Whether ``code`` parses as Python at all (the shaping gate)."""
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return True


def score_completion(
    task: dict[str, Any],
    completion: str,
    index: int = 0,
    *,
    enable_shaping: bool = True,
    timeout: float | None = None,
) -> CompletionVerdict:
    """Grade one raw model string against ``task`` in the execution sandbox."""
    try:
        code = extract_code_block(completion)
    except CodeBlockMissing as exc:
        return CompletionVerdict(
            index=index,
            reward=FAIL_REWARD,
            correct=False,
            shaped=False,
            failure_reason="missing_code_block",
            detail=str(exc),
        )
    suspect = cheat_suspect(code)
    result = run_task(task, code, timeout=timeout)
    if result.failure_reason is not None and result.failure_reason not in FAILURE_REASONS:
        raise ValueError(f"unknown failure reason {result.failure_reason!r} from the verifier")
    if result.correct:
        return CompletionVerdict(
            index=index,
            reward=PASS_REWARD,
            correct=True,
            shaped=False,
            cheat_suspect=suspect,
            extracted_chars=len(code),
            duration_ms=result.duration_ms,
        )
    shaped = (
        enable_shaping and _valid_python(code) and suspect is None and result.failure_reason not in NO_SHAPE_REASONS
    )
    return CompletionVerdict(
        index=index,
        reward=SHAPED_FAIL_REWARD if shaped else FAIL_REWARD,
        correct=False,
        shaped=shaped,
        failure_reason=result.failure_reason,
        detail=result.detail,
        cheat_suspect=suspect,
        extracted_chars=len(code),
        duration_ms=result.duration_ms,
        timed_out=result.timed_out,
    )


def score_group(
    task: dict[str, Any],
    completions: Sequence[str],
    *,
    enable_shaping: bool = True,
    timeout: float | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> GroupReward:
    """Grade a prompt group of ``G`` completions in parallel, order-preserving.

    Every completion runs in its own workdir and child interpreter with a hard wall-clock
    budget; the pool is bounded, so a group never holds more children than ``max_workers``.
    """
    task_id = str(task.get("task_id", "<unknown>"))
    budget = float(timeout) if timeout is not None else float(task.get("timeout_s", DEFAULT_COMPLETION_TIMEOUT_S))
    ordered: list[CompletionVerdict | None] = [None] * len(completions)
    lock = threading.Lock()

    def _grade(index: int, text: str) -> None:
        verdict = score_completion(task, text, index, enable_shaping=enable_shaping, timeout=budget)
        with lock:
            ordered[index] = verdict

    workers = max(1, min(int(max_workers), len(completions) or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_grade, index, text) for index, text in enumerate(completions)]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    verdicts = [verdict for verdict in ordered if verdict is not None]
    return GroupReward(id=task_id, rewards=[verdict.reward for verdict in verdicts], verdicts=verdicts)


def group_to_offline_grpo_row(
    prompt_messages: list[dict[str, Any]],
    completions: Sequence[str],
    rewards: Sequence[float],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack one scored group into Halo's offline-GRPO row schema.

    ``completions`` become one-assistant-turn message lists and ``rewards`` ride alongside as
    plain floats. A length mismatch raises rather than truncating: a silent zip would train
    advantages paired with the wrong completions.
    """
    if len(completions) != len(rewards):
        raise ValueError(
            f"{len(completions)} completions but {len(rewards)} rewards: each completion needs exactly one reward"
        )
    row: dict[str, Any] = {
        "prompt": [dict(turn) for turn in prompt_messages],
        "completions": [[{"role": "assistant", "content": text}] for text in completions],
        "rewards": [float(score) for score in rewards],
    }
    if extra:
        row.update(extra)
    return row


def prompt_messages(task: dict[str, Any]) -> list[dict[str, Any]]:
    """The user-facing turns for a task: its system framing and its prompt."""
    messages = task.get("messages")
    if isinstance(messages, list) and messages:
        kept = [dict(turn) for turn in messages if isinstance(turn, dict) and turn.get("role") in ("system", "user")]
        if kept:
            return kept
    prompt = task.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"task {task.get('task_id', '<unknown>')!r} has no prompt to build a group from")
    return [{"role": "system", "content": SOLVER_SYSTEM}, {"role": "user", "content": prompt}]


def build_offline_rows(
    tasks: Sequence[dict[str, Any]],
    samples: dict[str, list[str]],
    *,
    enable_shaping: bool = True,
    timeout: float | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score every sampled group and pack Halo offline-GRPO rows.

    A task with no samples is skipped and reported, never zero-padded: padding would invent
    a reward the model never earned.
    """
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    num_completions = 0
    num_passing = 0
    num_shaped = 0
    num_suspect = 0
    for task in tasks:
        task_id = str(task.get("task_id", "<unknown>"))
        group = samples.get(task_id)
        if not group:
            skipped.append(task_id)
            continue
        scored = score_group(task, group, enable_shaping=enable_shaping, timeout=timeout, max_workers=max_workers)
        extra = {
            "id": task_id,
            "task_id": task_id,
            "domain": task.get("domain"),
            "difficulty": task.get("difficulty"),
            "num_passing": sum(1 for verdict in scored.verdicts if verdict.correct),
            "num_shaped": sum(1 for verdict in scored.verdicts if verdict.shaped),
            "cheat_suspects": sorted(
                {verdict.cheat_suspect for verdict in scored.verdicts if verdict.cheat_suspect is not None}
            ),
            "failure_reasons": sorted(
                {verdict.failure_reason for verdict in scored.verdicts if verdict.failure_reason is not None}
            ),
        }
        num_completions += len(group)
        num_passing += int(extra["num_passing"])
        num_shaped += int(extra["num_shaped"])
        num_suspect += sum(1 for verdict in scored.verdicts if verdict.cheat_suspect is not None)
        rows.append(group_to_offline_grpo_row(prompt_messages(task), list(group), scored.rewards, extra=extra))
    report = {
        "num_tasks": len(tasks),
        "num_scored": len(rows),
        "num_skipped": len(skipped),
        "skipped": skipped,
        "num_completions": num_completions,
        "num_passing": num_passing,
        "num_shaped": num_shaped,
        "num_cheat_suspects": num_suspect,
        "pass_rate": round(num_passing / num_completions, 6) if num_completions else 0.0,
        "shaping": enable_shaping,
    }
    return rows, report


def no_leaked_children() -> dict[str, Any]:
    """Check that no live child of this process survived a scoring run.

    The probe (``ps``) is momentarily a child too, so its own row is filtered out, as are
    zombies — a defunct entry holds no resources and is reaped by its parent.
    """
    try:
        probe = subprocess.run(
            ["ps", "--ppid", str(os.getpid()), "-o", "pid=,stat=,cmd="],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"clean": True, "note": f"ps unavailable: {exc}"}
    live: list[list[str]] = []
    for line in probe.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 2 or "Z" in parts[1]:
            continue
        command = parts[2] if len(parts) > 2 else ""
        if "ps --ppid" in command:
            continue
        live.append(parts)
    return {"clean": not live, "live_children": live}


def read_samples(path: Path) -> dict[str, list[str]]:
    """Load ``{"id", "completions"}`` rows into ``id -> completions``."""
    samples: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
            task_id = str(row.get("id") or "")
            if not task_id:
                raise ValueError(f"{path}:{line_no} carries no id")
            completions = row.get("completions")
            if not isinstance(completions, list):
                raise ValueError(f"{path}:{line_no} carries no completions list")
            samples[task_id] = [str(text) for text in completions]
    return samples


def main(argv: Sequence[str] | None = None) -> int:
    """Score sampled groups into offline-GRPO rows and report what they earned."""
    parser = argparse.ArgumentParser(prog="python -m ft_gpt_oss.rlvr_reward", description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", type=Path, required=True, help="task records the completions answer")
    parser.add_argument("--responses", type=Path, required=True, help="one {id, completions} row per prompt")
    parser.add_argument("--output", type=Path, required=True, help="where to write the GRPO rows")
    parser.add_argument("--report", type=Path, default=None, help="optional path for the scoring report")
    parser.add_argument("--no-shape", action="store_true", help="pure 0/1 signal, no shaping credit")
    parser.add_argument("--timeout", type=float, default=None, help="per-completion wall-clock budget")
    parser.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS, help="parallel grading width")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="recorded for the audit trail")
    args = parser.parse_args(list(argv) if argv is not None else None)

    tasks = load_tasks(args.tasks)
    samples = read_samples(args.responses)
    rows, report = build_offline_rows(
        tasks,
        samples,
        enable_shaping=not args.no_shape,
        timeout=args.timeout,
        max_workers=args.workers,
    )
    report["no_zombies"] = no_leaked_children()
    report.update({"tasks": str(args.tasks), "responses": str(args.responses), "max_tokens": args.max_tokens})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    payload = json.dumps(report, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    print(payload)  # noqa: T201 - CLI output is the interface
    return 0 if report["no_zombies"]["clean"] else 1


__all__ = [
    "DEFAULT_MAX_WORKERS",
    "FAIL_REWARD",
    "NO_SHAPE_REASONS",
    "PASS_REWARD",
    "SHAPED_FAIL_REWARD",
    "CompletionVerdict",
    "GroupReward",
    "build_offline_rows",
    "cheat_suspect",
    "group_to_offline_grpo_row",
    "main",
    "no_leaked_children",
    "prompt_messages",
    "read_samples",
    "score_completion",
    "score_group",
]


if __name__ == "__main__":
    raise SystemExit(main())
