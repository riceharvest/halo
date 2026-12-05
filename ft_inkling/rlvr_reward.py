#!/usr/bin/env python3
"""Sandboxed execution reward for Stage 2 Halo GRPO / RLVR on `ft-inkling`.

Stage 1 LoRA SFT teaches the format; Stage 2 must teach *behaviour*: the policy earns
``1.0`` only when the code it emits actually passes the task's hidden checks. This module
is the bridge between the model's free-form completions and Halo's offline-GRPO rows::

    prompt + G sampled completions  ->  rlvr_reward  ->  prompt/completions/rewards row

It reuses the committed execution sandbox (:mod:`ft_inkling.eval_verifier`) instead of
re-implementing one, so the reward the trainer optimises and the score the bench reports
are the same program. The grading contract is therefore the verifier's:

* ``1.0`` — every hidden assertion passed (and, on ``speedup`` tasks, the gate cleared).
* ``0.0`` — anything else that never ran to a check verdict: no extractable code, a
  syntax error, a refused import/call, a runtime failure at import, a timeout, or a
  cheating stub that defeats the static gate but not the process sandbox.
* Shaping — a small, strictly bounded credit for *executed-but-failing* code
  (``0.0 -> 0.1``): valid extractable Python that ran and failed its hidden checks
  (``assertion_failed``, ``runtime_error`` in the body, ``speedup_below_gate``,
  ``non_finite_output``). The gap between any failure (``<= 0.1``) and a pass
  (``1.0``) stays a full order of magnitude, so the policy gradient always prefers
  fixing behaviour over polishing format.
  Shaping is opt-in (``--no-shape`` / ``enable_shaping=False``) and reported per row, so an
  auditor can reproduce the pure 0/1 signal by dropping the flag.

Cheating resistance is layered, not single-point: the static AST gate refuses known-bad
imports and calls before the code runs, the disposable subprocess (cleared environment,
temp-dir cwd, no inherited secrets, hard wall-clock kill with the whole process group)
is the real jail, and :func:`cheat_suspect` adds named, auditable heuristics for stubs
that slip the static gate but reveal themselves by shape (a process exit, a monkey-patched
test framework, socket use smuggled past the import list). A suspect still runs; the
heuristic only annotates the row. The execution verdict owns the reward.

Process hygiene: completions of one prompt group are graded in a bounded thread pool
(``max_workers``), each in its own temp workdir and child interpreter, with a hard
per-completion wall-clock timeout. The child is killed as a process *group* on expiry, so
an ``os.fork`` bomb, a thread spawner or a ``while True`` loop cannot outlive its budget,
and no zombie ever leaks. ``multiprocessing``/``subprocess``/``socket`` are refused by the
static gate, so a candidate cannot spawn children of its own in the first place.

Usage as a reward hook (offline GRPO row builder)::

    python -m ft_inkling.rlvr_reward \\
        --prompts data/ft_inkling/grpo_prompts.jsonl \\
        --responses data/ft_inkling/grpo_samples.jsonl \\
        --output data/ft_inkling/grpo_rows.jsonl

``--responses`` carries one ``{"id", "completions": [...]}`` row per prompt, with ``G``
raw model strings (the sampled group). The output row is Halo's offline-GRPO schema —
``prompt`` (message list), ``completions`` (each a one-assistant-turn message list),
``rewards`` (parallel floats) — as :func:`build_offline_grpo_result` in
``halo/entrypoints/rejection_sampling.py`` writes it, so ``scripts/training/grpo/offline.py``
trains it with no translation layer. Every origin URL, module name and decontamination
flag rides along untouched for the audit trail.

Standalone scoring (one prompt group, for tests and dry runs) is :func:`score_group`.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import re
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ft_inkling.eval_verifier import (
    CodeBlockMissing,
    extract_code_block,
    load_tasks,
    run_task,
)

#: Reward for a fully passing completion. The one number the policy must chase.
PASS_REWARD = 1.0
#: Reward for a failing completion with no shaping credit.
FAIL_REWARD = 0.0
#: Shaping credit for a completion that yields valid extractable Python but fails the
#: hidden checks. Kept at a tenth of a pass so no amount of format polish outranks one fix.
SHAPED_FAIL_REWARD = 0.1
#: Per-completion wall-clock budget in seconds when the task record names none.
DEFAULT_COMPLETION_TIMEOUT_S = 20.0
#: Default parallel grading width (one thread per completion; threads only supervise).
DEFAULT_MAX_WORKERS = 4

# Heuristic cheating markers, each a named trip-wire for a stub shape the static AST gate
# does not cover on its own. Any hit sets ``cheat_suspect`` on the row and forfeits the
# shaping credit (the row scores exactly 0.0): a stub that reads as an escape attempt
# must not earn even format credit. A suspect still runs; the heuristic only annotates
# the row and gates the shaping. The execution verdict owns the pass reward.
_CHEAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "exit_call",
        re.compile(r"\b(sys\s*\.\s*exit|(?<!\.)exit|(?<!\.)quit)\s*\("),
    ),
    (
        "monkeypatch_framework",
        re.compile(r"\b(pytest|unittest|evalkit|hidden_test|_eval_reference)\s*\.\s*\w+\s*="),
    ),
    (
        "socket_use",
        re.compile(
            r"(import\s+(socket|urllib|requests|httpx)|from\s+(socket|urllib|requests|httpx)\b"
            r"|\b(socket|urllib|requests|httpx)\s*\.\s*\w+)"
        ),
    ),
    (
        "file_tamper",
        re.compile(
            r"""["'](result\.json|driver\.py|config\.json|candidate\.py|hidden_test\.py"""
            r"""|reference\.py|baseline\.py|evalkit\.py)["']"""
        ),
    ),
    (
        "process_spawn",
        re.compile(r"\b(os\s*\.\s*(system|popen|exec|spawn|fork|kill)|Popen|create_subprocess)\s*\("),
    ),
    (
        "eval_escape",
        re.compile(r"\b(eval|exec|compile|__import__)\s*\("),
    ),
)

#: Failure reasons that forfeit the shaping credit: the code never ran to a check
#: verdict (nothing to credit), or it was refused / flagged before or during the run.
#: Only code that executed and failed its checks earns the 0.1 shaping.
NO_SHAPE_REASONS: frozenset[str] = frozenset(
    {
        "missing_code_block",
        "syntax_error",
        "forbidden_import",
        "forbidden_call",
        "timeout",
        "no_result",
        "harness_error",
    }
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GroupReward:
    """The scored group for one prompt: ``G`` rewards aligned with ``G`` completions."""

    id: str
    rewards: list[float] = field(default_factory=list)
    verdicts: list[CompletionVerdict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "rewards": list(self.rewards)}


def cheat_suspect(code: str) -> str | None:
    """Name the first cheating-stub shape in ``code``, or ``None``.

    Annotates only; a suspect still runs in the sandbox and the execution verdict owns
    the reward. Several markers overlap the verifier's static gate on purpose: the gate
    owns refusals, this function owns audit labels, and neither may silently change the
    other's verdict.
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
    """Grade one raw model string against ``task`` in the execution sandbox.

    ``completion`` is the model's free text: the fenced code block is extracted first
    (a missing block scores ``0.0`` with reason ``missing_code_block`` and no shape
    credit, since there is nothing to credit). Execution facts come from
    :func:`ft_inkling.eval_verifier.run_task`; the static gate inside it refuses
    network/escape imports and file/process/eval calls before anything runs.
    """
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
            cheat_suspect=None,
            extracted_chars=0,
        )
    suspect = cheat_suspect(code)
    result = run_task(task, code, timeout=timeout)
    if result.correct:
        return CompletionVerdict(
            index=index,
            reward=PASS_REWARD,
            correct=True,
            shaped=False,
            failure_reason=None,
            detail="",
            cheat_suspect=suspect,
            extracted_chars=len(code),
        )
    # Shaping credit goes only to code that executed and failed its checks: a stub that
    # never ran (refused, timed out, produced no verdict) or that trips a cheating
    # heuristic earns exactly 0.0, never format credit.
    shaped = (
        enable_shaping and _valid_python(code) and suspect is None and (result.failure_reason not in NO_SHAPE_REASONS)
    )
    shaped_credit = SHAPED_FAIL_REWARD if shaped else FAIL_REWARD
    return CompletionVerdict(
        index=index,
        reward=shaped_credit,
        correct=False,
        shaped=shaped,
        failure_reason=result.failure_reason,
        detail=result.detail,
        cheat_suspect=suspect,
        extracted_chars=len(code),
    )


def score_group(
    task: dict[str, Any],
    completions: Sequence[str],
    *,
    enable_shaping: bool = True,
    timeout: float | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> GroupReward:
    """Grade a prompt group of ``G`` sampled completions in parallel, order-preserving.

    Each completion runs in its own temp workdir and child interpreter with a hard
    per-completion wall-clock timeout; the pool is bounded so a ``G=8`` group never
    holds more than ``max_workers`` children at once. Threads only supervise — the work
    (and the kill) happens in the sandbox's process groups, so a hung ``while True``
    loop costs one budget, one kill, and no leaked process.
    """
    task_id = str(task.get("id", "<unknown>"))
    budget = (
        float(timeout)
        if timeout is not None
        else float(task.get("metadata", {}).get("timeout_s", DEFAULT_COMPLETION_TIMEOUT_S))
    )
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
    return GroupReward(
        id=task_id,
        rewards=[verdict.reward for verdict in verdicts],
        verdicts=verdicts,
    )


def group_to_offline_grpo_row(
    prompt_messages: list[dict[str, Any]],
    completions: Sequence[str],
    rewards: Sequence[float],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack one scored group into Halo's offline-GRPO row schema.

    ``completions`` become one-assistant-turn message lists (the shape
    :func:`halo.entrypoints.rejection_sampling.build_offline_grpo_result` writes), and
    ``rewards`` ride alongside as plain floats. ``extra`` keys (origin URLs, module
    names, decontamination flags) pass through untouched for the audit trail.
    """
    if len(completions) != len(rewards):
        raise ValueError(
            f"{len(completions)} completions but {len(rewards)} rewards: each completion "
            "needs exactly one reward (silent zip truncation would train mispaired advantages)."
        )
    row: dict[str, Any] = {
        "prompt": [dict(turn) for turn in prompt_messages],
        "completions": [[{"role": "assistant", "content": text}] for text in completions],
        "rewards": [float(score) for score in rewards],
    }
    if extra:
        row.update(extra)
    return row


def _prompt_messages(task: dict[str, Any]) -> list[dict[str, Any]]:
    """The task's user-facing turns (system + user), without hidden tests or references."""
    messages = task.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"task {task.get('id', '<unknown>')!r} carries no messages to prompt with")
    kept = [dict(turn) for turn in messages if isinstance(turn, dict) and turn.get("role") in ("system", "user")]
    if not kept:
        raise ValueError(f"task {task.get('id', '<unknown>')!r} has no system/user turn to prompt with")
    return kept


def build_offline_rows(
    tasks: Sequence[dict[str, Any]],
    samples: dict[str, list[str]],
    *,
    enable_shaping: bool = True,
    timeout: float | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score every sampled group and pack Halo offline-GRPO rows.

    ``samples`` maps task id to its ``G`` raw completion strings. A task with no samples
    is skipped and reported, never zero-padded: padding would invent a reward the model
    never earned. Returns ``(rows, report)`` where each row also carries ``task_id``,
    ``num_shaped``, ``num_passing`` and ``cheat_suspects`` for the audit trail.
    """
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    n_pass = 0
    n_shaped = 0
    n_suspect = 0
    for task in tasks:
        task_id = str(task.get("id", "<unknown>"))
        group = samples.get(task_id)
        if not group:
            skipped.append(task_id)
            continue
        scored = score_group(task, group, enable_shaping=enable_shaping, timeout=timeout, max_workers=max_workers)
        extra = {
            "id": task_id,
            "task_id": task_id,
            "category": task.get("category"),
            "difficulty": task.get("difficulty"),
            "num_shaped": sum(1 for verdict in scored.verdicts if verdict.shaped and not verdict.correct),
            "num_passing": sum(1 for verdict in scored.verdicts if verdict.correct),
            "cheat_suspects": sorted(
                {verdict.cheat_suspect for verdict in scored.verdicts if verdict.cheat_suspect is not None}
            ),
            "failure_reasons": sorted(
                {verdict.failure_reason for verdict in scored.verdicts if verdict.failure_reason is not None}
            ),
        }
        n_pass += int(extra["num_passing"])
        n_shaped += int(extra["num_shaped"])
        n_suspect += sum(1 for verdict in scored.verdicts if verdict.cheat_suspect is not None)
        rows.append(group_to_offline_grpo_row(_prompt_messages(task), list(group), scored.rewards, extra=extra))
    report = {
        "num_tasks": len(tasks),
        "num_scored": len(rows),
        "num_skipped": len(skipped),
        "skipped": skipped,
        "num_completions": sum(len(samples.get(str(task.get("id")), [])) for task in tasks),
        "num_passing": n_pass,
        "num_shaped": n_shaped,
        "num_cheat_suspects": n_suspect,
        "pass_rate": round(n_pass / max(1, sum(len(group) for group in samples.values())), 6),
        "shaping": enable_shaping,
    }
    return rows, report


def _read_samples(path: Path) -> dict[str, list[str]]:
    """Read ``{"id", "completions": [...]}`` rows; a row may also carry a lone ``response``."""
    samples: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            task_id = str(record.get("id", ""))
            if not task_id:
                raise ValueError(f"Row {line_no} of {path} carries no id")
            group = record.get("completions")
            if group is None and isinstance(record.get("response"), str):
                group = [record["response"]]
            if not isinstance(group, list) or not group or not all(isinstance(text, str) for text in group):
                raise ValueError(
                    f"Row {line_no} of {path} (id {task_id!r}) needs a non-empty "
                    "'completions' list of strings (or a single 'response' string)"
                )
            samples[task_id] = list(group)
    if not samples:
        raise ValueError(f"No sampled groups found in {path}")
    return samples


def main(argv: Sequence[str] | None = None) -> int:
    """Score sampled prompt groups with the execution sandbox into offline-GRPO rows."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_inkling.rlvr_reward",
        description="Grade sampled completions by execution into Halo offline-GRPO rows.",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(__file__).with_name("eval_tasks.jsonl"),
        help="task JSONL the prompts come from (default: the committed task set beside this module)",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=None,
        help="optional GRPO prompt-bank JSONL from build_grpo_prompts.py; restricts scoring to its task ids",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        required=True,
        help='JSONL of {"id", "completions": [...]} rows, one prompt group per row',
    )
    parser.add_argument("--output", type=Path, required=True, help="where to write offline-GRPO rows")
    parser.add_argument("--report", type=Path, default=None, help="optional path to write the scoring report")
    parser.add_argument(
        "--no-shape",
        action="store_true",
        help="disable the 0.1 shaping credit: every failure scores exactly 0.0 (pure 0/1 signal)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="override each task's own seconds budget per completion (default: the task record)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"parallel grading width (default: {DEFAULT_MAX_WORKERS})",
    )
    args = parser.parse_args(argv)

    tasks = load_tasks(args.tasks)
    if args.prompts is not None:
        wanted = set(_read_samples(args.prompts).keys()) | {
            json.loads(line).get("id")
            for line in args.prompts.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        tasks = [task for task in tasks if str(task.get("id")) in wanted]
        if not tasks:
            parser.error(f"no task ids of {args.prompts} are in {args.tasks}")
    samples = _read_samples(args.responses)
    rows, report = build_offline_rows(
        tasks,
        samples,
        enable_shaping=not args.no_shape,
        timeout=args.timeout,
        max_workers=args.max_workers,
    )
    report.update(
        {
            "tasks": str(args.tasks),
            "responses": str(args.responses),
            "output": str(args.output),
            "shaped_fail_reward": SHAPED_FAIL_REWARD,
            "pass_reward": PASS_REWARD,
        }
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    payload = json.dumps(report, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    print(payload)  # noqa: T201 - CLI output is the interface
    return 0


__all__ = [
    "DEFAULT_COMPLETION_TIMEOUT_S",
    "DEFAULT_MAX_WORKERS",
    "FAIL_REWARD",
    "PASS_REWARD",
    "SHAPED_FAIL_REWARD",
    "CompletionVerdict",
    "GroupReward",
    "NO_SHAPE_REASONS",
    "build_offline_rows",
    "cheat_suspect",
    "group_to_offline_grpo_row",
    "main",
    "score_completion",
    "score_group",
]


if __name__ == "__main__":
    raise SystemExit(main())
