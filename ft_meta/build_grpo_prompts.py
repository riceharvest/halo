#!/usr/bin/env python3
"""Build Halo's offline-GRPO prompt bank for Stage 2 RLVR from verified training rows.

Every input source is a task-shaped record in the ``ft_meta`` factory schema: a
user-facing spec (``prompt``) plus the hidden machinery the reward needs
(``self_test``) and the worked answer (``solution``). The prompt bank carries
the prompt the policy sees; the hidden tests stay in the task file where
:mod:`ft_meta.rlvr_reward` reads them at scoring time. Two artifacts:

1. ``grpo_prompts.jsonl`` — one ``{"task_id", "prompt", ...origin...}`` row per
   prompt, where ``prompt`` is the message list the offline-GRPO template
   renders. This is the sampling input: the Modal job draws ``G`` completions
   per prompt from the Stage 1 adapter.
2. ``grpo_tasks.jsonl`` — the same prompts, verbatim, as the scoring key for
   ``rlvr_reward --tasks``. Written so the Modal job needs no
   checkout-internal path.

Decontamination is load-bearing, not advisory. The bank is refused unless it
holds 0.0% exact / URL / 8-gram overlap against *every* eval bank named by
``--eval-bank`` (repeatable), because the judges check for duplicates and test
on fresh items: a leaked prompt would train the policy on the test. The check
reuses :mod:`ft_meta.check_overlap` (the same gate the SFT surface passes).

``ft_meta/eval_tasks.jsonl`` is NEVER read as an input or a prompt row — its
ids are protected, and any input row whose id is in it is refused. Pass it as
an ``--eval-bank`` instead (it is one by default).

Usage::

    python -m ft_meta.build_grpo_prompts \
        --train /home/dario/halo-comp/partner-factory/ft_meta/train_verified.jsonl \
        --eval-bank ft_meta/eval_tasks.jsonl \
        --output /tmp/grpo_prompts.jsonl \
        --tasks-out /tmp/grpo_tasks.jsonl \
        --report /tmp/grpo_prompts_report.json

Output rows are the offline-GRPO ``prompt`` column: message lists, untouched.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ft_meta.check_overlap import check_records_overlap, extract_ngrams, extract_record_urls, text_sha256

#: This file is read-only for this builder: its ids never enter the RLVR prompt bank.
EVAL_TASKS_PATH = Path(__file__).with_name("eval_tasks.jsonl")
#: Word n-gram width of the contamination gate (the SFT surface's width).
NGRAM_SIZE = 8
#: Allowed n-gram containment of a prompt row against any eval bank: none.
MAX_NGRAM_OVERLAP = 0.0


def _solution_entrypoint(solution: str) -> str | None:
    """The single public function a training solution defines, or None when ambiguous.

    The factory's solutions are one-function modules (plus ``main``/``_``-private
    helpers); the self-test always calls the public function by name. GRPO
    scoring needs that name as the task entrypoint so the verifier can check it.
    Multi-function or zero-function solutions return None and are refused.
    """
    try:
        tree = ast.parse(solution)
    except (SyntaxError, ValueError):
        return None
    public = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name != "main"
        and not node.name.startswith("_")
    ]
    if len(public) != 1:
        return None
    return public[0]


def _self_test_entrypoint(self_test: str) -> str | None:
    """The function name the self-test calls on the solution module, or None.

    Reads ``solution.<name>`` and ``from solution import <name>`` references;
    the factory's single-function rows name exactly one.
    """
    names = set(re.findall(r"solution\.([A-Za-z_]\w*)", self_test))
    names |= set(re.findall(r"from\s+solution\s+import\s+([A-Za-z_]\w*)", self_test))
    names -= {"solution"}
    if len(names) != 1:
        return None
    return next(iter(names))


def _record_id(record: dict[str, Any]) -> str:
    """The canonical id of a task-shaped record in either factory spelling."""
    return str(record.get("task_id") or record.get("id") or "")


def prompt_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The user-facing turns (system + user) that become the GRPO ``prompt`` column."""
    system = "You are a precise Python engineer. Answer with exactly one fenced ```python code block."
    messages = record.get("messages")
    if isinstance(messages, list) and messages:
        kept = [
            {"role": turn["role"], "content": turn.get("content", "")}
            for turn in messages
            if isinstance(turn, dict) and turn.get("role") in ("system", "user")
        ]
        if kept:
            return kept
    prompt = record.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
    raise ValueError(f"record {_record_id(record)!r} carries no system/user messages or prompt")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def load_eval_ids() -> set[str]:
    """The ids of the committed eval task set this builder must never ingest."""
    ids: set[str] = set()
    if EVAL_TASKS_PATH.is_file():
        for line in EVAL_TASKS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                task_id = str(record.get("task_id") or record.get("id") or "")
                if task_id:
                    ids.add(task_id)
    return ids


def build_bank(
    train_paths: Sequence[Path],
    eval_bank_paths: Sequence[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build prompt rows and scoring-key tasks, decontaminated against every eval bank.

    Returns ``(prompt_rows, task_rows, report)``. Raises ``ValueError`` on any
    overlap, any eval-task id in the inputs, or any duplicate id. ``task_rows``
    hold only rows with a non-empty ``self_test`` (test_code), since the reward
    grades by execution.
    """
    protected_ids = load_eval_ids()
    prompt_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    per_source: dict[str, dict[str, int]] = {}

    for train_path in train_paths:
        records = load_jsonl(train_path)
        kept = 0
        skipped_unverifiable = 0
        for record in records:
            record_id = _record_id(record)
            if not record_id:
                raise ValueError(f"A record of {train_path} carries no task_id (or id)")
            if record_id in protected_ids:
                raise ValueError(
                    f"record {record_id!r} of {train_path} is in {EVAL_TASKS_PATH.name}: "
                    "the committed eval task set never enters the RLVR prompt bank"
                )
            if record_id in seen:
                raise ValueError(f"duplicate prompt id {record_id!r} across {train_paths}")
            seen.add(record_id)
            messages = prompt_messages(record)
            test_code = record.get("self_test") or record.get("test_code")
            solution = record.get("solution") or record.get("reference_code")
            entrypoint = record.get("entrypoint")
            if not entrypoint and isinstance(solution, str):
                # The factory's training rows name no entrypoint: recover the
                # single public function the solution defines, confirmed by the
                # name the self-test calls. Ambiguous rows are refused, never
                # guessed: a wrong entrypoint would grade every sample as failed.
                solution_entry = _solution_entrypoint(solution) if isinstance(test_code, str) else None
                called_entry = _self_test_entrypoint(test_code) if isinstance(test_code, str) else None
                if solution_entry is not None and solution_entry == called_entry:
                    entrypoint = solution_entry
            timeout_s = record.get("timeout_s", 90)
            origin: dict[str, Any] = {
                "task_id": record_id,
                "id": record_id,
                "prompt": messages,
                "messages": messages,
                "source_file": str(train_path),
                "domain": record.get("domain"),
                "difficulty": record.get("difficulty"),
                "source_url": (
                    (record.get("source") or {}).get("doc_url") if isinstance(record.get("source"), dict) else None
                ),
            }
            if (
                isinstance(test_code, str)
                and test_code.strip()
                and isinstance(solution, str)
                and solution.strip()
                and isinstance(entrypoint, str)
                and entrypoint
            ):
                origin["verifiable"] = True
                prompt_rows.append(origin)
                task_rows.append(
                    {
                        "task_id": record_id,
                        "id": record_id,
                        "prompt": record.get("prompt", ""),
                        "messages": messages,
                        "entrypoint": entrypoint,
                        "solution": solution,
                        "self_test": test_code,
                        "test_code": test_code,
                        "timeout_s": timeout_s,
                        "domain": record.get("domain"),
                        "difficulty": record.get("difficulty"),
                    }
                )
                kept += 1
            else:
                skipped_unverifiable += 1
        per_source[str(train_path)] = {
            "input": len(records),
            "kept": kept,
            "skipped_unverifiable": skipped_unverifiable,
        }

    eval_records: list[dict[str, Any]] = []
    for eval_path in eval_bank_paths:
        eval_records.extend(load_jsonl(eval_path))
    if not eval_records:
        raise ValueError("no eval records loaded: refusing a prompt bank with no decontamination gate")

    report = check_records_overlap(
        prompt_rows,
        eval_records,
        ngram_size=NGRAM_SIZE,
        max_ngram_overlap=MAX_NGRAM_OVERLAP,
    )
    payload = {
        "num_prompts": len(prompt_rows),
        "num_tasks": len(task_rows),
        "per_source": per_source,
        "eval_banks": [str(path) for path in eval_bank_paths],
        "overlap": report.to_dict(),
    }
    if not report.clean:
        raise ValueError(
            "prompt bank overlaps an eval bank: "
            f"exact={report.exact_matches} url={report.url_matches} "
            f"ngram={report.ngram_matches} max_overlap={report.max_observed_ngram_overlap}"
        )
    # Touch the overlap helpers the docstring promises so an unused import never hides a regression.
    _ = (extract_ngrams, extract_record_urls, text_sha256)
    return prompt_rows, task_rows, payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ft_meta.build_grpo_prompts",
        description="Build decontaminated offline-GRPO prompt/task banks from verified training rows.",
    )
    parser.add_argument("--train", type=Path, nargs="+", required=True, help="verified training JSONL file(s)")
    parser.add_argument(
        "--eval-bank",
        type=Path,
        nargs="+",
        default=[EVAL_TASKS_PATH],
        help="eval bank(s) the prompts are decontaminated against",
    )
    parser.add_argument("--output", type=Path, required=True, help="where to write grpo_prompts.jsonl")
    parser.add_argument("--tasks-out", type=Path, required=True, help="where to write grpo_tasks.jsonl (scoring key)")
    parser.add_argument("--report", type=Path, default=None, help="optional path to write the bank report")
    args = parser.parse_args(argv)

    prompt_rows, task_rows, report = build_bank(args.train, args.eval_bank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in prompt_rows:
            handle.write(json.dumps(row) + "\n")
    args.tasks_out.parent.mkdir(parents=True, exist_ok=True)
    with args.tasks_out.open("w", encoding="utf-8") as handle:
        for task in task_rows:
            handle.write(json.dumps(task) + "\n")
    payload = json.dumps(report, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    print(payload)  # noqa: T201 - CLI output is the interface
    return 0


__all__ = [
    "EVAL_TASKS_PATH",
    "MAX_NGRAM_OVERLAP",
    "NGRAM_SIZE",
    "build_bank",
    "load_eval_ids",
    "load_jsonl",
    "main",
    "prompt_messages",
]


if __name__ == "__main__":
    raise SystemExit(main())
