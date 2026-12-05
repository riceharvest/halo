#!/usr/bin/env python3
"""Build Halo's offline-GRPO prompt bank for Stage 2 RLVR from verified training JSONL.

Every input source is a task-shaped record — a user-facing prompt (``messages``), plus
the hidden machinery the reward needs (``metadata.hidden_test``, ``metadata.reference_code``).
The prompt bank carries the prompt the policy sees; the hidden tests stay in the task
file where :mod:`ft_inkling.rlvr_reward` reads them at scoring time. Two artifacts:

1. ``grpo_prompts.jsonl`` — one ``{"id", "prompt", ...origin...}`` row per task, where
   ``prompt`` is the message list the offline-GRPO template renders. This is the sampling
   input: the Modal job draws ``G`` completions per prompt from the Stage 1 adapter.
2. ``grpo_tasks.jsonl`` — the same tasks, verbatim, as the scoring key for
   ``rlvr_reward --tasks``. Written so the Modal job needs no checkout-internal path.

Accepted inputs (auto-detected per file, mixed freely on one command line):

* task-shaped training JSONL (``messages`` + ``metadata.hidden_test``), e.g.
  ``ft_inkling/eval_tasks.jsonl`` (never as RLVR prompts — see below), the upcoming
  ``ft-inkling-hard/train_hard_verified.jsonl``, ``partner-factory`` verified files;
* superopt SFT rows (``messages`` + ``tools`` + ``gate``), e.g. ``train_253.jsonl`` or
  ``data/ft_inkling/superopt/train.jsonl``. These carry no hidden tests, so they enter
  the bank only with ``--allow-unverifiable`` and are scored by format only downstream.

Decontamination is load-bearing, not advisory. The bank is refused unless it holds 0.0%
exact / URL / 8-gram overlap against *every* eval bank named by ``--eval-bank``
(repeatable), because the judges check for duplicates and test on fresh items: a leaked
prompt would train the policy on the test. The check reuses :mod:`ft_inkling.check_overlap`
(the same gate the SFT surface passes), with identical 8-gram semantics.

``ft_inkling/eval_tasks.jsonl`` is NEVER read as an input or a prompt row — a separate
daemon owns it for decontamination, and this builder refuses any input row whose id is
in it. Pass it as an ``--eval-bank`` instead (it is one by default).

Usage::

    python -m ft_inkling.build_grpo_prompts \\
        --train data/ft_inkling/superopt/train.jsonl \\
                /home/dario/halo-comp/ft-inkling-hard/batch_A.jsonl \\
        --eval-bank ft_inkling/eval_tasks.jsonl \\
                    data/ft_inkling/eval.jsonl \\
        --output data/ft_inkling/grpo_prompts.jsonl \\
        --tasks-out data/ft_inkling/grpo_tasks.jsonl \\
        --report data/ft_inkling/grpo_prompts_report.json

Output rows are the offline-GRPO ``prompt`` column: message lists, untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ft_inkling.check_overlap import (
    extract_ngrams,
    extract_record_urls,
    index_records,
    text_sha256,
)

#: This file is read-only for this builder: a daemon owns it for decontamination.
#: Any input row with one of these ids is refused, and it is an eval bank by default.
EVAL_TASKS_PATH = Path(__file__).with_name("eval_tasks.jsonl")
#: Word n-gram width of the contamination gate (the SFT surface's width).
NGRAM_SIZE = 8
#: Allowed n-gram containment of a prompt row against any eval bank: none.
MAX_NGRAM_OVERLAP = 0.0


def is_task_record(record: dict[str, Any]) -> bool:
    """Whether ``record`` is task-shaped: prompt turns plus hidden grading machinery."""
    meta = record.get("metadata")
    return (
        isinstance(record.get("messages"), list)
        and isinstance(meta, dict)
        and isinstance(meta.get("hidden_test"), str)
        and bool(meta["hidden_test"].strip())
        and isinstance(meta.get("reference_code"), str)
        and bool(meta["reference_code"].strip())
    )


def prompt_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The user-facing turns (system + user) that become the GRPO ``prompt`` column."""
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"record {record.get('id', '<unknown>')!r} carries no messages")
    kept = [
        {"role": turn["role"], "content": turn.get("content", "")}
        for turn in messages
        if isinstance(turn, dict) and turn.get("role") in ("system", "user")
    ]
    if not kept:
        raise ValueError(f"record {record.get('id', '<unknown>')!r} has no system/user turn")
    return kept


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
                if isinstance(record.get("id"), str):
                    ids.add(record["id"])
    return ids


def build_bank(
    train_paths: Sequence[Path],
    eval_bank_paths: Sequence[Path],
    *,
    allow_unverifiable: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build prompt rows and scoring-key tasks, decontaminated against every eval bank.

    Returns ``(prompt_rows, task_rows, report)``. Raises ``ValueError`` on any overlap,
    any eval-task id in the inputs, any duplicate id, or any unverifiable row without
    ``allow_unverifiable``. ``task_rows`` holds only verifiable task records.
    """
    protected_ids = load_eval_ids()
    prompt_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    unverifiable = 0
    per_source: dict[str, dict[str, int]] = {}

    for train_path in train_paths:
        records = load_jsonl(train_path)
        kept = 0
        skipped_unverifiable = 0
        for record in records:
            record_id = str(record.get("id", ""))
            if not record_id:
                raise ValueError(f"A record of {train_path} carries no id")
            if record_id in protected_ids:
                raise ValueError(
                    f"record {record_id!r} of {train_path} is in {EVAL_TASKS_PATH.name}: "
                    "the committed eval task set never enters the RLVR prompt bank"
                )
            if record_id in seen:
                raise ValueError(f"duplicate prompt id {record_id!r} across {train_paths}")
            seen.add(record_id)
            messages = prompt_messages(record)
            origin: dict[str, Any] = {
                "id": record_id,
                "prompt": messages,
                "source_file": str(train_path),
                "category": record.get("category"),
                "difficulty": record.get("difficulty"),
                "source_url": record.get("source_url"),
                "modules": record.get("modules"),
            }
            if is_task_record(record):
                meta = record["metadata"]
                origin["check"] = meta.get("check")
                origin["entrypoint"] = meta.get("entrypoint")
                origin["verifiable"] = True
                prompt_rows.append(origin)
                task_rows.append(record)
                kept += 1
            elif allow_unverifiable:
                origin["verifiable"] = False
                prompt_rows.append(origin)
                unverifiable += 1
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

    index = index_records(eval_records, ngram_size=NGRAM_SIZE)
    # Decontamination reads the prompt *text* (message contents), not the row JSON:
    # a prompt row's "prompt" column is a message list, so the compared surface is
    # its turns' contents joined exactly as extract_record_text builds them.
    train_urls: set[str] = set()
    for row in prompt_rows:
        train_urls.update(extract_record_urls(row))

    def _prompt_text(row: dict[str, Any]) -> str:
        return "\n".join(
            turn.get("content", "")
            for turn in row.get("prompt", [])
            if isinstance(turn, dict) and isinstance(turn.get("content"), str)
        )

    exact = url = ngram = 0
    max_observed = 0.0
    offenders: list[dict[str, Any]] = []
    for row in prompt_rows:
        text = _prompt_text(row)
        row_id = str(row.get("id"))
        shared_urls = sorted(extract_record_urls(row) & index.urls)
        if shared_urls:
            url += 1
            offenders.append({"id": row_id, "match": "source_url", "detail": shared_urls[:3]})
        if text.strip():
            if text_sha256(text) in index.hashes:
                exact += 1
                offenders.append({"id": row_id, "match": "exact_hash"})
            grams = extract_ngrams(text, n=NGRAM_SIZE)
            if grams:
                containment = len(grams & index.ngrams) / len(grams)
                max_observed = max(max_observed, containment)
                if containment > MAX_NGRAM_OVERLAP:
                    ngram += 1
                    offenders.append({"id": row_id, "match": "ngram", "containment": round(containment, 6)})
    if exact or url or ngram:
        preview = "; ".join(f"{item['id']}:{item['match']}" for item in offenders[:10])
        raise ValueError(
            f"prompt bank contaminated: {exact} exact, {url} URL, {ngram} n-gram rows "
            f"(max observed {max_observed:.4f}); first: {preview}"
        )

    digest = hashlib.sha256("".join(sorted(seen)).encode("utf-8") if seen else b"empty-bank").hexdigest()[:16]
    report = {
        "num_prompts": len(prompt_rows),
        "num_verifiable": len(task_rows),
        "num_unverifiable": unverifiable,
        "num_eval_records": len(eval_records),
        "eval_banks": [str(path) for path in eval_bank_paths],
        "ngram_size": NGRAM_SIZE,
        "max_ngram_overlap": MAX_NGRAM_OVERLAP,
        "max_observed_ngram_overlap": round(max_observed, 6),
        "exact_matches": 0,
        "url_matches": 0,
        "ngram_matches": 0,
        "clean": True,
        "bank_digest": digest,
        "per_source": per_source,
    }
    # Keep the URL surface comparable with check_overlap's report vocabulary.
    _ = train_urls
    return prompt_rows, task_rows, report


def main(argv: Sequence[str] | None = None) -> int:
    """Build the decontaminated GRPO prompt bank and its scoring-key task file."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_inkling.build_grpo_prompts",
        description="Build a decontaminated Halo offline-GRPO prompt bank from verified training JSONL.",
    )
    parser.add_argument(
        "--train",
        type=Path,
        nargs="+",
        required=True,
        help="verified training JSONL file(s) to draw prompts from",
    )
    parser.add_argument(
        "--eval-bank",
        type=Path,
        nargs="+",
        default=[EVAL_TASKS_PATH],
        help="eval JSONL file(s) the bank must hold 0%% overlap with (default: the committed task set)",
    )
    parser.add_argument("--output", type=Path, required=True, help="where to write grpo_prompts.jsonl")
    parser.add_argument(
        "--tasks-out",
        type=Path,
        default=None,
        help="where to write the verbatim scoring-key tasks (default: <output stem>_tasks.jsonl)",
    )
    parser.add_argument("--report", type=Path, default=None, help="optional path to write the build report")
    parser.add_argument(
        "--allow-unverifiable",
        action="store_true",
        help="also bank SFT-shaped rows with no hidden tests (scored by format only downstream)",
    )
    args = parser.parse_args(argv)

    try:
        prompt_rows, task_rows, report = build_bank(
            args.train, args.eval_bank, allow_unverifiable=args.allow_unverifiable
        )
    except ValueError as exc:
        parser.error(str(exc))

    tasks_out = args.tasks_out or args.output.with_name(args.output.stem + "_tasks.jsonl")
    report.update(
        {
            "train": [str(path) for path in args.train],
            "output": str(args.output),
            "tasks_out": str(tasks_out),
            "allow_unverifiable": args.allow_unverifiable,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in prompt_rows:
            handle.write(json.dumps(row) + "\n")
    tasks_out.parent.mkdir(parents=True, exist_ok=True)
    with tasks_out.open("w", encoding="utf-8") as handle:
        for task in task_rows:
            handle.write(json.dumps(task) + "\n")
    payload = json.dumps(report, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    print(payload)  # noqa: T201 - CLI output is the interface
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
