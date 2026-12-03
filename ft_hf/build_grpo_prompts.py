#!/usr/bin/env python3
"""Build the decontaminated `ft-hf` GRPO prompt bank from execution-verified training rows.

Stage 2 needs prompts, not answers, so this builder takes the verified training rows and
emits two files:

- ``grpo_prompts.jsonl`` — the prompt column of an offline-GRPO row (system + user turns),
  carrying each row's provenance for the audit trail;
- ``<output stem>_tasks.jsonl`` — the verbatim task records, prompt *plus* the test the
  reward runs, which never enters the prompt column.

Before either is written the bank is gated against the committed eval set on three counts:
an identical prompt, a source URL the model would read in both, and any shared run of eight
tokens. The allowed containment is ``0.0`` and the gate raises rather than warning, because
a prompt that overlaps the bench turns a held-out score into a memorisation score.

Document-level provenance is reported separately (``shared_source_documents``): the entire
bank is authored from one ten-document corpus, so a shared *document* is expected and is not
a shared answer — the hidden tests are what make an answer.

Usage::

    python -m ft_hf.build_grpo_prompts \\
        --train data/ft_hf/train_verified.jsonl \\
        --output data/ft_hf/grpo_prompts.jsonl \\
        --report data/ft_hf/grpo_prompts_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ft_hf.decontam import (
    MAX_NGRAM_OVERLAP,
    NGRAM_SIZE,
    check_overlap,
    documents,
    load_jsonl,
    row_text,
)

#: The committed eval set this builder must never ingest and never overlap.
EVAL_TASKS_PATH = Path(__file__).with_name("eval_tasks.jsonl")
#: The per-task wall-clock budget a task row inherits when the training row names none.
DEFAULT_TIMEOUT_S = 90
#: The system turn a GRPO prompt carries; the same framing the bench asks under.
SOLVER_SYSTEM = (
    "You are a precise Python engineer. Answer with one complete, importable module inside a "
    "single ```python fenced block. No prose before or after. Use only the standard library, "
    "numpy, torch (CPU), pyarrow, datasets, tokenizers and regex. No network, no GPU."
)


def load_eval_ids() -> set[str]:
    """The ids of the committed eval set, which no prompt row may reuse."""
    if not EVAL_TASKS_PATH.is_file():
        return set()
    return {str(row["task_id"]) for row in load_jsonl(EVAL_TASKS_PATH) if row.get("task_id")}


def record_id(record: dict[str, Any]) -> str:
    """A training row's id, under either key the factory writes."""
    value = record.get("task_id") or record.get("id")
    return str(value) if value else ""


def row_prompt_text(record: dict[str, Any]) -> str:
    """The prompt text a training row teaches from."""
    text = row_text(record)
    if not text.strip():
        raise ValueError(f"row {record_id(record) or '<unknown>'} carries no prompt text")
    return text


def is_scorable(record: dict[str, Any]) -> bool:
    """Whether the row carries a test the reward can run: prompt text and self-test code."""
    test = record.get("self_test")
    return isinstance(test, str) and bool(test.strip()) and bool(row_prompt_text(record).strip())


def task_record(record: dict[str, Any]) -> dict[str, Any]:
    """The scoring key for one training row, in the bench's own task shape."""
    task: dict[str, Any] = {
        "task_id": record_id(record),
        "prompt": row_prompt_text(record),
        "test_code": record["self_test"],
        "timeout_s": int(record.get("timeout_s") or DEFAULT_TIMEOUT_S),
        "domain": record.get("domain"),
    }
    entrypoint = record.get("entrypoint")
    if isinstance(entrypoint, str) and entrypoint:
        task["entrypoint"] = entrypoint
    return task


def prompt_record(record: dict[str, Any]) -> dict[str, Any]:
    """One prompt row: the user-facing turns plus the provenance the audit trail wants."""
    source = record.get("source") if isinstance(record.get("source"), dict) else {}
    return {
        "id": record_id(record),
        "prompt": [
            {"role": "system", "content": SOLVER_SYSTEM},
            {"role": "user", "content": row_prompt_text(record)},
        ],
        "domain": record.get("domain"),
        "source_url": source.get("doc_url"),
        "source_title": source.get("doc_title"),
        "verifiable": True,
    }


def build_bank(
    train_paths: Sequence[Path],
    eval_bank_paths: Sequence[Path],
    *,
    allow_unscorable: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build the prompt bank and its scoring keys, decontaminated against every eval bank.

    Returns ``(prompt_rows, task_rows, report)``. Raises ``ValueError`` on any overlap, an
    eval-set id in the inputs, a duplicate id, or a row with no runnable test unless
    ``allow_unscorable``.
    """
    protected = load_eval_ids()
    prompt_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    per_source: dict[str, dict[str, int]] = {}
    unscorable = 0
    source_documents: set[str] = set()

    for path in train_paths:
        records = load_jsonl(path)
        kept = 0
        skipped = 0
        for record in records:
            row_id = record_id(record)
            if not row_id:
                raise ValueError(f"a row of {path} carries no task_id")
            if row_id in protected:
                raise ValueError(
                    f"row {row_id!r} of {path} is in {EVAL_TASKS_PATH.name}: "
                    "the committed eval set never enters the RLVR prompt bank"
                )
            if row_id in seen:
                raise ValueError(f"duplicate prompt id {row_id!r} across {list(train_paths)}")
            seen.add(row_id)
            source_documents |= documents([record])
            if is_scorable(record):
                prompt_rows.append(prompt_record(record))
                task_rows.append(task_record(record))
                kept += 1
            elif allow_unscorable:
                prompt_rows.append(prompt_record(record))
                unscorable += 1
                kept += 1
            else:
                skipped += 1
        per_source[str(path)] = {"input": len(records), "kept": kept, "skipped_unscorable": skipped}

    eval_tasks: list[dict[str, Any]] = []
    for path in eval_bank_paths:
        eval_tasks.extend(load_jsonl(path))
    if not eval_tasks:
        raise ValueError("no eval tasks loaded: refusing a prompt bank with no decontamination gate")
    if not prompt_rows:
        raise ValueError("no prompt rows built: nothing to train on")

    report_overlap = check_overlap(prompt_rows, eval_tasks, ngram_size=NGRAM_SIZE)
    if not report_overlap.clean:
        preview = "; ".join(f"{item['row_id']}:{item['kind']}" for item in report_overlap.examples[:10])
        raise ValueError(
            f"prompt bank contaminated: {report_overlap.exact_matches} exact, "
            f"{report_overlap.url_matches} URL, {report_overlap.ngram_matches} n-gram rows "
            f"(max containment {report_overlap.max_ngram_overlap:.4f}); first: {preview}"
        )

    eval_documents = documents(eval_tasks)
    digest = hashlib.sha256("".join(sorted(seen)).encode("utf-8")).hexdigest()[:16]
    report = {
        "num_prompts": len(prompt_rows),
        "num_verifiable": len(task_rows),
        "num_unscorable": unscorable,
        "num_eval_tasks": len(eval_tasks),
        "eval_banks": [str(path) for path in eval_bank_paths],
        "ngram_size": NGRAM_SIZE,
        "max_allowed_ngram_overlap": MAX_NGRAM_OVERLAP,
        "overlap": report_overlap.to_dict(),
        "shared_source_documents": sorted(source_documents & eval_documents),
        "bank_digest": digest,
        "per_source": per_source,
    }
    return prompt_rows, task_rows, report


def main(argv: Sequence[str] | None = None) -> int:
    """Build the decontaminated prompt bank and its scoring-key task file."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_hf.build_grpo_prompts",
        description="Build a decontaminated Halo offline-GRPO prompt bank from verified training rows.",
    )
    parser.add_argument("--train", type=Path, nargs="+", required=True, help="verified training JSONL file(s)")
    parser.add_argument(
        "--eval-bank",
        type=Path,
        nargs="+",
        default=[EVAL_TASKS_PATH],
        help="eval JSONL file(s) the bank must hold 0%% overlap with (default: the committed eval set)",
    )
    parser.add_argument("--output", type=Path, required=True, help="where to write grpo_prompts.jsonl")
    parser.add_argument(
        "--tasks-out",
        type=Path,
        default=None,
        help="where to write the scoring-key tasks (default: <output stem>_tasks.jsonl)",
    )
    parser.add_argument("--report", type=Path, default=None, help="optional path for the build report")
    parser.add_argument(
        "--allow-unscorable",
        action="store_true",
        help="also bank rows with no runnable test (format-only credit downstream)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        prompt_rows, task_rows, report = build_bank(args.train, args.eval_bank, allow_unscorable=args.allow_unscorable)
    except ValueError as exc:
        parser.error(str(exc))

    tasks_out = args.tasks_out or args.output.with_name(args.output.stem + "_tasks.jsonl")
    report.update(
        {
            "train": [str(path) for path in args.train],
            "output": str(args.output),
            "tasks_out": str(tasks_out),
            "allow_unscorable": args.allow_unscorable,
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


__all__ = [
    "EVAL_TASKS_PATH",
    "build_bank",
    "is_scorable",
    "load_eval_ids",
    "main",
    "prompt_record",
    "task_record",
]


if __name__ == "__main__":
    raise SystemExit(main())
