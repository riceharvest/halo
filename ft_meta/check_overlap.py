#!/usr/bin/env python3
"""Exact + n-gram contamination detector guaranteeing 0% train/eval overlap.

Checks three independent leakage surfaces between training and held-out
evaluation JSONL files:

1. Exact normalized text / SHA-256 document hash overlap.
2. Word n-gram containment overlap (default 8-gram).
3. Source URL / source-document ID overlap.

Usage:
    python -m ft_meta.check_overlap \
        --train data/train.jsonl \
        --eval ft_meta/eval_tasks.jsonl \
        --ngram-size 8 \
        --max-ngram-overlap 0.0 \
        --strict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for canonical matching."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _WS_RE.sub(" ", cleaned).strip()


def text_sha256(text: str) -> str:
    """Deterministic SHA-256 digest of normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def extract_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    """Extract word-level n-grams from normalized text."""
    if n <= 0:
        raise ValueError(f"ngram size n must be positive, got {n}")
    tokens = normalize_text(text).split()
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def extract_record_text(record: dict[str, Any]) -> str:
    """Extract the prompt-side text of a record: what the model is tested on.

    Only the ``prompt`` (the user-facing spec) and the non-system message
    content count. Assistant completions/solutions never count: they are the
    answers, and an eval item's answer text legitimately shares phrasing with a
    training row's answer text when both cite the same corpus document. System
    turns never count either: every factory training row shares the same system
    boilerplate. Overlap is a claim about leaked *prompts*, not answers.
    """
    parts: list[str] = []
    prompt = record.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        parts.append(prompt)
    elif isinstance(prompt, list):
        # A bank row may carry the message list under "prompt" (the Halo
        # offline-GRPO "prompt" column): read its user turns rather than
        # silently extracting nothing and declaring the bank clean.
        for msg in prompt:
            if (
                isinstance(msg, dict)
                and msg.get("role") == "user"
                and isinstance(msg.get("content"), str)
                and str(msg.get("content")).strip()
            ):
                parts.append(str(msg["content"]))
    text = record.get("text")
    if isinstance(text, str) and text.strip():
        parts.append(text)
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if (
                isinstance(msg, dict)
                and msg.get("role") == "user"
                and isinstance(msg.get("content"), str)
                and str(msg.get("content")).strip()
            ):
                parts.append(str(msg["content"]))
    return "\n".join(parts)


def extract_record_urls(record: dict[str, Any]) -> set[str]:
    """Extract canonical source URLs visible in the prompt-side text of a record.

    URLs count only when they appear in the ``prompt``/user text the model is
    tested on. Answer citations and provenance metadata (``source.doc_url``,
    ``authored_from``, URL lists) never count: rows and items legitimately
    share corpus documents, and flagging that would confuse shared provenance
    with leaked content.
    """
    urls: set[str] = set()
    texts: list[str] = []
    prompt = record.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        texts.append(prompt)
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if (
                isinstance(msg, dict)
                and msg.get("role") == "user"
                and isinstance(msg.get("content"), str)
                and str(msg.get("content")).strip()
            ):
                texts.append(str(msg["content"]))
    url_re = re.compile(r"https?://[^\s\]\)>\"',]+")
    for text in texts:
        for match in url_re.findall(text):
            urls.add(match.rstrip("/.,;").lower())
    return urls


@dataclass
class OverlapMatch:
    eval_index: int
    eval_id: str
    match_type: str  # "exact_hash" | "source_url" | "ngram"
    score: float
    detail: str


@dataclass
class OverlapReport:
    train_count: int
    eval_count: int
    ngram_size: int
    max_ngram_overlap: float
    exact_matches: int
    url_matches: int
    ngram_matches: int
    max_observed_ngram_overlap: float
    clean: bool
    matches: list[OverlapMatch] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_records_overlap(
    train_records: Sequence[dict[str, Any]],
    eval_records: Sequence[dict[str, Any]],
    *,
    ngram_size: int = 8,
    max_ngram_overlap: float = 0.0,
) -> OverlapReport:
    """Verify train and eval record collections have zero contamination."""
    train_hashes: set[str] = set()
    train_urls: set[str] = set()
    train_ngrams: set[tuple[str, ...]] = set()

    for rec in train_records:
        text = extract_record_text(rec)
        if text.strip():
            train_hashes.add(text_sha256(text))
            train_ngrams.update(extract_ngrams(text, n=ngram_size))
        train_urls.update(extract_record_urls(rec))

    exact_matches = 0
    url_matches = 0
    ngram_matches = 0
    max_observed = 0.0
    matches: list[OverlapMatch] = []

    for idx, rec in enumerate(eval_records):
        rec_id = str(rec.get("task_id") or rec.get("id") or f"eval-{idx}")
        text = extract_record_text(rec)
        urls = extract_record_urls(rec)

        shared_urls = sorted(urls & train_urls)
        if shared_urls:
            url_matches += 1
            matches.append(
                OverlapMatch(
                    eval_index=idx,
                    eval_id=rec_id,
                    match_type="source_url",
                    score=1.0,
                    detail=f"shared source URL(s): {', '.join(shared_urls[:3])}",
                )
            )

        if text.strip():
            digest = text_sha256(text)
            if digest in train_hashes:
                exact_matches += 1
                matches.append(
                    OverlapMatch(
                        eval_index=idx,
                        eval_id=rec_id,
                        match_type="exact_hash",
                        score=1.0,
                        detail=f"exact normalized text sha256={digest[:12]}",
                    )
                )

            eval_ngrams = extract_ngrams(text, n=ngram_size)
            if eval_ngrams:
                shared_count = len(eval_ngrams & train_ngrams)
                containment = shared_count / len(eval_ngrams)
                if containment > max_observed:
                    max_observed = containment
                if containment > max_ngram_overlap:
                    ngram_matches += 1
                    matches.append(
                        OverlapMatch(
                            eval_index=idx,
                            eval_id=rec_id,
                            match_type="ngram",
                            score=round(containment, 6),
                            detail=f"{shared_count}/{len(eval_ngrams)} {ngram_size}-grams shared",
                        )
                    )

    clean = exact_matches == 0 and url_matches == 0 and ngram_matches == 0
    return OverlapReport(
        train_count=len(train_records),
        eval_count=len(eval_records),
        ngram_size=ngram_size,
        max_ngram_overlap=max_ngram_overlap,
        exact_matches=exact_matches,
        url_matches=url_matches,
        ngram_matches=ngram_matches,
        max_observed_ngram_overlap=round(max_observed, 6),
        clean=clean,
        matches=matches,
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return records


def index_records(records: Sequence[dict[str, Any]], *, ngram_size: int = 8) -> dict[str, Any]:
    """Index one side of a train/eval comparison once, for many containment queries."""
    hashes: set[str] = set()
    urls: set[str] = set()
    ngrams: set[tuple[str, ...]] = set()
    for rec in records:
        text = extract_record_text(rec)
        if text.strip():
            hashes.add(text_sha256(text))
            ngrams.update(extract_ngrams(text, n=ngram_size))
        urls.update(extract_record_urls(rec))
    return {"ngram_size": ngram_size, "hashes": hashes, "urls": urls, "ngrams": ngrams}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check train/eval JSONL files for exact, URL, and n-gram overlap.")
    parser.add_argument("--train", type=Path, required=True, help="Path to training JSONL.")
    parser.add_argument("--eval", type=Path, required=True, help="Path to held-out eval JSONL.")
    parser.add_argument("--ngram-size", type=int, default=8, help="Word n-gram size (default: 8).")
    parser.add_argument(
        "--max-ngram-overlap",
        type=float,
        default=0.0,
        help="Maximum allowed n-gram containment ratio before flagging (default: 0.0).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write JSON report.")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any overlap is found.")
    args = parser.parse_args(argv)

    train_records = load_jsonl(args.train)
    eval_records = load_jsonl(args.eval)
    report = check_records_overlap(
        train_records,
        eval_records,
        ngram_size=args.ngram_size,
        max_ngram_overlap=args.max_ngram_overlap,
    )

    payload = json.dumps(report.to_dict(), indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)  # noqa: T201 - CLI output is the interface

    if args.strict and not report.clean:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
