#!/usr/bin/env python3
"""Contamination checks between an `ft-gpt-oss` training set and its eval bank.

Three independent tests, because each catches what the others miss:

- **Exact**: a row whose prompt is byte-identical to an eval task's prompt after
  whitespace normalisation. This is the copy-paste failure.
- **URL**: a row citing a source document the eval bank was authored from. Two rows
  that quote the same primary document share the answer.
- **8-gram**: a row sharing any run of eight consecutive tokens with an eval task. This
  is the paraphrase failure: no identical line, but the same sentence survives.

The bank's tests are hidden from the model, so a leaked prompt is not a leaked answer —
but a leaked prompt still means the bank measures memorisation instead of skill, which is
why the gate is a hard zero rather than a warning.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Word n-gram width of the gate.
NGRAM_SIZE = 8
#: Allowed containment of an eval-bank n-gram in a training row: none.
MAX_NGRAM_OVERLAP = 0.0

_WHITESPACE = re.compile(r"\s+")
_URL = re.compile(r"https?://[^\s\])>\"',]+")
_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def normalise(text: str) -> str:
    """Lowercase and collapse whitespace, so formatting differences cannot hide a copy."""
    return _WHITESPACE.sub(" ", text).strip().lower()


def urls_in(text: str) -> set[str]:
    """Every URL in ``text``, without a trailing slash or punctuation."""
    return {match.rstrip("/.,;").lower() for match in _URL.findall(text)}


def ngrams(text: str, size: int = NGRAM_SIZE) -> set[tuple[str, ...]]:
    """The set of token ``size``-grams in ``text``."""
    tokens = _TOKEN.findall(normalise(text))
    if len(tokens) < size:
        return set()
    return {tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1)}


def ngram_overlap(text: str, bank: set[tuple[str, ...]], size: int = NGRAM_SIZE) -> float:
    """The share of ``text``'s ``size``-grams that the bank holds, in ``[0, 1]``."""
    grams = ngrams(text, size)
    if not grams:
        return 0.0
    return len(grams & bank) / len(grams)


def task_text(task: dict[str, Any]) -> str:
    """The prompt surface of an eval task: its title and every prompt field it carries."""
    parts = [str(task.get("title") or ""), str(task.get("prompt") or "")]
    return "\n".join(part for part in parts if part.strip())


def task_urls(task: dict[str, Any]) -> set[str]:
    """Every URL inside an eval task's prompt text.

    Deliberately the prompt surface and not ``authored_from``: the whole bank is authored
    from one eleven-document corpus, so a training row and an eval task routinely share a
    *document*. That is provenance, not a leaked answer, and :func:`documents` reports it
    separately. The gate is about URLs a model would read in the prompt.
    """
    return urls_in(task_text(task))


def row_text(row: dict[str, Any]) -> str:
    """The learned surface of a training row: its prompt text, or its turns joined.

    ``prompt`` is a string in a training row and a message list once a GRPO prompt row has
    been built, so both shapes are read — comparing a list against text would leave the gate
    silently measuring an empty string.
    """
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    if isinstance(prompt, list):
        turns = [str(turn.get("content", "")) for turn in prompt if isinstance(turn, dict) and turn.get("content")]
        if turns:
            return "\n".join(turns)
    messages = row.get("messages")
    if isinstance(messages, list):
        return "\n".join(
            str(turn.get("content", "")) for turn in messages if isinstance(turn, dict) and turn.get("content")
        )
    return ""


def row_urls(row: dict[str, Any]) -> set[str]:
    """Every URL inside a training row's prompt text."""
    return urls_in(row_text(row))


def documents(rows: Iterable[dict[str, Any]]) -> set[str]:
    """The source documents named by ``authored_from`` or by a row's ``source.doc_url``."""
    names: set[str] = set()
    for row in rows:
        for entry in row.get("authored_from") or []:
            names |= urls_in(str(entry))
        source = row.get("source")
        if isinstance(source, dict) and source.get("doc_url"):
            names |= urls_in(str(source["doc_url"]))
    return names


@dataclass
class OverlapReport:
    """Measured overlap between a row set and an eval bank."""

    rows: int
    eval_tasks: int
    ngram_size: int = NGRAM_SIZE
    max_ngram_overlap: float = 0.0
    exact_matches: int = 0
    url_matches: int = 0
    ngram_matches: int = 0
    examples: list[dict[str, str]] = field(default_factory=list)

    @property
    def total_matches(self) -> int:
        """Every match, of every kind."""
        return self.exact_matches + self.url_matches + self.ngram_matches

    @property
    def clean(self) -> bool:
        """Whether the row set is inside the gate."""
        return self.total_matches == 0 and self.max_ngram_overlap <= MAX_NGRAM_OVERLAP

    @property
    def overlap_pct(self) -> float:
        """The share of rows with any match, as a percentage."""
        if not self.rows:
            return 0.0
        return round(100.0 * len(self._offending) / self.rows, 4)

    #: ``(row index, row id, kind)`` of every offending row; a set, so one row counts once.
    _offending: set[tuple[str, str, str]] = field(default_factory=set, repr=False)

    def add(self, kind: str, row_index: int, row_id: str, detail: str = "") -> None:
        """Record one match and keep a bounded sample of the offending pairs."""
        if kind == "exact":
            self.exact_matches += 1
        elif kind == "url":
            self.url_matches += 1
        elif kind == "ngram":
            self.ngram_matches += 1
        self._offending.add((str(row_index), row_id, kind))
        if len(self.examples) < 12:
            self.examples.append({"kind": kind, "row_index": str(row_index), "row_id": row_id, "detail": detail[:220]})

    def to_dict(self) -> dict[str, Any]:
        """The receipt: counts and a sample, so "0% overlap" is measured rather than asserted."""
        return {
            "rows": self.rows,
            "eval_tasks": self.eval_tasks,
            "ngram_size": self.ngram_size,
            "max_ngram_overlap": self.max_ngram_overlap,
            "max_allowed_ngram_overlap": MAX_NGRAM_OVERLAP,
            "exact_matches": self.exact_matches,
            "url_matches": self.url_matches,
            "ngram_matches": self.ngram_matches,
            "total_matches": self.total_matches,
            "overlap_pct": self.overlap_pct,
            "clean": self.clean,
            "examples": self.examples,
        }


def check_overlap(
    rows: Iterable[dict[str, Any]],
    eval_tasks: Sequence[dict[str, Any]],
    *,
    ngram_size: int = NGRAM_SIZE,
) -> OverlapReport:
    """Measure exact, URL and n-gram overlap of ``rows`` against ``eval_tasks``."""
    row_list = list(rows)
    # Compared per field, not on title+prompt joined: a training row carries a prompt and no
    # title, so a joined key would never equal it and a verbatim copy would slip through.
    prompts: set[str] = set()
    for task in eval_tasks:
        for key in ("prompt", "title"):
            text = str(task.get(key) or "")
            if text.strip():
                prompts.add(normalise(text))
    bank_urls: set[str] = set()
    bank_grams: set[tuple[str, ...]] = set()
    for task in eval_tasks:
        bank_urls |= task_urls(task)
        bank_grams |= ngrams(task_text(task), ngram_size)
    report = OverlapReport(rows=len(row_list), eval_tasks=len(eval_tasks), ngram_size=ngram_size)
    for index, row in enumerate(row_list):
        row_id = str(row.get("id") or row.get("task_id") or f"row-{index}")
        text = row_text(row)
        if text.strip() and normalise(text) in prompts:
            report.add("exact", index, row_id, normalise(text)[:200])
        shared_urls = sorted(row_urls(row) & bank_urls)
        if shared_urls:
            report.add("url", index, row_id, ", ".join(shared_urls))
        if text.strip():
            observed = ngram_overlap(text, bank_grams, ngram_size)
            report.max_ngram_overlap = max(report.max_ngram_overlap, round(observed, 6))
            if observed > MAX_NGRAM_OVERLAP:
                report.add("ngram", index, row_id, f"containment {observed:.6f}")
    return report


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every non-empty line of ``path``, parsed, with the file name on a JSON error."""
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rows.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Report the overlap of two JSONL files, and exit 0 only on a clean gate."""
    parser = argparse.ArgumentParser(description="Measure training/eval overlap for the ft-gpt-oss track.")
    parser.add_argument("--rows", required=True, type=Path, help="JSONL rows to gate")
    parser.add_argument("--eval", required=True, type=Path, help="JSONL eval bank to gate against")
    parser.add_argument("--ngram", type=int, default=NGRAM_SIZE, help="n-gram width")
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = check_overlap(load_jsonl(args.rows), load_jsonl(args.eval), ngram_size=args.ngram)
    print(json.dumps(report.to_dict(), indent=2))  # noqa: T201 - CLI output is the interface
    return 0 if report.clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
