#!/usr/bin/env python3
"""Firecrawl CLI/API corpus scraper with strict train vs held-out eval separation.

Guarantees contamination-free splits at scrape time by enforcing:
- Disjoint source URL manifests for ``train`` and ``eval``.
- Strict publication-date cutoff (``--eval-cutoff-date``, ISO YYYY-MM-DD) so held-out eval
  items can be temporally separated from training documents.
- Canonical SHA-256 deduplication and post-scrape verification via ``check_overlap``.

Supports:
- Firecrawl REST API (``FIRECRAWL_API_KEY`` -> ``POST https://api.firecrawl.dev/v1/scrape``)
- Firecrawl CLI (``firecrawl scrape <url> --format markdown``)
- Offline local fixture mode (``--offline-fixtures``) for deterministic testing.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ft_inkling.check_overlap import check_records_overlap, deduplicate_records, text_sha256

FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v1/scrape"


@dataclass(frozen=True)
class SourceSpec:
    """A single source document target with provenance metadata."""

    url: str
    split: str  # "train" | "eval"
    source_date: str  # ISO YYYY-MM-DD
    domain: str = ""
    title: str = ""
    markdown: str = ""  # Optional pre-populated text for offline/fixture mode

    def canonical_url(self) -> str:
        return self.url.strip().rstrip("/").lower()

    def resolved_domain(self) -> str:
        if self.domain:
            return self.domain.lower()
        return urlparse(self.url).netloc.lower()


@dataclass
class ScrapedDocument:
    id: str
    split: str
    source_url: str
    source_domain: str
    source_date: str
    title: str
    markdown: str
    sha256: str
    char_count: int


DEFAULT_SOURCES: tuple[SourceSpec, ...] = (
    # Train sources: foundational ML systems & distributed training documentation (pre-cutoff)
    SourceSpec(
        url="https://pytorch.org/docs/stable/fsdp.html",
        split="train",
        source_date="2026-06-01",
        title="PyTorch FSDP2 Documentation",
    ),
    SourceSpec(
        url="https://pytorch.org/docs/stable/checkpoint.html",
        split="train",
        source_date="2026-06-15",
        title="PyTorch Activation Checkpointing",
    ),
    SourceSpec(
        url="https://docs.vllm.ai/en/latest/features/lora.html",
        split="train",
        source_date="2026-07-01",
        title="vLLM LoRA Adapter Serving",
    ),
    # Eval sources: held-out distinct sources & post-cutoff technical docs
    SourceSpec(
        url="https://modal.com/docs/guide/gpu",
        split="eval",
        source_date="2026-11-01",
        title="Modal GPU Compute Guide",
    ),
    SourceSpec(
        url="https://docs.baseten.co/truss/overview",
        split="eval",
        source_date="2026-11-10",
        title="Baseten Truss Serving Overview",
    ),
)


def validate_source_separation(
    sources: Sequence[SourceSpec],
    *,
    eval_cutoff_date: str | None = None,
    require_disjoint_domains: bool = True,
) -> None:
    """Enforce strict URL, domain, and optional temporal separation between train and eval."""
    train_urls: set[str] = set()
    eval_urls: set[str] = set()
    train_domains: set[str] = set()
    eval_domains: set[str] = set()
    cutoff = date.fromisoformat(eval_cutoff_date) if eval_cutoff_date else None

    for spec in sources:
        if spec.split not in {"train", "eval"}:
            raise ValueError(f"Unsupported split {spec.split!r} for {spec.url}")
        parsed_date = date.fromisoformat(spec.source_date)
        if cutoff is not None:
            if spec.split == "train" and parsed_date >= cutoff:
                raise ValueError(
                    f"Train source {spec.url} has source_date={spec.source_date} >= eval_cutoff_date={eval_cutoff_date}"
                )
            if spec.split == "eval" and parsed_date < cutoff:
                raise ValueError(
                    f"Eval source {spec.url} has source_date={spec.source_date} < eval_cutoff_date={eval_cutoff_date}"
                )
        url = spec.canonical_url()
        domain = spec.resolved_domain()
        if spec.split == "train":
            train_urls.add(url)
            if domain:
                train_domains.add(domain)
        else:
            eval_urls.add(url)
            if domain:
                eval_domains.add(domain)

    shared_urls = sorted(train_urls & eval_urls)
    if shared_urls:
        raise ValueError(f"Train/eval URL leakage detected: {shared_urls}")
    if require_disjoint_domains:
        shared_domains = sorted(train_domains & eval_domains)
        if shared_domains:
            raise ValueError(f"Train/eval domain leakage detected: {shared_domains}")


def scrape_url_api(url: str, *, api_key: str, timeout: int = 60) -> tuple[str, str]:
    """Scrape a single URL using the Firecrawl REST API."""
    body = json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": True}).encode("utf-8")
    req = urllib.request.Request(
        FIRECRAWL_SCRAPE_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "halo-ft-inkling/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Firecrawl API error {exc.code} for {url}: {detail}") from exc

    data = payload.get("data") or {}
    markdown = str(data.get("markdown") or "").strip()
    title = str((data.get("metadata") or {}).get("title") or "").strip()
    if not markdown:
        raise RuntimeError(f"Firecrawl API returned empty markdown for {url}")
    return title, markdown


def scrape_url_cli(url: str, *, timeout: int = 60) -> tuple[str, str]:
    """Scrape a single URL using the local Firecrawl CLI."""
    binary = shutil.which("firecrawl")
    if not binary:
        raise RuntimeError("firecrawl CLI not found on PATH; set FIRECRAWL_API_KEY to use REST API.")
    proc = subprocess.run(
        [binary, "scrape", url, "--only-main-content"],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"firecrawl CLI failed ({proc.returncode}) for {url}: {proc.stderr[:300]}")
    markdown = proc.stdout.strip()
    if not markdown:
        raise RuntimeError(f"firecrawl CLI returned empty output for {url}")
    return "", markdown


def chunk_markdown(markdown: str, *, max_chars: int = 24000, overlap_chars: int = 400) -> list[str]:
    """Split long markdown documents into paragraph-aligned chunks for long-context SFT."""
    text = markdown.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            split_at = text.rfind("\n\n", start + max_chars // 2, end)
            if split_at != -1:
                end = split_at
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


def scrape_corpus(
    sources: Sequence[SourceSpec],
    *,
    eval_cutoff_date: str | None = "2026-10-01",
    require_disjoint_domains: bool = True,
    mode: str = "auto",  # "auto" | "api" | "cli" | "offline"
    max_chars_per_doc: int = 24000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scrape sources into separate, overlap-verified train and eval document lists."""
    validate_source_separation(
        sources,
        eval_cutoff_date=eval_cutoff_date,
        require_disjoint_domains=require_disjoint_domains,
    )

    api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    train_docs: list[dict[str, Any]] = []
    eval_docs: list[dict[str, Any]] = []

    for idx, spec in enumerate(sources):
        if mode == "offline" or (mode == "auto" and spec.markdown):
            title, markdown = spec.title, spec.markdown
            if not markdown:
                raise ValueError(f"Offline mode requires pre-populated markdown for {spec.url}")
        elif mode == "api" or (mode == "auto" and api_key):
            if not api_key:
                raise RuntimeError("FIRECRAWL_API_KEY is required for Firecrawl API mode.")
            title, markdown = scrape_url_api(spec.url, api_key=api_key)
        elif mode in {"cli", "auto"}:
            title, markdown = scrape_url_cli(spec.url)
        else:
            raise ValueError(f"Unknown scrape mode: {mode!r}")

        resolved_title = title or spec.title or spec.url
        chunks = chunk_markdown(markdown, max_chars=max_chars_per_doc)
        for chunk_idx, chunk in enumerate(chunks):
            doc = ScrapedDocument(
                id=f"{spec.split}-{idx:04d}-c{chunk_idx:02d}",
                split=spec.split,
                source_url=spec.canonical_url(),
                source_domain=spec.resolved_domain(),
                source_date=spec.source_date,
                title=resolved_title,
                markdown=chunk,
                sha256=text_sha256(chunk),
                char_count=len(chunk),
            )
            target = train_docs if spec.split == "train" else eval_docs
            target.append(asdict(doc))

    train_docs = deduplicate_records(train_docs)
    eval_docs = deduplicate_records(eval_docs)

    report = check_records_overlap(train_docs, eval_docs, ngram_size=8, max_ngram_overlap=0.0)
    if not report.clean:
        raise RuntimeError(
            f"Train/eval contamination detected after scraping: "
            f"exact={report.exact_matches}, url={report.url_matches}, ngram={report.ngram_matches}"
        )
    return train_docs, eval_docs


def load_source_manifest(path: Path) -> list[SourceSpec]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Source manifest {path} must be a JSON list.")
    return [SourceSpec(**item) for item in raw]


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scrape contamination-free train/eval corpora with Firecrawl.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest of SourceSpec entries.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/firecrawl"), help="Output directory for JSONL.")
    parser.add_argument(
        "--eval-cutoff-date",
        type=str,
        default="2026-10-01",
        help="ISO date separating train (< cutoff) and eval (>= cutoff).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "api", "cli", "offline"),
        default="auto",
        help="Scraping backend (default: auto).",
    )
    parser.add_argument("--max-chars", type=int, default=24000, help="Max characters per chunk (default: 24000).")
    args = parser.parse_args(argv)

    sources = load_source_manifest(args.manifest) if args.manifest else list(DEFAULT_SOURCES)
    train_docs, eval_docs = scrape_corpus(
        sources,
        eval_cutoff_date=args.eval_cutoff_date,
        mode=args.mode,
        max_chars_per_doc=args.max_chars,
    )

    train_path = args.output_dir / "train_docs.jsonl"
    eval_path = args.output_dir / "eval_docs.jsonl"
    write_jsonl(train_path, train_docs)
    write_jsonl(eval_path, eval_docs)
    print(  # noqa: T201 - CLI output is the interface
        json.dumps(
            {
                "train_docs": len(train_docs),
                "eval_docs": len(eval_docs),
                "train_path": str(train_path),
                "eval_path": str(eval_path),
                "overlap_clean": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
