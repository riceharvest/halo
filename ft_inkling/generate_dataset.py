#!/usr/bin/env python3
"""Synthetic long-context tool-use & grounded technical QA dataset generator.

Supports:
- Nebius Token Factory (``NEBIUS_API_KEY`` -> ``https://api.studio.nebius.com/v1/chat/completions``)
- OpenRouter (``OPENROUTER_API_KEY`` -> ``https://openrouter.ai/api/v1/chat/completions``)
- Baseten Model APIs (``BASETEN_API_KEY`` -> ``https://inference.baseten.co/v1/chat/completions``)
- Deterministic offline mock mode (``--provider mock``) for CI and unit tests.

Every teacher call runs on a bounded thread pool (``--workers``, 16 by default) and is retried per item on a
transient status, so one dropped connection costs one row rather than the batch.

Outputs:
- Halo SFT-compatible ``train.jsonl`` and held-out ``eval.jsonl`` (``messages`` format + verifiable
  ground-truth metadata: ``expected_facts``, ``expected_citations``, ``expected_tool_calls``).
- Automatic 0% train/eval contamination verification via ``ft_inkling.check_overlap``.
- Auto-generated HuggingFace Dataset Card (``README.md``) crediting the White Circle Halo Competition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

from ft_inkling.check_overlap import check_records_overlap, load_jsonl
from ft_inkling.openrouter_decisions import (
    DECISION_MODEL_FREE,
    DEFAULT_MIN_SIGNAL_DENSITY,
    DocumentDecision,
    gate_documents,
)

logger = logging.getLogger(__name__)

NEBIUS_ENDPOINT = "https://api.studio.nebius.com/v1/chat/completions"
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
BASETEN_ENDPOINT = "https://inference.baseten.co/v1/chat/completions"

DEFAULT_NEBIUS_MODEL = "Qwen/Qwen3-235B-A22B-Instruct-2507"
DEFAULT_OPENROUTER_MODEL = "anthropic/claude-3.7-sonnet"
DEFAULT_BASETEN_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast"

#: Concurrent teacher calls one generation run makes: a 1,000-row batch is wall-clock bound on the pool.
DEFAULT_WORKERS = 16
#: Attempts per item before its row is dropped, and the first backoff the retry waits.
DEFAULT_CALL_ATTEMPTS = 3
RETRY_BASE_DELAY_S = 1.0
RETRY_MAX_DELAY_S = 20.0
#: HTTP statuses a later attempt clears: rate limits, proxy hiccups and provider-side 5xx.
RETRYABLE_HTTP_STATUS: frozenset[int] = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
#: Set to ``1`` to use a DeepSeek teacher; the track's model card keeps its output out of the SFT set.
ALLOW_DEEPSEEK_ENV = "FT_INKLING_ALLOW_DEEPSEEK"
#: The DeepSeek teacher ids, matched on their own name so ``deepseekish/not-a-teacher`` passes.
DEEPSEEK_MODEL_PATTERN = re.compile(r"(?<![a-z0-9])deep[\s._\-]*seek(?![a-z])")

SYSTEM_PROMPT = (
    "You are a grounded technical research assistant trained on long-context engineering documentation. "
    "Use structured tool calls when looking up evidence, cite exact source URLs in square brackets "
    "like [https://...], never fabricate citations, and return concise, verifiable technical answers."
)

GENERATION_PROMPT_TEMPLATE = """\
You are creating a high-signal, long-context grounded technical QA and tool-use training example.
Given the following source document, produce ONE strict JSON object with these keys:
- "question": a realistic multi-part engineering question answerable strictly from the document.
- "tool_calls": a list of 1-2 objects, each with {{"name": "doc_search" | "verify_spec", "arguments": {{"query": str, "source_url": str}}}}.
- "answer": a thorough, grounded technical answer citing [SOURCE_URL] inline.
- "expected_facts": a list of 3-5 short atomic factual phrases that MUST appear in a correct answer.
- "expected_citations": a list containing the exact source URL(s) cited.

SOURCE_TITLE: {title}
SOURCE_URL: {source_url}
SOURCE_DATE: {source_date}
DOCUMENT:
{markdown}

Return ONLY valid JSON with no surrounding prose."""


@dataclass
class ProviderConfig:
    provider: str  # "nebius" | "openrouter" | "mock"
    model: str
    endpoint: str
    api_key_env: str

    @property
    def label(self) -> str:
        return f"{self.provider}: {self.model}"

    def with_model(self, model: str) -> ProviderConfig:
        """The same provider on another teacher, for a per-document rung of the ladder."""
        return replace(self, model=model)


def resolve_decision_mode(flag: str, provider: str, *, api_key_env: str = "OPENROUTER_API_KEY") -> str:
    """Resolve ``--decision-gate``: ``auto`` asks the decision model only where a key and a real provider exist.

    A run that cannot reach the decision model says so through the gate report instead of pretending it filtered,
    and the mock provider gets the deterministic local stand-in so a dry run and a unit test still exercise the
    code path that drops a thin document.
    """
    if flag != "auto":
        return flag
    if provider == "mock":
        return "mock"
    return "api" if os.environ.get(api_key_env, "").strip() else "off"


def predict_teacher(decision: DocumentDecision) -> str | None:
    """The teacher a gated document goes to, or ``None`` when the gate kept it under no rung."""
    return None if decision.rung is None else decision.rung.model


class DeniedTeacherModelError(RuntimeError):
    """A teacher id is on the DeepSeek denylist and ``FT_INKLING_ALLOW_DEEPSEEK`` is not ``1``."""


class TransientHTTPError(RuntimeError):
    """A provider call failed on a status, or a socket, that a later attempt can clear."""


def deepseek_allowed() -> bool:
    """Whether this process may call a DeepSeek teacher (``FT_INKLING_ALLOW_DEEPSEEK=1``)."""
    return os.environ.get(ALLOW_DEEPSEEK_ENV, "0").strip() == "1"


def is_deepseek_model(model: str) -> bool:
    """Whether a teacher id names DeepSeek, so its output stays out of the SFT set by default."""
    return bool(DEEPSEEK_MODEL_PATTERN.search(model.strip().lower()))


def reject_denied_teacher(model: str, *, provider: str) -> str:
    """Return ``model`` unchanged, or raise :class:`DeniedTeacherModelError` when it names a DeepSeek teacher.

    Every provider is checked, because the denylist is a property of the teacher: a launch that renamed the
    provider would otherwise carry DeepSeek output into the SFT rows unnoticed.
    """
    if not deepseek_allowed() and is_deepseek_model(model):
        raise DeniedTeacherModelError(
            f"teacher model {model!r} from provider {provider!r} is on the DeepSeek denylist; "
            f"pass a non-DeepSeek teacher id for that provider, or set {ALLOW_DEEPSEEK_ENV}=1 to accept "
            f"DeepSeek-generated rows into this run"
        )
    return model


def request_payload(
    cfg: ProviderConfig,
    prompt: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 1400,
) -> dict[str, Any]:
    """The JSON body one chat-completion call sends.

    A DeepSeek reasoning endpoint refuses ``max_tokens`` outright, so that body carries none and the provider's
    own ceiling applies; every other teacher gets the caller's cap.
    """
    payload: dict[str, Any] = {
        "model": cfg.model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": "You output strictly valid JSON."},
            {"role": "user", "content": prompt},
        ],
    }
    if not is_deepseek_model(cfg.model):
        payload["max_tokens"] = max_tokens
    return payload


def _call_chat_completion_with_retry(
    cfg: ProviderConfig,
    prompt: str,
    *,
    attempts: int = DEFAULT_CALL_ATTEMPTS,
    **kwargs: Any,
) -> str:
    """One teacher call, retried on a transient failure so a single blip costs no row of a large batch.

    A rate limit, a provider-side 5xx or a dropped socket is waited out with an exponential backoff and the same
    prompt is sent again. A raised final :class:`RuntimeError` names the attempts it made, so a caller that drops
    the row logs why rather than an empty message.
    """
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return _call_chat_completion(cfg, prompt, **kwargs)
        except (TransientHTTPError, urllib.error.URLError, TimeoutError) as exc:
            last = exc
            if attempt >= attempts:
                break
            time.sleep(min(RETRY_BASE_DELAY_S * 2 ** (attempt - 1), RETRY_MAX_DELAY_S))
    raise RuntimeError(f"{cfg.provider} call failed after {attempts} attempt(s): {last}") from last


T = TypeVar("T")


def parallel_map(
    work: Callable[[int, Any], T],
    items: Sequence[Any],
    *,
    workers: int = DEFAULT_WORKERS,
    what: str = "item",
) -> list[T]:
    """Run ``work(index, item)`` over ``items`` on at most ``workers`` threads and keep the input order.

    The output does not depend on which call finished first: results come back by index, so a rerun of the same
    inputs writes the same rows in the same order. An item whose call raised after its retries is left out and
    named in a warning, which is the difference between losing one row of a 1,000-row batch and losing the batch.
    """
    if not items:
        return []

    def run(index: int, item: Any) -> tuple[int, T | None, str]:
        try:
            return index, work(index, item), ""
        except Exception as exc:  # noqa: BLE001 - one item's failure must not stop the batch
            return index, None, f"{type(exc).__name__}: {exc}"

    limit = max(1, min(int(workers), len(items)))
    pairs = list(enumerate(items))
    if limit == 1:
        outcomes = [run(index, item) for index, item in pairs]
    else:
        with ThreadPoolExecutor(max_workers=limit) as pool:
            outcomes = list(pool.map(lambda pair: run(*pair), pairs))

    results: list[T] = []
    failed: list[str] = []
    for index, value, error in outcomes:
        if error:
            failed.append(f"#{index} ({error})")
        else:
            results.append(value)  # type: ignore[arg-type] - a success never carries a None result
    if failed:
        logger.warning(
            "%d of %d %s calls failed after retries and were dropped: %s",
            len(failed),
            len(items),
            what,
            "; ".join(failed[:5]),
        )
    return results


def resolve_provider(provider: str, model: str | None = None) -> ProviderConfig:
    """The endpoint, key variable and teacher id one provider name resolves to.

    A resolved teacher goes through :func:`reject_denied_teacher`, so a DeepSeek id is refused here whatever
    caller asked for it; Baseten's default teacher is one, which makes ``FT_INKLING_ALLOW_DEEPSEEK=1`` the switch
    that opens that provider.
    """
    if provider == "nebius":
        cfg = ProviderConfig(
            provider="nebius",
            model=model or DEFAULT_NEBIUS_MODEL,
            endpoint=NEBIUS_ENDPOINT,
            api_key_env="NEBIUS_API_KEY",
        )
    elif provider == "openrouter":
        cfg = ProviderConfig(
            provider="openrouter",
            model=model or DEFAULT_OPENROUTER_MODEL,
            endpoint=OPENROUTER_ENDPOINT,
            api_key_env="OPENROUTER_API_KEY",
        )
    elif provider == "baseten":
        cfg = ProviderConfig(
            provider="baseten",
            model=model or DEFAULT_BASETEN_MODEL,
            endpoint=BASETEN_ENDPOINT,
            api_key_env="BASETEN_API_KEY",
        )
    elif provider == "mock":
        return ProviderConfig(
            provider="mock",
            model=model or "deterministic-local-mock",
            endpoint="",
            api_key_env="",
        )
    else:
        raise ValueError(f"Unsupported provider {provider!r}; expected 'nebius', 'openrouter', 'baseten', or 'mock'.")
    reject_denied_teacher(cfg.model, provider=provider)
    return cfg


def _call_chat_completion(
    cfg: ProviderConfig,
    prompt: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 1400,
    timeout: int = 120,
) -> str:
    api_key = os.environ.get(cfg.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing {cfg.api_key_env} for provider {cfg.provider!r}.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "halo-ft-inkling/1.0",
    }
    if cfg.provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/whitecircle/halo"
        headers["X-Title"] = "Halo Competition ft-inkling"

    payload = request_payload(cfg, prompt, temperature=temperature, max_tokens=max_tokens)
    req = urllib.request.Request(
        cfg.endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        error = TransientHTTPError if exc.code in RETRYABLE_HTTP_STATUS else RuntimeError
        raise error(f"{cfg.provider} API error {exc.code}: {body}") from exc

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"{cfg.provider} returned empty choices")
    content = choices[0].get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"{cfg.provider} returned empty message content")
    return content.strip()


def _extract_json_object(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in model response: {raw[:200]!r}")
    return json.loads(cleaned[start : end + 1])


def _extract_key_phrases(markdown: str, limit: int = 3) -> list[str]:
    """Deterministically pull grounded factual phrases from markdown for mock/offline generation."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", markdown) if len(s.strip()) >= 20]
    phrases: list[str] = []
    for sent in sentences:
        words = [w.strip("`*#()[].,:;\"'") for w in sent.split()]
        words = [w for w in words if w]
        if len(words) >= 4:
            phrases.append(" ".join(words[:5]))
        if len(phrases) >= limit:
            break
    if not phrases:
        phrases = [markdown.strip()[:40] or "grounded technical specification"]
    return phrases


def _mock_generate_qa(doc: dict[str, Any]) -> dict[str, Any]:
    title = str(doc.get("title") or "Technical Document")
    url = str(doc.get("source_url") or "")
    split = str(doc.get("split") or "train")
    markdown = str(doc.get("markdown") or "")
    facts = _extract_key_phrases(markdown, limit=3)
    tool_calls = [
        {
            "name": "doc_search",
            "arguments": {"query": title, "source_url": url},
        }
    ]
    fact_bullets = "\n".join(f"- {fact} [{url}]" for fact in facts)
    answer = f"```tool_call\n{json.dumps(tool_calls[0])}\n```\n\n{title} ({split}) [{url}]:\n{fact_bullets}"
    return {
        "question": f"List verified facts in {title} ({split}).",
        "tool_calls": tool_calls,
        "answer": answer,
        "expected_facts": facts,
        "expected_citations": [url] if url else [],
    }


def format_halo_sft_example(
    doc: dict[str, Any],
    qa: dict[str, Any],
    *,
    generator_label: str,
    example_index: int,
) -> dict[str, Any]:
    """Build a Halo SFT ``messages`` record with verifiable evaluation metadata."""
    split = str(doc.get("split") or "train")
    source_url = str(doc.get("source_url") or "").strip().rstrip("/").lower()
    source_date = str(doc.get("source_date") or "")
    title = str(doc.get("title") or "")
    markdown = str(doc.get("markdown") or "")

    user_content = (
        f"Context Document: {title}\n"
        f"Source URL: {source_url}\n"
        f"Date: {source_date}\n\n"
        f"<document>\n{markdown}\n</document>\n\n"
        f"Task: {qa['question']}"
    )

    assistant_content = str(qa["answer"]).strip()
    tool_calls = qa.get("tool_calls") or []
    if tool_calls and "```tool_call" not in assistant_content:
        tool_block = "\n".join(f"```tool_call\n{json.dumps(tc, sort_keys=True)}\n```" for tc in tool_calls)
        assistant_content = f"{tool_block}\n\n{assistant_content}"

    expected_citations = [
        str(c).strip().rstrip("/").lower()
        for c in (qa.get("expected_citations") or ([source_url] if source_url else []))
    ]
    expected_facts = [str(f).strip() for f in (qa.get("expected_facts") or []) if str(f).strip()]

    digest = hashlib.sha256(f"{split}:{source_url}:{example_index}:{qa['question']}".encode()).hexdigest()[:12]
    return {
        "id": f"ft-inkling-{split}-{example_index:05d}-{digest}",
        "split": split,
        "source_url": source_url,
        "source_date": source_date,
        "generator": generator_label,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "expected_facts": expected_facts,
        "expected_citations": expected_citations,
        "expected_tool_calls": tool_calls,
    }


def _qa_example(doc: dict[str, Any], cfg: ProviderConfig, *, index: int, routed: str | None) -> dict[str, Any]:
    """One document's QA example, on ``cfg``'s teacher or on the ladder rung the gate routed to it."""
    doc_cfg = cfg.with_model(routed) if routed else cfg
    if doc_cfg.provider == "mock":
        qa = _mock_generate_qa(doc)
    else:
        prompt = GENERATION_PROMPT_TEMPLATE.format(
            title=doc.get("title", ""),
            source_url=doc.get("source_url", ""),
            source_date=doc.get("source_date", ""),
            markdown=str(doc.get("markdown", ""))[:20000],
        )
        raw = _call_chat_completion_with_retry(doc_cfg, prompt)
        qa = _extract_json_object(raw)
    return format_halo_sft_example(doc, qa, generator_label=doc_cfg.label, example_index=index)


def generate_split_examples(
    docs: Sequence[dict[str, Any]],
    cfg: ProviderConfig,
    *,
    teacher_for: Sequence[str | None] | None = None,
    workers: int = DEFAULT_WORKERS,
) -> list[dict[str, Any]]:
    """Generate one QA example per document, on ``cfg``'s teacher or on the ladder rung the gate routed to it.

    ``teacher_for`` is one entry per document: the rung the decision gate routed that document to, or ``None`` to
    keep the provider's own model. The rung is a per-document override, not a second provider, so a run's row
    labels still name the provider it called. Documents are generated on ``workers`` threads and land by index, so
    a faster document never reorders the split; a document whose call failed after its retries is dropped.
    """

    def one(index: int, doc: dict[str, Any]) -> dict[str, Any]:
        routed = teacher_for[index] if teacher_for is not None else None
        return _qa_example(doc, cfg, index=index, routed=routed)

    return parallel_map(one, docs, workers=workers, what=f"{cfg.provider} QA document")


def render_hf_dataset_card(
    *,
    dataset_repo: str,
    train_count: int,
    eval_count: int,
    generators: Sequence[str],
    overlap_report: dict[str, Any],
) -> str:
    """Generate a HuggingFace Dataset Card explicitly crediting the White Circle Halo Competition."""
    gen_bullets = "\n".join(f"- `{g}`" for g in generators)
    return f"""---
license: apache-2.0
task_categories:
  - question-answering
  - text-generation
language:
  - en
tags:
  - white-circle-halo-competition
  - halo
  - inkling-2-mini
  - long-context
  - tool-use
  - post-training
pretty_name: Inkling-2-Mini Long-Context Grounded Tool-Use Dataset
---

# {dataset_repo}

This dataset was created for the **White Circle Halo Competition** (`ft-inkling` track) to post-train
`thinkingmachines/Inkling-2-Mini` with Halo 1×B200 LoRA SFT.

## Dataset Summary

- **Training examples (`train.jsonl`)**: {train_count}
- **Held-out evaluation examples (`eval.jsonl`)**: {eval_count}
- **Format**: Halo SFT `messages` (`system`, `user`, `assistant`) with structured `tool_call` blocks,
  grounded inline URL citations, and verifiable evaluation fields (`expected_facts`,
  `expected_citations`, `expected_tool_calls`).

## Provenance & Synthetic Generation

- **Web corpus collection**: Scraped with Firecrawl (`ft_inkling/scrape_firecrawl.py`) using strict
  disjoint source domains and publication-date separation between train and held-out eval.
- **Synthetic QA & tool-use generators**:
{gen_bullets}

## Contamination Verification (0% Train/Eval Overlap)

Verified automatically by `ft_inkling/check_overlap.py`:

- `clean`: `{overlap_report.get("clean")}`
- `exact_matches`: `{overlap_report.get("exact_matches")}`
- `url_matches`: `{overlap_report.get("url_matches")}`
- `ngram_matches` (n={overlap_report.get("ngram_size", 8)}): `{overlap_report.get("ngram_matches")}`
- `max_observed_ngram_overlap`: `{overlap_report.get("max_observed_ngram_overlap")}`

## License

Apache-2.0 (see White Circle Halo Competition Terms).
"""


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Halo SFT + eval JSONL datasets and HF Dataset Card.")
    parser.add_argument("--train-docs", type=Path, required=True, help="Scraped train docs JSONL.")
    parser.add_argument("--eval-docs", type=Path, required=True, help="Scraped eval docs JSONL.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/ft_inkling"), help="Output directory.")
    parser.add_argument(
        "--provider",
        choices=("nebius", "openrouter", "baseten", "mock"),
        default="nebius",
        help="Generator provider for train split (default: nebius).",
    )
    parser.add_argument("--model", type=str, default=None, help="Override generator model ID.")
    parser.add_argument(
        "--eval-provider",
        choices=("nebius", "openrouter", "baseten", "mock"),
        default=None,
        help="Optional distinct provider for eval split (e.g. openrouter).",
    )
    parser.add_argument("--eval-model", type=str, default=None, help="Override eval generator model ID.")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Concurrent teacher calls, one document per call (default: %(default)s).",
    )
    parser.add_argument(
        "--decision-gate",
        choices=("auto", "off", "api", "mock"),
        default="auto",
        help=(
            "Filter the scraped documents through the OpenRouter Decisions API before a teacher reads one: 'api' "
            "asks the decision model, 'mock' is the deterministic local stand-in, 'off' keeps every document, and "
            "'auto' picks mock for the mock provider and api where an OPENROUTER_API_KEY exists (default: auto)."
        ),
    )
    parser.add_argument(
        "--decision-model",
        type=str,
        default=DECISION_MODEL_FREE,
        help=f"Decision model (default: {DECISION_MODEL_FREE}, $0.00 per Mtok).",
    )
    parser.add_argument(
        "--min-signal-density",
        type=int,
        default=DEFAULT_MIN_SIGNAL_DENSITY,
        help="0-based technical density a document needs to be kept (default: %(default)s).",
    )
    parser.add_argument(
        "--follow-teacher-ladder",
        action="store_true",
        help=(
            "Generate each document with the rung the gate routed it to, cheapest first "
            "(deepseek/deepseek-v4.1-flash-1017 -> anthropic/claude-haiku-5.5 -> google/gemini-4-neon). "
            "Needs --provider openrouter, the provider those ids serve."
        ),
    )
    parser.add_argument(
        "--dataset-repo",
        type=str,
        default="dario/halo-ft-inkling-longctx-tooluse",
        help="Target HuggingFace dataset repo ID for the generated Dataset Card.",
    )
    args = parser.parse_args(argv)

    train_cfg = resolve_provider(args.provider, args.model)
    eval_cfg = resolve_provider(args.eval_provider or args.provider, args.eval_model or args.model)
    if args.follow_teacher_ladder and "openrouter" not in (train_cfg.provider, eval_cfg.provider):
        raise ValueError(
            "--follow-teacher-ladder routes to the OpenRouter ids in the teacher ladder, so one of the splits has "
            "to be generated with --provider openrouter or --eval-provider openrouter"
        )

    train_docs = load_jsonl(args.train_docs)
    eval_docs = load_jsonl(args.eval_docs)

    train_mode = resolve_decision_mode(args.decision_gate, train_cfg.provider)
    eval_mode = resolve_decision_mode(args.decision_gate, eval_cfg.provider)
    train_gated, train_gate = gate_documents(
        train_docs, mode=train_mode, model=args.decision_model, min_signal_density=args.min_signal_density
    )
    eval_gated, eval_gate = gate_documents(
        eval_docs, mode=eval_mode, model=args.decision_model, min_signal_density=args.min_signal_density
    )
    if not train_gated:
        raise RuntimeError(
            f"the decision gate kept no training document of {len(train_docs)} (mode {train_mode}); "
            f"lower --min-signal-density or widen the scrape"
        )
    if not eval_gated:
        raise RuntimeError(
            f"the decision gate kept no held-out document of {len(eval_docs)} (mode {eval_mode}); "
            f"lower --min-signal-density or widen the scrape"
        )

    train_kept = [doc for doc, _ in train_gated]
    eval_kept = [doc for doc, _ in eval_gated]
    train_examples = generate_split_examples(
        train_kept,
        train_cfg,
        teacher_for=[predict_teacher(decision) for _, decision in train_gated] if args.follow_teacher_ladder else None,
        workers=args.workers,
    )
    eval_examples = generate_split_examples(
        eval_kept,
        eval_cfg,
        teacher_for=[predict_teacher(decision) for _, decision in eval_gated] if args.follow_teacher_ladder else None,
        workers=args.workers,
    )

    report = check_records_overlap(train_examples, eval_examples, ngram_size=8, max_ngram_overlap=0.0)
    if not report.clean:
        raise RuntimeError(
            f"Generated train/eval overlap detected: exact={report.exact_matches}, "
            f"url={report.url_matches}, ngram={report.ngram_matches}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.jsonl"
    eval_path = args.output_dir / "eval.jsonl"
    card_path = args.output_dir / "README.md"
    report_path = args.output_dir / "overlap_report.json"
    gate_path = args.output_dir / "decision_gate.json"

    write_jsonl(train_path, train_examples)
    write_jsonl(eval_path, eval_examples)
    report_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    gate_report = {"train": train_gate, "eval": eval_gate, "follow_teacher_ladder": args.follow_teacher_ladder}
    gate_path.write_text(json.dumps(gate_report, indent=2) + "\n", encoding="utf-8")

    generators = sorted({example["generator"] for example in (*train_examples, *eval_examples)})
    card = render_hf_dataset_card(
        dataset_repo=args.dataset_repo,
        train_count=len(train_examples),
        eval_count=len(eval_examples),
        generators=generators,
        overlap_report=report.to_dict(),
    )
    card_path.write_text(card, encoding="utf-8")

    print(  # noqa: T201 - CLI output is the interface
        json.dumps(
            {
                "train_path": str(train_path),
                "eval_path": str(eval_path),
                "dataset_card": str(card_path),
                "train_count": len(train_examples),
                "eval_count": len(eval_examples),
                "generators": generators,
                "overlap_clean": report.clean,
                "decision_gate": gate_path.name,
                "documents_dropped": train_gate["documents_dropped"] + eval_gate["documents_dropped"],
                "decision_models": sorted({train_gate["decision_model"], eval_gate["decision_model"]}),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
