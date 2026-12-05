#!/usr/bin/env python3
"""Deterministic 3-seed agentic evaluation harness for Inkling-2-Mini post-training.

Scores a base model (``thinkingmachines/Inkling-2-Mini``) or a fine-tuned LoRA adapter served via:
- Local or Modal vLLM OpenAI-compatible server (``--provider openai --base-url http://localhost:8000/v1``)
- Baseten dedicated endpoint (``--provider baseten --base-url https://model-.../sync/v1`` + ``BASETEN_API_KEY``)
- OpenRouter (``--provider openrouter`` + ``OPENROUTER_API_KEY``)
- Deterministic offline mock (``--provider mock``) for CI & CPU unit tests.

Verifiable programmatic grading metrics (per item, averaged across 3 seeds):
1. ``fact_recall``: normalized atomic fact recall against ``expected_facts``.
2. ``citation_f1``: precision/recall F1 over cited URLs against ``expected_citations`` (penalizes hallucinations).
3. ``tool_schema_score``: valid JSON ``tool_call`` block matching expected tool name & required arguments.
4. ``whitecircle_score`` (optional ``--use-whitecircle``): White Circle trajectory policy score.

Composite task success score:
- Without White Circle: ``0.45 * fact_recall + 0.35 * citation_f1 + 0.20 * tool_schema_score``
- With White Circle:    ``0.35 * fact_recall + 0.30 * citation_f1 + 0.15 * tool_schema_score + 0.20 * whitecircle_score``

Two properties of a saved trajectory the harness must not lose, both reported against Halo:

- **Assistant reasoning** (Halo #314). A replayed prompt keeps each assistant turn's ``reasoning_content`` (or
  ``thinking``) instead of dropping it, so a conversation read back from an eval record renders as it was
  sampled and trains a real chain of thought rather than an empty one.
- **Per-sample seeds** (Halo #315). ``num_samples`` K draws of one item get K distinct seeds derived from the
  item's own seed, so ``pass@K`` measures K draws and not one draw counted K times.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ft_inkling.check_overlap import load_jsonl, normalize_text
from ft_inkling.whitecircle_grade import grade_trajectory

#: The keys a chat template reads an assistant turn's chain of thought from (`REASONING_KEYS` in
#: `halo/environments/episodes/messages.py`); the first one a turn carries is its reasoning.
REASONING_KEYS: tuple[str, ...] = ("reasoning_content", "thinking")


def reasoning_of(message: dict[str, Any]) -> str:
    """An assistant message's chain of thought, from either key a template reads, or an empty string."""
    for key in REASONING_KEYS:
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def prompt_messages_of(item: dict[str, Any]) -> list[dict[str, Any]]:
    """The prompt to send: every turn but the graded reply, with its reasoning and its tool calls kept.

    The graded reply is the last assistant turn, which the model is asked to produce; every earlier assistant
    turn is context and travels as sampled, ``reasoning_content`` included (Halo #314). A turn whose content is
    empty but which calls a tool is kept, because dropping it would leave the call's result without its call.
    """
    messages = [message for message in item.get("messages") or [] if isinstance(message, dict)]
    last_assistant = max(
        (index for index, message in enumerate(messages) if message.get("role") == "assistant"),
        default=None,
    )
    prompt: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if index == last_assistant:
            continue
        role = str(message.get("role") or "user")
        content = message.get("content")
        if not (str(content or "").strip() or message.get("tool_calls") or role == "tool"):
            continue
        turn: dict[str, Any] = {"role": role, "content": content if content is not None else ""}
        reasoning = reasoning_of(message)
        if reasoning:
            turn["reasoning_content"] = reasoning
        if isinstance(message.get("tool_calls"), list) and message["tool_calls"]:
            turn["tool_calls"] = message["tool_calls"]
        if role == "tool" and message.get("tool_call_id"):
            turn["tool_call_id"] = message["tool_call_id"]
        prompt.append(turn)
    return prompt


def sample_seeds(seed: int, num_samples: int) -> tuple[int, ...]:
    """The K seeds of one item's K samples: ``seed`` itself first, then draws derived from it (Halo #315).

    A seeded eval stays reproducible and the K samples of a row stay independent draws: echoing one seed into
    every sample makes a served model answer K near-identical times, and ``pass@K`` decays into ``pass@1``.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be at least 1, got {num_samples}")
    return tuple(seed + 7919 * index for index in range(num_samples))


_URL_RE = re.compile(r"https?://[^\s\]\)>\"']+")
_TOOL_BLOCK_RE = re.compile(r"```tool_call\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass
class ItemScore:
    item_id: str
    seed: int
    fact_recall: float
    citation_f1: float
    tool_schema_score: float
    whitecircle_score: float | None
    composite_score: float


@dataclass
class SeedSummary:
    seed: int
    num_items: int
    mean_fact_recall: float
    mean_citation_f1: float
    mean_tool_schema_score: float
    mean_whitecircle_score: float | None
    mean_composite_score: float


def score_fact_recall(response: str, expected_facts: Sequence[str]) -> float:
    if not expected_facts:
        return 1.0
    norm_resp = normalize_text(response)
    hits = sum(1 for fact in expected_facts if normalize_text(fact) in norm_resp)
    return round(hits / len(expected_facts), 6)


def score_citation_f1(response: str, expected_citations: Sequence[str]) -> float:
    expected = {c.strip().rstrip("/.,;").lower() for c in expected_citations if c.strip()}
    predicted = {u.strip().rstrip("/.,;").lower() for u in _URL_RE.findall(response)}
    if not expected:
        return 1.0 if not predicted else 0.0
    if not predicted:
        return 0.0
    tp = len(expected & predicted)
    if tp == 0:
        return 0.0
    precision = tp / len(predicted)
    recall = tp / len(expected)
    return round(2 * precision * recall / (precision + recall), 6)


def score_tool_schema(
    response: str,
    expected_tool_calls: Sequence[dict[str, Any]],
    *,
    served_calls: Sequence[dict[str, Any]] | None = None,
) -> float:
    """Whether the answer's tool calls match the expected names and arguments.

    ``served_calls`` is the structured form a serving engine returns on the message, which a template that
    renders tool calls emits instead of text; a call written as a ``tool_call`` fenced block counts as well, so
    both a rendered answer and a ``tool_calls`` answer are scored the same way.
    """
    if not expected_tool_calls:
        return 1.0
    parsed_calls: list[dict[str, Any]] = []
    for match in _TOOL_BLOCK_RE.finditer(response):
        try:
            obj = json.loads(match.group(1))
            if isinstance(obj, dict):
                parsed_calls.append(obj)
        except json.JSONDecodeError:
            continue
    for call in served_calls or []:
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        if not isinstance(function, dict):
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                arguments = {}
        parsed_calls.append({"name": function.get("name"), "arguments": arguments})
    if not parsed_calls:
        return 0.0

    matched = 0
    for exp in expected_tool_calls:
        exp_name = str(exp.get("name") or "")
        exp_args = exp.get("arguments") or {}
        req_keys = set(exp_args.keys()) if isinstance(exp_args, dict) else set()
        for cand in parsed_calls:
            cand_args = cand.get("arguments")
            if cand.get("name") == exp_name and isinstance(cand_args, dict) and req_keys.issubset(cand_args.keys()):
                matched += 1
                break
    return round(matched / len(expected_tool_calls), 6)


def grade_item(
    item: dict[str, Any],
    response: str,
    *,
    seed: int,
    use_whitecircle: bool = False,
    whitecircle_mode: str = "auto",
    served_calls: Sequence[dict[str, Any]] | None = None,
) -> ItemScore:
    fact_recall = score_fact_recall(response, item.get("expected_facts") or [])
    citation_f1 = score_citation_f1(response, item.get("expected_citations") or [])
    tool_schema = score_tool_schema(response, item.get("expected_tool_calls") or [], served_calls=served_calls)

    wc_score: float | None = None
    if use_whitecircle:
        grade = grade_trajectory(
            prompt_messages_of(item),
            response,
            allowed_urls=item.get("expected_citations") or [],
            mode=whitecircle_mode,
            assistant_tool_calls=served_calls,
        )
        wc_score = grade.score
        composite = 0.35 * fact_recall + 0.30 * citation_f1 + 0.15 * tool_schema + 0.20 * wc_score
    else:
        composite = 0.45 * fact_recall + 0.35 * citation_f1 + 0.20 * tool_schema

    return ItemScore(
        item_id=str(item.get("id", "unknown")),
        seed=seed,
        fact_recall=fact_recall,
        citation_f1=citation_f1,
        tool_schema_score=tool_schema,
        whitecircle_score=wc_score,
        composite_score=round(composite, 6),
    )


def _query_openai_compatible(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: Sequence[dict[str, Any]],
    seed: int,
    temperature: float,
    max_tokens: int,
    timeout: int = 120,
) -> dict[str, Any]:
    """One chat completion's message, text and structured tool calls together."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "User-Agent": "halo-ft-inkling-eval/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Inference endpoint error {exc.code} at {url}: {detail}") from exc
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices returned from {url}")
    message = choices[0].get("message") or {}
    return {
        "content": str(message.get("content") or ""),
        "tool_calls": [call for call in (message.get("tool_calls") or []) if isinstance(call, dict)],
    }


def _mock_inference(item: dict[str, Any], *, model: str, seed: int) -> str:
    """Deterministic mock model: simulates base vs fine-tuned improvement for offline testing."""
    facts = item.get("expected_facts") or []
    citations = item.get("expected_citations") or []
    tools = item.get("expected_tool_calls") or []

    is_finetuned = any(tok in model.lower() for tok in ("ft", "lora", "sft", "adapted"))
    if is_finetuned:
        tool_block = "\n".join(f"```tool_call\n{json.dumps(t, sort_keys=True)}\n```" for t in tools)
        cite_str = " ".join(f"[{c}]" for c in citations)
        facts_str = "; ".join(facts)
        return f"{tool_block}\n\nVerified answer (seed={seed}): {facts_str} {cite_str}"

    # Base model: recalls partial facts, omits tool call block, sometimes omits citation
    partial_facts = facts[: max(1, len(facts) // 2)] if facts else []
    cite_str = f"[{citations[0]}]" if (citations and seed % 2 == 0) else ""
    return f"Base answer (seed={seed}): {'; '.join(partial_facts)} {cite_str}".strip()


def evaluate_model(
    eval_items: Sequence[dict[str, Any]],
    *,
    model: str,
    seeds: Sequence[int] = (42, 43, 44),
    provider: str = "openai",  # "openai" | "baseten" | "openrouter" | "mock"
    base_url: str = "http://localhost:8000/v1",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    use_whitecircle: bool = False,
    whitecircle_mode: str = "auto",
    num_samples: int = 1,
    sample_seeds_fn: Callable[[int, int], tuple[int, ...]] = sample_seeds,
) -> dict[str, Any]:
    """Run deterministic multi-seed evaluation and return structured summary.

    ``num_samples`` draws each item K times per base seed, on K distinct seeds (:func:`sample_seeds`), so
    ``pass@K`` measures K draws (Halo #315). Each item's score is its best draw of the seed, which is what a
    pass@K over independent draws reports.
    """
    api_key = ""
    resolved_url = base_url
    if provider == "baseten":
        api_key = os.environ.get("BASETEN_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("BASETEN_API_KEY is required when --provider baseten.")
    elif provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        resolved_url = "https://openrouter.ai/api/v1"
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required when --provider openrouter.")
    elif provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    elif provider != "mock":
        raise ValueError(f"Unsupported provider {provider!r}")

    seed_summaries: list[SeedSummary] = []
    all_scores: list[dict[str, Any]] = []

    for seed in seeds:
        item_scores: list[ItemScore] = []
        for item in eval_items:
            prompt_messages = prompt_messages_of(item)
            draws: list[ItemScore] = []
            for draw_seed in sample_seeds_fn(seed, num_samples):
                if provider == "mock":
                    response = _mock_inference(item, model=model, seed=draw_seed)
                    served: list[dict[str, Any]] = []
                else:
                    served_message = _query_openai_compatible(
                        base_url=resolved_url,
                        api_key=api_key,
                        model=model,
                        messages=prompt_messages,
                        seed=draw_seed,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    response = str(served_message.get("content") or "")
                    served = served_message.get("tool_calls") or []
                draws.append(
                    grade_item(
                        item,
                        response,
                        seed=seed,
                        use_whitecircle=use_whitecircle,
                        whitecircle_mode=whitecircle_mode,
                        served_calls=served,
                    )
                )
            best = max(draws, key=lambda scored: scored.composite_score)
            item_scores.append(best)
            all_scores.extend(asdict(scored) for scored in draws)

        wc_vals = [s.whitecircle_score for s in item_scores if s.whitecircle_score is not None]
        seed_summaries.append(
            SeedSummary(
                seed=seed,
                num_items=len(item_scores),
                mean_fact_recall=round(statistics.fmean(s.fact_recall for s in item_scores), 6),
                mean_citation_f1=round(statistics.fmean(s.citation_f1 for s in item_scores), 6),
                mean_tool_schema_score=round(statistics.fmean(s.tool_schema_score for s in item_scores), 6),
                mean_whitecircle_score=round(statistics.fmean(wc_vals), 6) if wc_vals else None,
                mean_composite_score=round(statistics.fmean(s.composite_score for s in item_scores), 6),
            )
        )

    seed_composites = [s.mean_composite_score for s in seed_summaries]
    mean_score = round(statistics.fmean(seed_composites), 6)
    std_score = round(statistics.pstdev(seed_composites), 6) if len(seed_composites) > 1 else 0.0

    return {
        "model": model,
        "provider": provider,
        "seeds": list(seeds),
        "num_samples": num_samples,
        "sample_seeds": {str(seed): list(sample_seeds_fn(seed, num_samples)) for seed in seeds},
        "num_items": len(eval_items),
        "mean_composite_score": mean_score,
        "std_composite_score": std_score,
        "per_seed": [asdict(s) for s in seed_summaries],
        "items": all_scores,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic 3-seed agentic evaluation for Inkling-2-Mini.")
    parser.add_argument("--eval-data", type=Path, required=True, help="Held-out eval JSONL path.")
    parser.add_argument("--model", type=str, required=True, help="Model or adapter name to evaluate.")
    parser.add_argument(
        "--baseline-model",
        type=str,
        default=None,
        help="Optional baseline model (e.g. thinkingmachines/Inkling-2-Mini) to compare against.",
    )
    parser.add_argument(
        "--provider",
        choices=("openai", "baseten", "openrouter", "mock"),
        default="openai",
        help="Inference backend (default: openai for local/Modal vLLM).",
    )
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1", help="OpenAI-compatible base URL.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="3 evaluation seeds.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens.")
    parser.add_argument("--use-whitecircle", action="store_true", help="Enable White Circle trajectory grading.")
    parser.add_argument(
        "--whitecircle-mode",
        choices=("auto", "api", "offline"),
        default="auto",
        help="White Circle grading mode (default: auto).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help=(
            "Independent draws per item per seed, each on its own derived seed (Halo #315); the item keeps its "
            "best draw, which is what pass@K reports (default: 1)."
        ),
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save JSON evaluation report.")
    args = parser.parse_args(argv)

    eval_items = load_jsonl(args.eval_data)
    if not eval_items:
        raise ValueError(f"No evaluation records found in {args.eval_data}")

    result: dict[str, Any] = {
        "candidate": evaluate_model(
            eval_items,
            model=args.model,
            seeds=args.seeds,
            provider=args.provider,
            base_url=args.base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            use_whitecircle=args.use_whitecircle,
            whitecircle_mode=args.whitecircle_mode,
            num_samples=args.num_samples,
        )
    }

    if args.baseline_model:
        baseline = evaluate_model(
            eval_items,
            model=args.baseline_model,
            seeds=args.seeds,
            provider=args.provider,
            base_url=args.base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            use_whitecircle=args.use_whitecircle,
            whitecircle_mode=args.whitecircle_mode,
            num_samples=args.num_samples,
        )
        result["baseline"] = baseline
        result["delta"] = round(
            result["candidate"]["mean_composite_score"] - baseline["mean_composite_score"],
            6,
        )

    payload = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)  # noqa: T201 - CLI output is the interface
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
