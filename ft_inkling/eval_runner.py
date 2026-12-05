#!/usr/bin/env python3
"""Ask a served model for one answer per task per seed, then grade every answer by executing it.

:mod:`ft_inkling.eval_verifier` grades code and never talks to a model; this module is the other half. It
renders each task's recorded chat messages, sends them to an OpenAI-compatible endpoint, saves the raw
answers, and hands each one to :func:`ft_inkling.eval_verifier.grade_response`. Every number in the report
is therefore a verifier verdict about executed code, never a judge's opinion and never hand-written.

Seeds. One seed is one generation pass over the same task set. Under greedy decoding (``temperature=0``,
the default) the passes are the determinism evidence a baseline needs before a fine-tune is compared with
it: identical answers across seeds mean the endpoint reproduces itself. A non-zero temperature turns the
seeds into distinct draws, and ``aggregate.pass_at_1_mean`` becomes the pass@1 of a distribution instead
of a repeated measurement; the report records which case it is.

Usage:
    python -m ft_inkling.eval_runner --base-url http://127.0.0.1:8000/v1 --model inkling2-mini \\
        --seeds 42 43 44 --out competition/artifacts/ft_inkling_base_eval_b70.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ft_inkling.eval_verifier import grade_response, load_tasks, select_tasks

#: Seeds a run samples by default: three passes, so reproduction can be shown rather than asserted.
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)

#: Header the harness sends; the endpoint may ignore it, and a proxy log shows which client asked.
USER_AGENT = "halo-ft-inkling-eval-runner/1.0"

#: Name of the environment variable an API key is read from when ``--api-key`` is not given.
DEFAULT_API_KEY_ENV = "EVAL_API_KEY"

JSON = dict[str, Any]


class GenerationError(RuntimeError):
    """An answer could not be obtained. A missing answer is a broken run, never a wrong answer."""


@dataclass(frozen=True)
class Usage:
    """Token counts the endpoint reported, summed over a pass; zero when it reports none."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0

    def add(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            requests=self.requests + other.requests,
        )


def _post_json(url: str, payload: JSON, headers: dict[str, str], timeout: float) -> JSON:
    """POST one JSON body and decode the JSON reply; an HTTP error carries the endpoint's own message."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise GenerationError(f"endpoint error {exc.code} at {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise GenerationError(f"endpoint unreachable at {url}: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise GenerationError(f"endpoint at {url} did not answer with JSON: {exc}") from exc


def answer_one(
    task: JSON,
    *,
    base_url: str,
    model: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    api_key: str = "",
    timeout: float = 600.0,
    transport: Callable[[str, JSON, dict[str, str], float], JSON] = _post_json,
) -> tuple[str, Usage]:
    """One task's chat completion: the assistant text and the usage the endpoint reported."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": list(task["messages"]),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    reply = transport(url, payload, headers, timeout)
    choices = reply.get("choices") or []
    if not choices:
        raise GenerationError(f"no choices in the reply for task {task['id']!r}")
    content = str((choices[0].get("message") or {}).get("content") or "")
    reported = reply.get("usage") or {}
    usage = Usage(
        prompt_tokens=int(reported.get("prompt_tokens") or 0),
        completion_tokens=int(reported.get("completion_tokens") or 0),
        requests=1,
    )
    return content, usage


def generate_pass(
    tasks: Sequence[JSON],
    *,
    base_url: str,
    model: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    api_key: str = "",
    timeout: float = 600.0,
    concurrency: int = 4,
    transport: Callable[[str, JSON, dict[str, str], float], JSON] = _post_json,
) -> tuple[dict[str, str], Usage, dict[str, str]]:
    """Answers for every task in one pass: ``(by_task_id, usage, task_id -> error)``.

    Tasks are asked concurrently because each answer is dominated by the endpoint's own decoding, but a
    failure is per task: one unreachable request does not lose the answers already received.
    """
    answers: dict[str, str] = {}
    errors: dict[str, str] = {}
    usage = Usage()

    def ask(task: JSON) -> tuple[JSON, str | None, Usage, str]:
        try:
            content, reported = answer_one(
                task,
                base_url=base_url,
                model=model,
                seed=seed,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=api_key,
                timeout=timeout,
                transport=transport,
            )
        except GenerationError as exc:
            return task, None, Usage(), str(exc)
        return task, content, reported, ""

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for task, content, reported, error in pool.map(ask, tasks):
            usage = usage.add(reported)
            if content is None:
                errors[str(task["id"])] = error or "unknown error"
            else:
                answers[str(task["id"])] = content
    return answers, usage, errors


def _per_category(rows: Sequence[JSON]) -> dict[str, JSON]:
    """Pass rate and failure modes for each task category, so a score says where it came from."""
    by_category: dict[str, list[JSON]] = {}
    for row in rows:
        by_category.setdefault(str(row.get("category") or "uncategorised"), []).append(row)
    summary: dict[str, JSON] = {}
    for category in sorted(by_category):
        members = by_category[category]
        correct = sum(1 for row in members if row["correct"])
        reasons: dict[str, int] = {}
        for row in members:
            if row["correct"]:
                continue
            key = str(row.get("failure_reason") or "unknown")
            reasons[key] = reasons.get(key, 0) + 1
        summary[category] = {
            "num_tasks": len(members),
            "num_correct": correct,
            "pass_rate": round(correct / len(members), 6),
            "failure_reasons": dict(sorted(reasons.items())),
        }
    return summary


def _graded_row(task: JSON, response: str | None, error: str, timeout: float | None) -> JSON:
    """One task's verdict, carrying the request outcome when the answer never arrived."""
    row: JSON = {"id": str(task["id"]), "category": str(task.get("category") or "")}
    if response is None:
        row.update(
            {
                "correct": False,
                "failure_reason": "generation_failed",
                "detail": error[:400],
                "parity_delta": None,
                "measured_ms": None,
                "baseline_ms": None,
                "speedup": None,
            }
        )
        return row
    result = grade_response(task, response, timeout=timeout)
    graded = result.to_dict()
    graded.pop("task_id", None)
    graded.pop("metrics", None)
    row.update(graded)
    return row


def evaluate(
    tasks: Sequence[JSON],
    *,
    base_url: str,
    model: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    temperature: float = 0.0,
    max_tokens: int = 3000,
    api_key: str = "",
    timeout: float | None = None,
    request_timeout: float = 600.0,
    concurrency: int = 4,
    hardware_label: str = "",
    transport: Callable[[str, JSON, dict[str, str], float], JSON] = _post_json,
    log: Callable[[str], None] | None = None,
) -> JSON:
    """Generate and grade every task for every seed, returning the receipt as a JSON-serialisable dict."""
    say = log or (lambda _message: None)
    per_seed: list[JSON] = []
    total_usage = Usage()

    for seed in seeds:
        started = time.time()
        say(f"seed {seed}: asking {len(tasks)} tasks of {model} at {base_url}")
        answers, usage, errors = generate_pass(
            tasks,
            base_url=base_url,
            model=model,
            seed=seed,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            timeout=request_timeout,
            concurrency=concurrency,
            transport=transport,
        )
        total_usage = total_usage.add(usage)
        rows = [
            _graded_row(task, answers.get(str(task["id"])), errors.get(str(task["id"]), ""), timeout) for task in tasks
        ]
        correct = sum(1 for row in rows if row["correct"])
        failures: dict[str, int] = {}
        for row in rows:
            if row["correct"]:
                continue
            key = str(row.get("failure_reason") or "unknown")
            failures[key] = failures.get(key, 0) + 1
        per_seed.append(
            {
                "seed": seed,
                "wall_seconds": round(time.time() - started, 3),
                "num_tasks": len(rows),
                "num_correct": correct,
                "pass_at_1": round(correct / len(rows), 6) if rows else 0.0,
                "failure_reasons": dict(sorted(failures.items())),
                "per_category": _per_category(rows),
                "generation_errors": dict(sorted(errors.items())),
                "answers": {str(task["id"]): answers[str(task["id"])] for task in tasks if str(task["id"]) in answers},
                "rows": rows,
            }
        )
        say(f"seed {seed}: {correct}/{len(rows)} passed in {per_seed[-1]['wall_seconds']}s")

    pass_rates = [float(pass_["pass_at_1"]) for pass_ in per_seed]
    categories: dict[str, list[float]] = {}
    for pass_ in per_seed:
        for category, summary in pass_["per_category"].items():
            categories.setdefault(category, []).append(float(summary["pass_rate"]))
    same_answers = len({tuple(sorted(pass_["answers"].items())) for pass_ in per_seed}) <= 1

    return {
        "mode": "generate-and-grade",
        "endpoint": {"base_url": base_url, "model": model},
        "hardware": hardware_label,
        "num_tasks": len(tasks),
        "seeds": list(seeds),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "usage": {
            "requests": total_usage.requests,
            "prompt_tokens": total_usage.prompt_tokens,
            "completion_tokens": total_usage.completion_tokens,
        },
        "per_seed": per_seed,
        "aggregate": {
            "pass_at_1_mean": round(statistics.fmean(pass_rates), 6) if pass_rates else 0.0,
            "pass_at_1_min": min(pass_rates) if pass_rates else 0.0,
            "pass_at_1_max": max(pass_rates) if pass_rates else 0.0,
            "identical_answers_across_seeds": same_answers,
            "per_category_mean": {
                name: round(statistics.fmean(rates), 6) for name, rates in sorted(categories.items())
            },
        },
    }


def without_answers(report: JSON) -> JSON:
    """The receipt without the raw answer text: verdicts stay, prose moves to ``--responses-out``."""
    lean = json.loads(json.dumps(report))
    for pass_ in lean["per_seed"]:
        pass_.pop("answers", None)
    return lean


def write_responses(report: JSON, path: Path) -> int:
    """Write one ``{"id", "seed", "response"}`` row per graded answer, ready for ``--responses``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8") as handle:
        for pass_ in report["per_seed"]:
            for task_id in sorted(pass_["answers"]):
                handle.write(
                    json.dumps({"id": task_id, "seed": pass_["seed"], "response": pass_["answers"][task_id]}) + "\n"
                )
                written += 1
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: generate and grade a served model against the committed task set, writing one receipt."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_inkling.eval_runner",
        description="Generate answers from an OpenAI-compatible endpoint and grade them by executing the code.",
    )
    parser.add_argument(
        "--tasks", type=Path, default=Path(__file__).with_name("eval_tasks.jsonl"), help="task JSONL to grade against"
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1",
    )
    parser.add_argument("--model", default="inkling2-mini", help="model name the endpoint serves")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="one generation pass per seed"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="0.0 is greedy and makes the seeds a determinism check"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=3000,
        help="per-answer cap; this model thinks in `content` before its code block",
    )
    parser.add_argument("--concurrency", type=int, default=4, help="answers asked in flight at once")
    parser.add_argument("--request-timeout", type=float, default=600.0, help="seconds one chat completion may take")
    parser.add_argument("--eval-timeout", type=float, default=None, help="override each task's own execution budget")
    parser.add_argument("--api-key", default=None, help="sent as a bearer token; prefer --api-key-env")
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help=f"environment variable holding the key (default: {DEFAULT_API_KEY_ENV})",
    )
    parser.add_argument(
        "--hardware-label", default="", help="where this ran, e.g. 'Arc Pro B70 (local)'; recorded verbatim"
    )
    parser.add_argument("--only", default="", help="comma-separated task ids; default is the whole file")
    parser.add_argument("--out", type=Path, default=None, help="receipt JSON path")
    parser.add_argument("--responses-out", type=Path, default=None, help="also write the raw answers as JSONL")
    args = parser.parse_args(argv)

    api_key = args.api_key if args.api_key is not None else os.environ.get(args.api_key_env, "")
    try:
        tasks = select_tasks(load_tasks(args.tasks), args.only)
    except ValueError as exc:
        parser.error(str(exc))

    report = evaluate(
        tasks,
        base_url=args.base_url,
        model=args.model,
        seeds=args.seeds,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        api_key=api_key,
        timeout=args.eval_timeout,
        request_timeout=args.request_timeout,
        concurrency=args.concurrency,
        hardware_label=args.hardware_label,
        log=lambda message: print(message, file=sys.stderr, flush=True),  # noqa: T201 - CLI progress
    )
    report["tasks"] = str(args.tasks)

    if args.responses_out is not None:
        report["responses_file"] = str(args.responses_out)
        report["responses_written"] = write_responses(report, args.responses_out)
    payload = json.dumps(without_answers(report), indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)  # noqa: T201 - CLI output is the interface

    unanswered = sum(len(pass_["generation_errors"]) for pass_ in report["per_seed"])
    if unanswered:
        print(f"{unanswered} answer(s) could not be generated; the run is incomplete", file=sys.stderr)  # noqa: T201 - CLI output is the interface
        return 1
    return 0


__all__ = [
    "DEFAULT_API_KEY_ENV",
    "DEFAULT_SEEDS",
    "GenerationError",
    "Usage",
    "answer_one",
    "evaluate",
    "generate_pass",
    "main",
    "without_answers",
    "write_responses",
]

if __name__ == "__main__":
    raise SystemExit(main())
