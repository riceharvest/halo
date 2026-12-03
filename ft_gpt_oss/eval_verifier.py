#!/usr/bin/env python3
"""Sandboxed execution scoring for the `ft-gpt-oss` execution-verified bank.

The bench answers one question: does a model write code that passes the bank's tests?
Every answer is extracted, refused or accepted by a static gate, written into a throwaway
workdir and run in a child interpreter against a test the bank authored and the model
never sees. There is no rubric, no judge and no partial credit: the test either runs
correctly or it does not.

The bank is fifty tasks over ten authored systems families — weight-sync bucketing, NCCL
ring all-gather ordering, tool-call JSON repair, tool-schema validation, expert-choice
routing with capacity, micro-batch memory budgets, retry backoff, checkpoint sharding,
ragged reward aggregation and API-error repair — five variants each.

Two modes:

- ``--self-test``: no server, no model. Each task's reference implementation must pass and
  its one-defect variant must fail, through the same code path a model's answer takes. This
  is the harness proving itself and the check to run before spending a GPU minute.
- ``--base-url URL --model NAME``: drives an OpenAI-compatible chat endpoint with
  ``temperature=0`` and a per-seed ``seed``, repeats over ``--seeds``, and reports pass@1 per
  seed and the union across seeds.

The jail is the subprocess, not the gate: a child gets a scrubbed environment (no secrets,
no GPU, ``HF_HUB_OFFLINE=1``), a temp-dir cwd, one thread, a hard wall-clock budget, and is
killed as a *process group* on expiry, so a ``while True`` loop or a forked grandchild
cannot outlive it. The static AST gate is the layer in front: it refuses network, process
and eval machinery before anything runs, which is also what stops a stub from exiting 0 to
look like a pass.

Usage::

    python -m ft_gpt_oss.eval_verifier --self-test
    python -m ft_gpt_oss.eval_verifier --base-url http://localhost:8000/v1 --model ft-gpt-oss-lora --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
EVAL_TASKS_PATH = PACKAGE_DIR / "eval_tasks.jsonl"
REFERENCE_SOLUTIONS_PATH = PACKAGE_DIR / "internal" / "reference_solutions.jsonl"

#: The seeds a scored run repeats over, so a number is not one sample pretending to be a result.
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 2048
#: The bank's own per-task wall-clock budget, used when a task record names none.
DEFAULT_TIMEOUT_S = 90
DEFAULT_WORKERS = 4

#: The system turn every task is asked under, so answers differ in the answer and not the framing.
SOLVER_SYSTEM = (
    "You are a precise Python engineer. Answer with one complete, importable module inside a "
    "single ```python fenced block. No prose before or after. Use only the standard library "
    "(json, re, hashlib, math, collections) and numpy. No network, no GPU."
)

_CODE_FENCE = re.compile(r"```(?P<lang>[A-Za-z0-9_+.-]*)[ \t]*\n(?P<body>.*?)```", re.DOTALL)
_EXECUTABLE_LANGS = frozenset({"python", "python3", "py", "py3", ""})

#: Verdict vocabulary. ``NO_SHAPE_REASONS`` in :mod:`ft_gpt_oss.rlvr_reward` is the subset that
#: never earns shaping credit, so the two modules must name a reason the same way.
FAILURE_REASONS: frozenset[str] = frozenset(
    {
        "missing_code_block",
        "syntax_error",
        "forbidden_import",
        "forbidden_call",
        "timeout",
        "assertion_failed",
        "runtime_error",
        "harness_error",
    }
)

#: Module roots a solution may not import: network, process spawning and FFI. The bank's own
#: reference implementations import only numpy, json, re and hashlib, so this costs nothing
#: legitimate and closes the escape routes.
FORBIDDEN_MODULE_ROOTS: frozenset[str] = frozenset(
    {
        "socket",
        "ssl",
        "urllib",
        "http",
        "httplib",
        "requests",
        "httpx",
        "aiohttp",
        "ftplib",
        "telnetlib",
        "smtplib",
        "subprocess",
        "multiprocessing",
        "ctypes",
        "pty",
        "resource",
        "shutil",
    }
)

#: Calls a solution may not make. ``open`` is here because a task's test does not need the
#: filesystem, and reading or rewriting anything in the workdir is tampering.
FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "os.system",
        "os.popen",
        "os.fork",
        "os.forkpty",
        "os.kill",
        "os.killpg",
        "os.putenv",
        "os.setuid",
        "os.chdir",
        "eval",
        "exec",
        "compile",
        "__import__",
        "sys.exit",
        "sys.settrace",
        "sys.setprofile",
        "breakpoint",
        "exit",
        "quit",
        "input",
        "open",
        "builtins.open",
    }
)

#: Attribute prefixes refused wholesale, so a spawn or exec variant nobody listed cannot slip through.
FORBIDDEN_PREFIXES: tuple[str, ...] = ("os.exec", "os.spawn", "os.posix_spawn", "multiprocessing.")


class CodeBlockMissing(ValueError):
    """The reply carried no fenced Python block, so there is nothing to run."""


class ForbiddenCode(ValueError):
    """The reply tripped the static gate, so it is refused before it runs."""


@dataclass
class TaskResult:
    """One task's outcome under one seed."""

    task_id: str
    correct: bool
    seed: int = 0
    duration_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    extracted: bool = False
    failure_reason: str | None = None
    detail: str = ""
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        """The row this result contributes to a receipt."""
        return {
            "task_id": self.task_id,
            "seed": self.seed,
            "passed": self.correct,
            "duration_ms": round(self.duration_ms, 1),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "extracted": self.extracted,
            "failure_reason": self.failure_reason,
            "detail": self.detail[:240],
        }


@dataclass
class Receipt:
    """A whole evaluation run."""

    track: str
    mode: str
    model: str = ""
    base_url: str = ""
    seeds: Sequence[int] = field(default_factory=tuple)
    results: list[TaskResult] = field(default_factory=list)
    started_at: str = ""
    wall_clock_s: float = 0.0

    def summary(self) -> dict[str, Any]:
        """Pass@1 overall and per seed, plus the union across seeds."""
        by_seed: dict[int, list[TaskResult]] = {}
        for result in self.results:
            by_seed.setdefault(result.seed, []).append(result)
        per_seed = {
            str(seed): {
                "tasks": len(items),
                "passed": sum(1 for item in items if item.correct),
                "pass_rate": round(sum(1 for item in items if item.correct) / len(items), 4) if items else None,
                "mean_duration_ms": round(statistics.fmean([item.duration_ms for item in items]), 1)
                if items
                else None,
            }
            for seed, items in sorted(by_seed.items())
        }
        by_task: dict[str, list[bool]] = {}
        for result in self.results:
            by_task.setdefault(result.task_id, []).append(result.correct)
        return {
            "track": self.track,
            "mode": self.mode,
            "model": self.model,
            "base_url": self.base_url,
            "started_at": self.started_at,
            "wall_clock_s": round(self.wall_clock_s, 1),
            "seeds": list(self.seeds),
            "tasks": len(by_task),
            "runs": len(self.results),
            "per_seed": per_seed,
            "solved_by_all_seeds": sum(1 for flags in by_task.values() if flags and all(flags)),
            "solved_by_any_seed": sum(1 for flags in by_task.values() if any(flags)),
            "pass_at_1": round(sum(1 for r in self.results if r.correct) / len(self.results), 4)
            if self.results
            else None,
            "total_prompt_tokens": sum(r.prompt_tokens for r in self.results),
            "total_completion_tokens": sum(r.completion_tokens for r in self.results),
        }

    def to_dict(self) -> dict[str, Any]:
        """The full receipt: summary first, then every task's row."""
        return {"summary": self.summary(), "results": [result.to_dict() for result in self.results]}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every non-empty line of ``path``, parsed."""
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


def load_tasks(path: Path | str = EVAL_TASKS_PATH) -> list[dict[str, Any]]:
    """The eval bank, one task per line, each validated before it can be scored."""
    tasks = load_jsonl(Path(path))
    for task in tasks:
        validate_task(task)
    return tasks


def load_reference_solutions(path: Path | str = REFERENCE_SOLUTIONS_PATH) -> dict[str, dict[str, str]]:
    """``task_id`` to its ``reference_code`` (must pass) and ``broken_code`` (must fail)."""
    return {str(row["task_id"]): row for row in load_jsonl(Path(path))}


def validate_task(task: dict[str, Any]) -> dict[str, Any]:
    """Refuse a task record the sandbox cannot score, naming the missing field."""
    if not isinstance(task, dict):
        raise ValueError(f"a task must be an object, got {type(task).__name__}")
    for key in ("task_id", "prompt", "test_code"):
        value = task.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"task {task.get('task_id', '<unknown>')!r} has no {key}")
    task.setdefault("timeout_s", DEFAULT_TIMEOUT_S)
    if not isinstance(task["timeout_s"], int) or task["timeout_s"] <= 0:
        raise ValueError(f"task {task['task_id']!r} has a non-positive timeout_s: {task['timeout_s']!r}")
    return task


def extract_code_block(response: str) -> str:
    """Pull the answer module out of a model reply, or raise :class:`CodeBlockMissing`."""
    if not response or not response.strip():
        raise CodeBlockMissing("the reply is empty")
    blocks = [
        match.group("body")
        for match in _CODE_FENCE.finditer(response)
        if match.group("lang").lower() in _EXECUTABLE_LANGS
    ]
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    stripped = response.strip()
    if "def " in stripped or "class " in stripped:
        return stripped + "\n"
    raise CodeBlockMissing("the reply carries no fenced python block")


def _dotted_name(node: ast.AST) -> str:
    """The dotted name of a ``Name``/``Attribute`` chain, or its source-free fallback."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def forbidden_reason(code: str) -> tuple[str, str] | None:
    """Name the gate rule ``code`` trips, or ``None`` when it may run.

    ``("forbidden_import", module)`` for a refused import, ``("forbidden_call", name)`` for a
    refused call. A record that does not parse as Python is left to the interpreter, so a
    syntax error is reported as one instead of as a refusal.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULE_ROOTS:
                    return "forbidden_import", alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_MODULE_ROOTS:
                return "forbidden_import", node.module
        elif isinstance(node, ast.Call):
            name = _dotted_name(node.func)
            if name in FORBIDDEN_CALLS or name.startswith(FORBIDDEN_PREFIXES):
                return "forbidden_call", name
    return None


def scratch_root() -> Path:
    """The parent every child workdir is created under: the SSD scratch when it exists."""
    root = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    return root


def _child_env() -> dict[str, str]:
    """A child's environment: no secrets, no GPU, no hub, one thread, offline."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(marker in key.upper() for marker in ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"))
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TMPDIR": str(scratch_root()),
        }
    )
    return env


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    """Kill the child's whole process group, so nothing it spawned survives it."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=10)


def _classify(returncode: int, stderr: str, stdout: str) -> tuple[str | None, str]:
    """The failure reason and a short tail for a child that did not pass."""
    text = stderr or stdout
    if "SyntaxError" in text or "IndentationError" in text:
        return "syntax_error", text.strip()[-600:]
    if "AssertionError" in text:
        return "assertion_failed", text.strip()[-600:]
    return "runtime_error", text.strip()[-600:]


def run_task(
    task: dict[str, Any],
    solution_code: str,
    *,
    timeout: float | None = None,
) -> TaskResult:
    """Run ``solution_code`` against ``task``'s test in a disposable child interpreter."""
    validate_task(task)
    task_id = str(task["task_id"])
    budget = float(task["timeout_s"] if timeout is None else timeout)
    refused = forbidden_reason(solution_code)
    if refused is not None:
        reason, detail = refused
        return TaskResult(task_id=task_id, correct=False, failure_reason=reason, detail=detail)

    workdir = Path(tempfile.mkdtemp(prefix="ft-gpt-oss-run-", dir=str(scratch_root())))
    try:
        (workdir / "solution.py").write_text(solution_code, encoding="utf-8")
        (workdir / "test_solution.py").write_text(task["test_code"], encoding="utf-8")
        started = time.monotonic()
        process = subprocess.Popen(
            [sys.executable, "-B", "test_solution.py"],
            cwd=str(workdir),
            env=_child_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=budget)
            duration_ms = (time.monotonic() - started) * 1000.0
        except subprocess.TimeoutExpired:
            _kill_group(process)
            duration_ms = (time.monotonic() - started) * 1000.0
            return TaskResult(
                task_id=task_id,
                correct=False,
                duration_ms=duration_ms,
                failure_reason="timeout",
                detail=f"killed the process group after {budget:.1f}s",
                timed_out=True,
            )
        out = stdout.decode(errors="replace")
        err = stderr.decode(errors="replace")
        if process.returncode == 0:
            return TaskResult(task_id=task_id, correct=True, duration_ms=duration_ms)
        reason, detail = _classify(process.returncode, err, out)
        return TaskResult(
            task_id=task_id, correct=False, duration_ms=duration_ms, failure_reason=reason, detail=detail
        )
    except OSError as exc:
        return TaskResult(task_id=task_id, correct=False, failure_reason="harness_error", detail=str(exc))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def grade_response(task: dict[str, Any], response: str, *, timeout: float | None = None) -> TaskResult:
    """Extract the reply's module and run it, scoring a missing block as a plain zero."""
    try:
        code = extract_code_block(response)
    except CodeBlockMissing as exc:
        return TaskResult(
            task_id=str(task.get("task_id", "<unknown>")),
            correct=False,
            failure_reason="missing_code_block",
            detail=str(exc),
        )
    result = run_task(task, code, timeout=timeout)
    result.extracted = True
    return result


def run_self_test(
    tasks: Sequence[dict[str, Any]],
    references: dict[str, dict[str, str]],
    *,
    workers: int = DEFAULT_WORKERS,
) -> Receipt:
    """Prove the harness: every reference passes and every one-defect variant is rejected."""
    receipt = Receipt(
        track="ft-gpt-oss",
        mode="self-test",
        seeds=DEFAULT_SEEDS,
        started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    started = time.time()

    def _check(task: dict[str, Any]) -> TaskResult:
        task_id = str(task["task_id"])
        reference = references.get(task_id)
        if reference is None:
            return TaskResult(task_id=task_id, correct=False, failure_reason="harness_error", detail="no reference")
        good = run_task(task, reference["reference_code"])
        bad = run_task(task, reference["broken_code"])
        ok = good.correct and not bad.correct
        return TaskResult(
            task_id=task_id,
            correct=ok,
            duration_ms=good.duration_ms + bad.duration_ms,
            detail="" if ok else f"reference_ok={good.correct} broken_rejected={not bad.correct}",
        )

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(tasks) or 1))) as pool:
        receipt.results = list(pool.map(_check, tasks))
    receipt.wall_clock_s = time.time() - started
    return receipt


def post_chat(base_url: str, model: str, messages: list[dict[str, str]], seed: int, max_tokens: int) -> dict[str, Any]:
    """One ``temperature=0`` chat completion against an OpenAI-compatible endpoint."""
    body = {
        "model": model,
        "messages": messages,
        "temperature": DEFAULT_TEMPERATURE,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=240) as response:  # noqa: S310 - the endpoint is the operator's own
        return json.loads(response.read().decode())


def run_against_endpoint(
    tasks: Sequence[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout: float | None = None,
    limit: int | None = None,
) -> Receipt:
    """Ask the endpoint for every task once per seed and score each answer by execution."""
    receipt = Receipt(
        track="ft-gpt-oss",
        mode="endpoint",
        model=model,
        base_url=base_url,
        seeds=seeds,
        started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    started = time.time()
    selected = list(tasks)[:limit] if limit else list(tasks)
    for task in selected:
        messages = [
            {"role": "system", "content": SOLVER_SYSTEM},
            {"role": "user", "content": str(task["prompt"])},
        ]
        for seed in seeds:
            try:
                payload = post_chat(base_url, model, messages, seed, max_tokens)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                receipt.results.append(
                    TaskResult(
                        task_id=str(task["task_id"]),
                        seed=seed,
                        correct=False,
                        failure_reason="harness_error",
                        detail=f"transport: {exc}",
                    )
                )
                continue
            usage = payload.get("usage") or {}
            choices = payload.get("choices") or [{}]
            text = (choices[0].get("message") or {}).get("content") or ""
            result = grade_response(task, text, timeout=timeout)
            result.seed = seed
            result.prompt_tokens = int(usage.get("prompt_tokens") or 0)
            result.completion_tokens = int(usage.get("completion_tokens") or 0)
            receipt.results.append(result)
    receipt.wall_clock_s = time.time() - started
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    """Score the bank in self-test or endpoint mode, writing the receipt where asked."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_gpt_oss.eval_verifier", description="Score the ft-gpt-oss eval bank."
    )
    parser.add_argument("--tasks", type=Path, default=EVAL_TASKS_PATH, help="eval bank JSONL")
    parser.add_argument("--references", type=Path, default=REFERENCE_SOLUTIONS_PATH, help="reference solutions JSONL")
    parser.add_argument("--self-test", action="store_true", help="run references and broken variants, no server")
    parser.add_argument("--base-url", default="http://localhost:8000/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--model", default="ft-gpt-oss-lora", help="served model name")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS), help="comma-separated seeds")
    parser.add_argument("--limit", type=int, default=None, help="only the first N tasks")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=float, default=None, help="per-task wall-clock budget, seconds")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="self-test grading width")
    parser.add_argument("--json-out", type=Path, default=None, help="write the full receipt here")
    parser.add_argument("--summary-only", action="store_true", help="print the summary without per-task results")
    args = parser.parse_args(list(argv) if argv is not None else None)

    tasks = load_tasks(args.tasks)
    if args.self_test:
        receipt = run_self_test(tasks, load_reference_solutions(args.references), workers=args.workers)
    else:
        seeds = tuple(int(part) for part in args.seeds.split(",") if part.strip())
        receipt = run_against_endpoint(
            tasks,
            base_url=args.base_url,
            model=args.model,
            seeds=seeds,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            limit=args.limit,
        )

    payload = receipt.to_dict()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    printable = {"summary": payload["summary"]} if args.summary_only else payload
    print(json.dumps(printable, indent=2))  # noqa: T201 - CLI output is the interface
    if not receipt.results:
        return 1
    if receipt.mode == "self-test":
        # The harness itself must be perfect; a model's score is reported, not gated on.
        return 0 if receipt.summary()["pass_at_1"] == 1.0 else 1
    return 0


__all__ = [
    "EVAL_TASKS_PATH",
    "FAILURE_REASONS",
    "REFERENCE_SOLUTIONS_PATH",
    "CodeBlockMissing",
    "ForbiddenCode",
    "Receipt",
    "TaskResult",
    "extract_code_block",
    "forbidden_reason",
    "grade_response",
    "load_reference_solutions",
    "load_tasks",
    "main",
    "post_chat",
    "run_against_endpoint",
    "run_self_test",
    "run_task",
    "validate_task",
]


if __name__ == "__main__":
    raise SystemExit(main())
