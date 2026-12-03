#!/usr/bin/env python3
"""Deterministic execution verifier for the ``ft-meta`` task bank.

The factory owns one provenance schema: evaluation items (``task_id``,
``prompt``, ``entrypoint``, ``solution``-shaped reference plus ``self_test``
or ``test_code``) and training rows (``task_id``, multi-turn ``messages``,
``solution`` plus ``self_test``). This module grades both shapes with the one
sandbox both shapes trust, extracts the model's fenced code block, and reports
process hygiene so a leaked child fails the run instead of the machine.

The task bank layout is owned by this module: ``ft_meta/eval_tasks.jsonl``
holds the held-out items with ``task_id``/``prompt``/``entrypoint``/
``starter_code``/``test_code``/``timeout_s``, and
``ft_meta/internal/reference_solutions.jsonl`` holds the per-item
``reference_code`` plus the deliberately-wrong ``broken_code`` the self-test
grades (it must fail). The training bank (``train_verified.jsonl`` shape)
carries ``solution`` plus ``self_test`` per row.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

#: The interpreter candidate solutions run under: the superopt CPU venv.
VENV_PYTHON = Path("/mnt/ssd/superopt/venv/bin/python")
#: Scratch root for disposable workdirs, on the SSD rather than in the repo.
SCRATCH_ROOT = Path("/mnt/ssd/tmp/pytest-halo")
#: Default per-completion wall-clock budget in seconds when a task names none.
DEFAULT_TIMEOUT_S = 90.0
#: Failure reasons are distinct and loud; a broken candidate never scores a silent zero.
FAILURE_REASONS: frozenset[str] = frozenset(
    {
        "missing_code_block",
        "syntax_error",
        "forbidden_import",
        "forbidden_call",
        "timeout",
        "assertion_failed",
        "runtime_error",
        "no_result",
        "harness_error",
    }
)

#: Module roots a candidate may not import: network, processes, dynamic loading.
FORBIDDEN_MODULE_ROOTS: frozenset[str] = frozenset(
    {
        "socket",
        "ssl",
        "http",
        "urllib",
        "requests",
        "httpx",
        "subprocess",
        "multiprocessing",
        "pty",
        "signal",
        "ctypes",
        "importlib",
        "pkgutil",
        "runpy",
        "code",
        "codecs",
        "io",
        "torch.hub",
        "torch.distributed",
    }
)
#: Calls that write files, spawn processes, or escape the sandbox.
FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "exit",
        "quit",
        "breakpoint",
        "memoryview",
    }
)
#: Dotted prefixes refused on any object: process/file/dynamic-eval escape hatches.
FORBIDDEN_ATTRIBUTE_PREFIXES: tuple[str, ...] = (
    "os.system",
    "os.popen",
    "os.exec",
    "os.spawn",
    "os.fork",
    "os.kill",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.removedirs",
    "os.rename",
    "os.replace",
    "os.mkdir",
    "os.makedirs",
    "os.chmod",
    "os.chown",
    "os.symlink",
    "os.link",
    "os.truncate",
    "os.write",
    "os._exit",
    "os.abort",
    "sys.exit",
    "sys.modules.__setitem__",
    "sys.path.append",
    "sys.path.insert",
    "subprocess.",
    "multiprocessing.",
    "socket.",
    "shutil.",
    "pathlib.",
    "torch.save",
    "torch.load",
    "torch.hub.",
    "importlib.",
    "pkgutil.",
    "__import__.",
)

_CODE_FENCE_RE = re.compile(r"```(?P<lang>[A-Za-z0-9_+-]*)\n(?P<body>.*?)```", re.DOTALL)
_EXECUTABLE_LANGS = frozenset({"python", "py", ""})

_SECRET_MARKERS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


class CodeBlockMissing(ValueError):
    """The response carries no fenced code block the verifier can execute."""


@dataclass(frozen=True)
class TaskResult:
    """One graded task: a fact about execution, plus the measurements behind it."""

    task_id: str
    correct: bool
    failure_reason: str | None = None
    detail: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _failure(task_id: str, reason: str, detail: str = "") -> TaskResult:
    """A failed verdict with a documented reason, never a silent zero."""
    if reason not in FAILURE_REASONS:
        raise ValueError(f"undocumented failure reason {reason!r}")
    return TaskResult(task_id=task_id, correct=False, failure_reason=reason, detail=detail)


def extract_code_block(response: str) -> str:
    """Return the code the response asks to be executed.

    Prefers a block tagged ``python``/``py``; otherwise any untagged block. When
    several blocks qualify the longest one wins, so an answer that shows a snippet
    and then the full solution grades the solution.
    """
    if not isinstance(response, str) or not response.strip():
        raise CodeBlockMissing("empty response")
    tagged: list[str] = []
    untagged: list[str] = []
    for match in _CODE_FENCE_RE.finditer(response):
        body = match.group("body")
        lang = (match.group("lang") or "").strip().lower()
        if lang in _EXECUTABLE_LANGS and lang:
            tagged.append(body)
        elif not lang:
            untagged.append(body)
    pool = tagged or untagged
    if not pool:
        raise CodeBlockMissing("no ```python (or untagged) fenced code block found")
    best = max(pool, key=len).strip("\n")
    if not best.strip():
        raise CodeBlockMissing("the fenced code block is empty")
    return best + "\n"


def _dotted_name(node: ast.AST) -> str:
    """Dotted spelling of a Name/Attribute chain, or '' when not a plain path."""
    parts: list[str] = []
    cursor: ast.AST | None = node
    while isinstance(cursor, ast.Attribute):
        parts.append(cursor.attr)
        cursor = cursor.value
    if not isinstance(cursor, ast.Name):
        return ""
    parts.append(cursor.id)
    return ".".join(reversed(parts))


def forbidden_reason(code: str) -> tuple[str, str] | None:
    """Scan for network/process-escape imports and calls: ``(reason, detail)`` or None."""
    tree = ast.parse(code)  # SyntaxError propagates: the caller maps it to `syntax_error`
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULE_ROOTS or alias.name.startswith("torch.hub"):
                    return "forbidden_import", f"import {alias.name!r} is refused by the sandbox policy"
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if node.level == 0 and (root in FORBIDDEN_MODULE_ROOTS or module.startswith("torch.hub")):
                return "forbidden_import", f"from {module!r} import ... is refused by the sandbox policy"
        elif isinstance(node, ast.Call):
            name = _dotted_name(node.func)
            if not name:
                continue
            if name in FORBIDDEN_CALLS or name.rsplit(".", 1)[-1] in FORBIDDEN_CALLS:
                return "forbidden_call", f"{name}(...) is refused: no file I/O, dynamic eval or dynamic import"
            if any(name == prefix or name.startswith(prefix) for prefix in FORBIDDEN_ATTRIBUTE_PREFIXES):
                return "forbidden_call", f"{name}(...) is refused: it writes, spawns or escapes the sandbox"
    return None


def load_tasks(path: Path | str) -> list[dict[str, Any]]:
    """Read a task JSONL file in the ``ft_meta`` bank shape (eval items or train rows)."""
    records: list[dict[str, Any]] = []
    task_path = Path(path)
    with task_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {task_path}:{line_no}: {exc}") from exc
    if not records:
        raise ValueError(f"No task records found in {task_path}")
    ids = [str(record.get("task_id") or record.get("id") or "") for record in records]
    if any(not task_id for task_id in ids):
        raise ValueError(f"a record of {task_path} carries no task_id (or id)")
    duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
    if duplicates:
        raise ValueError(f"Duplicate task ids in {task_path}: {duplicates}")
    return records


def load_references(path: Path | str) -> dict[str, dict[str, str]]:
    """Read ``internal/reference_solutions.jsonl``: ``task_id`` -> reference/broken code."""
    refs: dict[str, dict[str, str]] = {}
    ref_path = Path(path)
    with ref_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {ref_path}:{line_no}: {exc}") from exc
            task_id = str(record.get("task_id", ""))
            if not task_id or not isinstance(record.get("reference_code"), str):
                raise ValueError(f"row {line_no} of {ref_path} carries no task_id/reference_code")
            refs[task_id] = record
    if not refs:
        raise ValueError(f"No reference solutions found in {ref_path}")
    return refs


def validate_task(task: dict[str, Any]) -> dict[str, Any]:
    """Check every field the verifier relies on; raise ValueError when malformed."""
    problems: list[str] = []
    if not isinstance(task, dict):
        raise ValueError(f"task must be a dict, got {type(task).__name__}")
    task_id = task.get("task_id") or task.get("id")
    if not isinstance(task_id, str) or not task_id:
        problems.append("task_id (or id) must be a non-empty string")
    if task.get("prompt") is not None and not isinstance(task.get("prompt"), str):
        problems.append("prompt must be a string when present")
    if not isinstance(task.get("entrypoint"), str) or not task["entrypoint"]:
        problems.append("entrypoint must be a non-empty string")
    test_code = task.get("test_code") or task.get("self_test")
    if not isinstance(test_code, str) or not test_code.strip():
        problems.append("test_code (or self_test) must be a non-empty string")
    if not isinstance(task.get("timeout_s", DEFAULT_TIMEOUT_S), (int, float)):
        problems.append("timeout_s must be a number when present")
    if problems:
        raise ValueError(f"task {task_id!r} is malformed: " + "; ".join(problems))
    return {"task_id": str(task_id), "entrypoint": str(task["entrypoint"])}


def _python_bin() -> str:
    """The interpreter children run under: the superopt venv, else this one."""
    return str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable


def _child_env() -> dict[str, str]:
    """The child's whole environment: scrubbed secrets, no GPU, one thread, fixed hash seed."""
    env = {
        key: value for key, value in os.environ.items() if not any(marker in key.upper() for marker in _SECRET_MARKERS)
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
        }
    )
    scratch = SCRATCH_ROOT if SCRATCH_ROOT.exists() else Path(tempfile.gettempdir())
    env["TMPDIR"] = str(scratch)
    return env


def _kill(process: subprocess.Popen[bytes]) -> None:
    """Kill the child and anything it spawned: the sandbox must not outlive its timeout."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()
    process.wait(timeout=10)


def run_task(
    task: dict[str, Any],
    candidate_code: str,
    *,
    timeout: float | None = None,
    python: str | None = None,
) -> TaskResult:
    """Execute ``candidate_code`` against ``task`` in an isolated subprocess and grade it."""
    task_id = str(task.get("task_id") or task.get("id") or "<unknown>")
    try:
        meta = validate_task(task)
    except (ValueError, TypeError) as exc:
        return _failure(task_id, "harness_error", str(exc))
    entrypoint = meta["entrypoint"]
    test_code = str(task.get("test_code") or task.get("self_test") or "")
    raw_timeout = task.get("timeout_s", DEFAULT_TIMEOUT_S)
    budget = float(raw_timeout if timeout is None else timeout)

    try:
        tree = ast.parse(candidate_code)
    except SyntaxError as exc:
        return _failure(task_id, "syntax_error", f"line {exc.lineno}: {exc.msg}")
    rejection = forbidden_reason(candidate_code)
    if rejection is not None:
        return _failure(task_id, rejection[0], rejection[1])
    if not any(
        isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == entrypoint for node in tree.body
    ):
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == entrypoint:
                break
        else:
            return _failure(task_id, "runtime_error", f"no top-level def {entrypoint}(...) in the submitted code")

    scratch = SCRATCH_ROOT if SCRATCH_ROOT.exists() else Path(tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="ft_meta_eval_", dir=str(scratch)))
    started = time.monotonic()
    try:
        (workdir / "solution.py").write_text(candidate_code, encoding="utf-8")
        (workdir / "test_solution.py").write_text(test_code, encoding="utf-8")

        process = subprocess.Popen(
            [python or _python_bin(), "-B", "-s", str(workdir / "test_solution.py")],
            cwd=str(workdir),
            env=_child_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=budget)
        except subprocess.TimeoutExpired:
            _kill(process)
            return _failure(task_id, "timeout", f"the test exceeded the {budget:g}s budget and was killed")
        duration_ms = (time.monotonic() - started) * 1000.0
        out_text = (stdout or b"").decode("utf-8", errors="replace")
        err_text = (stderr or b"").decode("utf-8", errors="replace")
        if process.returncode != 0:
            tail = (err_text or out_text).strip()[-800:]
            lowered = tail.lower()
            if "assertion" in lowered or "assert" in lowered:
                return _failure(task_id, "assertion_failed", tail)
            return _failure(task_id, "runtime_error", f"exit={process.returncode} tail:\n{tail}")
        return TaskResult(task_id=task_id, correct=True, duration_ms=duration_ms)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def grade_response(task: dict[str, Any], response: str, *, timeout: float | None = None) -> TaskResult:
    """Extract the fenced code block from a model response and grade it."""
    task_id = str(task.get("task_id") or task.get("id") or "<unknown>")
    try:
        code = extract_code_block(response)
    except CodeBlockMissing as exc:
        return _failure(task_id, "missing_code_block", str(exc))
    return run_task(task, code, timeout=timeout)


def no_zombies() -> dict[str, Any]:
    """Best-effort zombie check: no live child process of this process may remain.

    The probe itself (``ps``) is a momentary child too, so its own row — and any row
    whose command line is this check — is filtered out.
    """
    try:
        probe = subprocess.run(
            ["ps", "--ppid", str(os.getpid()), "-o", "pid=,stat=,cmd="],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"clean": True, "note": f"ps unavailable: {exc}"}
    live: list[list[str]] = []
    for line in probe.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        stat = parts[1]
        cmd = parts[2] if len(parts) > 2 else ""
        if "Z" in stat:
            continue
        if "ps --ppid" in cmd:
            continue
        live.append(parts)
    return {"clean": not live, "live_children": live}


def self_check(
    tasks: Sequence[dict[str, Any]],
    references: dict[str, dict[str, str]],
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Grade every reference (it must pass) and its broken variant (it must fail)."""
    rows: list[dict[str, Any]] = []
    zombie_notes: list[Any] = []
    for task in tasks:
        task_id = str(task.get("task_id") or task.get("id"))
        ref = references.get(task_id)
        if ref is None:
            rows.append({"id": task_id, "ok": False, "detail": "no reference solution"})
            continue
        reference = run_task(task, str(ref["reference_code"]), timeout=timeout)
        broken = run_task(task, str(ref.get("broken_code", "")), timeout=timeout)
        hygiene = no_zombies()
        if not hygiene.get("clean"):
            zombie_notes.append({task_id: hygiene.get("live_children")})
        rows.append(
            {
                "id": task_id,
                "reference_correct": reference.correct,
                "reference_reason": reference.failure_reason,
                "broken_correct": broken.correct,
                "broken_reason": broken.failure_reason,
                "ok": reference.correct and not broken.correct,
            }
        )
    return {
        "mode": "self-test",
        "num_tasks": len(rows),
        "references_passing": sum(1 for row in rows if row["reference_correct"]),
        "broken_failing": sum(1 for row in rows if not row["broken_correct"]),
        "unexpected": [row for row in rows if not row["ok"]],
        "no_zombies": {"clean": not zombie_notes, "notes": zombie_notes[:3]},
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Prove the bank gradeable (``--self-test``) or score answers (``--responses``)."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_meta.eval_verifier",
        description="Execution-graded evaluation of model answers against ft_meta/eval_tasks.jsonl.",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(__file__).with_name("eval_tasks.jsonl"),
        help="task JSONL to grade against (default: the committed task set beside this module)",
    )
    parser.add_argument(
        "--references",
        type=Path,
        default=Path(__file__).with_name("internal") / "reference_solutions.jsonl",
        help="per-task reference/broken code (default: beside the committed task set)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="grade every reference (must pass) and its broken variant (must fail), then report",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        default=None,
        help='JSONL of {"task_id": ..., "response": ...} rows, one per graded answer',
    )
    parser.add_argument("--limit", type=int, default=None, help="only the first N tasks (self-test)")
    parser.add_argument("--timeout", type=float, default=None, help="override each task's own seconds budget")
    parser.add_argument("--output", type=Path, default=None, help="also write the JSON report to this path")
    args = parser.parse_args(argv)

    if not args.self_test and args.responses is None:
        parser.error("choose --self-test (prove every task is gradeable) or --responses PATH (grade answers)")

    try:
        tasks = load_tasks(args.tasks)
    except ValueError as exc:
        parser.error(str(exc))
    if args.limit is not None:
        tasks = tasks[: args.limit]

    report: dict[str, Any] = {"tasks": str(args.tasks), "num_selected": len(tasks)}
    exit_code = 0
    if args.self_test:
        try:
            references = load_references(args.references)
        except ValueError as exc:
            parser.error(str(exc))
        check = self_check(tasks, references, timeout=args.timeout)
        report["self_test"] = check
        report["pass_at_1"] = round(check["references_passing"] / check["num_tasks"], 6) if check["num_tasks"] else 0.0
        exit_code = 0 if not check["unexpected"] and check["no_zombies"]["clean"] else 1
    if args.responses is not None:
        by_id = {str(task.get("task_id") or task.get("id")): task for task in tasks}
        graded: list[dict[str, Any]] = []
        unknown: list[dict[str, Any]] = []
        with args.responses.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    parser.error(f"Invalid JSON at {args.responses}:{line_no}: {exc}")
                task_id = str(record.get("task_id") or record.get("id") or "")
                task = by_id.get(task_id)
                if task is None:
                    unknown.append({"line": line_no, "id": task_id, "reason": "unknown_task_id"})
                    continue
                graded.append(grade_response(task, str(record.get("response", "")), timeout=args.timeout).to_dict())
        correct = sum(1 for row in graded if row["correct"])
        report["grading"] = {
            "responses": str(args.responses),
            "graded": len(graded),
            "unknown_ids": unknown,
            "pass_at_1": round(correct / len(graded), 6) if graded else 0.0,
            "rows": graded,
        }
        if unknown or not graded:
            exit_code = 1

    payload = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)  # noqa: T201 - CLI output is the interface
    return exit_code


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "FAILURE_REASONS",
    "FORBIDDEN_ATTRIBUTE_PREFIXES",
    "FORBIDDEN_CALLS",
    "FORBIDDEN_MODULE_ROOTS",
    "CodeBlockMissing",
    "TaskResult",
    "extract_code_block",
    "forbidden_reason",
    "grade_response",
    "load_references",
    "load_tasks",
    "main",
    "no_zombies",
    "run_task",
    "self_check",
    "validate_task",
]


if __name__ == "__main__":
    raise SystemExit(main())
