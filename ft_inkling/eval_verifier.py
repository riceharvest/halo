#!/usr/bin/env python3
"""Deterministic execution verifier: grades candidate code by RUNNING it, never by an LLM judge.

A task record (``ft_inkling/eval_tasks.jsonl``) carries the prompt the model sees, a hidden test
module and a reference implementation that the model never sees. :func:`run_task` extracts nothing
and trusts nothing: it writes the candidate code, the hidden test, the reference and a fixed driver
into a fresh temp directory, runs the driver in a *separate interpreter* with a cleared environment
and a hard timeout, and reads the verdict back from ``result.json``. The verdict is therefore a fact
about the candidate's behaviour on this machine, not a similarity score.

Grading contract (the hidden test module owns it, the harness owns the plumbing)
------------------------------------------------------------------------------
The candidate's code must define ``solve`` (the task's ``entrypoint``). The hidden test module defines

* ``inputs()`` — optional; returns the positional-argument tuple the driver feeds to ``solve`` and
  feeds identically to the baseline while timing. Built from a fixed seed by the hidden test.
* ``check(candidate_module, ctx)`` — required; runs every correctness assertion and returns a metrics
  dict (``ctx`` holds ``reference`` (the loaded reference module), ``rtol``, ``atol``, ``seed`` and
  ``timing``). It raises ``AssertionError`` on failure; raising is the only way to fail.

Three check kinds, all one code path:

``assertions``  ``check`` asserts on exact structure/values (shapes, cache contents, masks).
``parity``      ``check`` compares against the reference module inside ``ctx["rtol"]``/``ctx["atol"]``
                with :func:`evalkit.parity`, which reports the measured deltas back into the result.
``speedup``     ``check`` asserts correctness against the reference AND the driver times the baseline
                against the candidate — warmup, then ``repeats`` interleaved pairs, median of each —
                with one BLAS/OpenMP thread and a fixed seed. The speedup gate (``min_speedup``) is
                applied by the driver from the task metadata, so the number is never hand-written.

Failure reasons are distinct and loud; a broken candidate never scores a silent zero::

    missing_code_block  no fenced code block in the response
    syntax_error        the extracted code does not parse
    forbidden_import    it imports a network or process-escape module (policy below)
    forbidden_call      it calls a file-writing / process-spawning / dynamic-eval primitive
    timeout             the driver exceeded the task timeout and was killed
    non_finite_output   ``solve`` returned NaN/Inf (evalkit.NonFiniteOutput)
    assertion_failed    a correctness assertion failed
    runtime_error       any other exception (import error, missing entrypoint, bad shape)
    speedup_below_gate  correct, but slower than the baseline times the task's gate
    no_result           the driver produced no verdict (killed or crashed before writing)
    harness_error       the task record itself is malformed

Execution policy (stated, then enforced)
----------------------------------------
* The candidate runs in its own interpreter (``sys.executable -B -s``), cwd = a temp dir under
  :func:`sandbox_base_dir` (a scratch parent with no package-shaped ancestor — this host has a stray
  ``/tmp/__init__.py``) that is the only writable place it knows about, with a *constructed* environment — no inherited ``os.environ``,
  so no API key, token or proxy is visible to model-written code, and ``PYTHONHASHSEED=0``.
* Before spawning, the code is parsed with :mod:`ast` and refused if it imports a network or
  process-escape module (``socket``, ``ssl``, ``http``, ``urllib``, ``requests``, ``subprocess``,
  ``ctypes``, ``multiprocessing``, ``importlib``, ``torch.hub``, cloud SDKs, ...) or calls a
  file-writing / process-spawning / dynamic-eval primitive (``os.system``, ``os.exec*``, ``open``,
  ``eval``, ``exec``, ``__import__``, ``shutil.*``, ``torch.save``, ...). A refusal is a distinct
  failure reason, not a crash.
* The static gate is a policy check, not a jail: the real isolation is the disposable process, the
  cleared environment, the temp-dir cwd and the enforced timeout (the child is killed, with its
  process group, on expiry).

Determinism: the driver seeds ``random``/``torch`` with the task seed, pins thread counts to one, and
times with ``time.perf_counter`` medians over repeated interleaved runs. Every measurement is
recorded in the result; nothing here invents a number.

Usage:
    # Prove the committed task set is gradeable: every reference passes, every broken variant fails.
    python -m ft_inkling.eval_verifier --self-check

    # Score a model's answers, one JSON row per task, and write the report beside the logs.
    python -m ft_inkling.eval_verifier \
        --responses data/ft_inkling/responses.jsonl \
        --output data/ft_inkling/exec_report.json

    # A subset, for a single task or a quick re-check of one.
    python -m ft_inkling.eval_verifier --self-check --only attn-gqa-einsum-grouping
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
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CATEGORIES: tuple[str, ...] = (
    "pytorch-correctness",
    "pytorch-perf",
    "triton-kernel",
    "cuda-semantics",
    "halo-training",
    "dtype-numerics",
)
CHECKS: tuple[str, ...] = ("assertions", "parity", "speedup")
DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")
FAILURE_REASONS: frozenset[str] = frozenset(
    {
        "missing_code_block",
        "syntax_error",
        "forbidden_import",
        "forbidden_call",
        "timeout",
        "non_finite_output",
        "assertion_failed",
        "runtime_error",
        "speedup_below_gate",
        "no_result",
        "harness_error",
    }
)
DEFAULT_TIMEOUT_S = 20.0
DEFAULT_SEED = 42
DEFAULT_THREADS = 1

# Modules whose import hands model-written code a network channel or a process/memory escape.
FORBIDDEN_MODULE_ROOTS: frozenset[str] = frozenset(
    {
        "socket",
        "socketserver",
        "ssl",
        "http",
        "urllib",
        "urllib2",
        "urllib3",
        "ftplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        "requests",
        "httpx",
        "aiohttp",
        "websockets",
        "websocket",
        "webbrowser",
        "paramiko",
        "boto3",
        "botocore",
        "s3fs",
        "huggingface_hub",
        "openai",
        "anthropic",
        "mistralai",
        "subprocess",
        "ctypes",
        "cffi",
        "multiprocessing",
        "pty",
        "importlib",
        "venv",
        "site",
        "pip",
    }
)
# Dotted attribute-call prefixes that write outside the workdir, spawn processes, or evaluate strings.
FORBIDDEN_ATTRIBUTE_PREFIXES: tuple[str, ...] = (
    "os.system",
    "os.popen",
    "os.exec",
    "os.spawn",
    "os.fork",
    "os.posix_spawn",
    "os.kill",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.removedirs",
    "os.rename",
    "os.replace",
    "os.chmod",
    "os.chown",
    "os.mkdir",
    "os.makedirs",
    "os.putenv",
    "os.unsetenv",
    "os.setuid",
    "shutil.",
    "pathlib.Path.write_text",
    "pathlib.Path.write_bytes",
    "pathlib.Path.unlink",
    "pathlib.Path.mkdir",
    "pathlib.Path.rmdir",
    "pathlib.Path.open",
    "torch.save",
    "torch.hub.",
    "importlib.",
)
FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {"open", "eval", "exec", "compile", "__import__", "breakpoint", "input", "globals", "vars"}
)

_CODE_FENCE_RE = re.compile(r"```(?P<lang>[A-Za-z0-9_+.-]*)[ \t]*\n(?P<body>.*?)```", re.DOTALL)
_EXECUTABLE_LANGS = frozenset({"python", "python3", "py", "py3"})


class CodeBlockMissing(ValueError):
    """The response carries no fenced code block the verifier can execute."""


class ForbiddenCode(ValueError):
    """The candidate code was refused before execution; ``reason`` is a documented failure reason."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class TaskResult:
    """One graded task. ``correct`` is a fact about execution, the rest are measurements."""

    task_id: str
    correct: bool
    parity_delta: float | None = None
    measured_ms: float | None = None
    baseline_ms: float | None = None
    speedup: float | None = None
    failure_reason: str | None = None
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _failure(task_id: str, reason: str, detail: str = "") -> TaskResult:
    """A failed verdict with a documented reason; used instead of raising for candidate-caused faults."""
    if reason not in FAILURE_REASONS:
        raise ValueError(f"undocumented failure reason {reason!r}")
    return TaskResult(task_id=task_id, correct=False, failure_reason=reason, detail=detail)


def extract_code_block(response: str) -> str:
    """Return the code the response asks to be executed.

    Prefers a block tagged ``python``/``py``; otherwise any untagged block. When several blocks
    qualify it returns the longest one, so an answer that shows a snippet and then the full solution
    grades the solution. Raises :class:`CodeBlockMissing` rather than returning ``""``.
    """
    if not isinstance(response, str) or not response.strip():
        raise CodeBlockMissing("empty response")
    tagged: list[str] = []
    untagged: list[str] = []
    for match in _CODE_FENCE_RE.finditer(response):
        body = match.group("body")
        lang = (match.group("lang") or "").strip().lower()
        if lang in _EXECUTABLE_LANGS:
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
    """Dotted spelling of a Name/Attribute chain, or '' when the expression is not a plain path."""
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
    """Scan the code for network/escape imports and calls: ``(reason, detail)`` or None when refused nothing."""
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
            if name in FORBIDDEN_BUILTINS:
                return "forbidden_call", f"{name}(...) is refused: no file I/O, dynamic eval or dynamic import"
            if any(name == prefix or name.startswith(prefix) for prefix in FORBIDDEN_ATTRIBUTE_PREFIXES):
                return "forbidden_call", f"{name}(...) is refused: it writes, spawns or escapes the sandbox"
    return None


def validate_task(task: dict[str, Any]) -> dict[str, Any]:
    """Return the task metadata after checking every field the verifier relies on; raise ValueError if malformed."""
    problems: list[str] = []
    if not isinstance(task, dict):
        raise ValueError(f"task must be a dict, got {type(task).__name__}")
    task_id = task.get("id")
    if not isinstance(task_id, str) or not task_id:
        problems.append("id must be a non-empty string")
    if task.get("category") not in CATEGORIES:
        problems.append(f"category {task.get('category')!r} not in {CATEGORIES}")
    if task.get("difficulty") not in DIFFICULTIES:
        problems.append(f"difficulty {task.get('difficulty')!r} not in {DIFFICULTIES}")
    messages = task.get("messages")
    if not isinstance(messages, list) or not messages:
        problems.append("messages must be a non-empty list")
    else:
        roles = [m.get("role") for m in messages if isinstance(m, dict)]
        if "system" not in roles or "user" not in roles:
            problems.append("messages must contain a system and a user turn")
    if not isinstance(task.get("starter_code"), str):
        problems.append("starter_code must be a string (may be empty)")
    meta = task.get("metadata")
    if not isinstance(meta, dict):
        problems.append("metadata must be a dict")
        raise ValueError(f"task {task_id!r} is malformed: " + "; ".join(problems))
    if meta.get("check") not in CHECKS:
        problems.append(f"metadata.check {meta.get('check')!r} not in {CHECKS}")
    if not isinstance(meta.get("entrypoint"), str) or not meta["entrypoint"]:
        problems.append("metadata.entrypoint must be a non-empty string")
    if not isinstance(meta.get("hidden_test"), str) or not meta["hidden_test"].strip():
        problems.append("metadata.hidden_test must be a non-empty string")
    if not isinstance(meta.get("reference_code"), str) or not meta["reference_code"].strip():
        problems.append("metadata.reference_code must be a non-empty string")
    if "def check(" not in (meta.get("hidden_test") or ""):
        problems.append("metadata.hidden_test must define check(candidate, ctx)")
    if meta.get("check") in {"parity"}:
        for key in ("rtol", "atol"):
            if not isinstance(meta.get(key), (int, float)):
                problems.append(f"metadata.{key} must be a number for a parity task")
    if meta.get("check") == "speedup":
        if not isinstance(meta.get("baseline_code"), str) or not meta["baseline_code"].strip():
            problems.append("metadata.baseline_code must be a non-empty string for a speedup task")
        if not isinstance(meta.get("min_speedup"), (int, float)) or meta["min_speedup"] <= 1.0:
            problems.append("metadata.min_speedup must be a number > 1.0 for a speedup task")
        if not isinstance(meta.get("repeats"), int) or meta["repeats"] < 3:
            problems.append("metadata.repeats must be an int >= 3 for a speedup task")
    if not isinstance(meta.get("timeout_s", DEFAULT_TIMEOUT_S), (int, float)):
        problems.append("metadata.timeout_s must be a number when present")
    if problems:
        raise ValueError(f"task {task_id!r} is malformed: " + "; ".join(problems))
    return meta


def build_broken_variant(task: dict[str, Any]) -> str:
    """Materialise the deliberately-wrong candidate the harness self-check grades (it must fail).

    Two recorded modes: ``{"mode": "edit", "find": ..., "replace": ...}`` applies exactly one
    semantic edit to the reference (a wrong axis, a missing rescale, a deleted factor), and
    ``{"mode": "baseline"}`` returns the slow baseline, which is correct but cannot clear the
    speedup gate. ``find`` must occur exactly once, so a stale marker fails loud instead of
    silently grading the reference twice.
    """
    meta = validate_task(task)
    variant = meta.get("broken_variant")
    if not isinstance(variant, dict):
        raise ValueError(f"task {task['id']!r} has no broken_variant record")
    mode = variant.get("mode")
    if mode == "baseline":
        return str(meta["baseline_code"])
    if mode == "edit":
        find = variant.get("find")
        replace = variant.get("replace")
        if not isinstance(find, str) or not find or not isinstance(replace, str):
            raise ValueError(f"task {task['id']!r} broken_variant needs non-empty 'find' and a string 'replace'")
        code = str(meta["reference_code"])
        hits = code.count(find)
        if hits != 1:
            raise ValueError(f"task {task['id']!r} broken_variant.find occurs {hits} times, expected exactly 1")
        return code.replace(find, replace)
    raise ValueError(f"task {task['id']!r} has unknown broken_variant mode {mode!r}")


_EVALKIT_SOURCE = '''"""Helpers injected into the sandbox workdir by ft_inkling.eval_verifier (never shown to the model)."""

from __future__ import annotations

import math
import random


class NonFiniteOutput(AssertionError):
    """The candidate produced NaN/Inf; the harness maps this to failure_reason `non_finite_output`."""


def seed_all(seed: int) -> None:
    """Seed every RNG the task may touch, so the same call gives the same tensors."""
    random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def to_floats(value) -> list:
    """Flatten a tensor/array/sequence/scalar into a list of floats without requiring torch."""
    if hasattr(value, "detach") and hasattr(value, "reshape"):
        return [float(v) for v in value.detach().to("cpu").reshape(-1).tolist()]
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(to_floats(item))
        return out
    if isinstance(value, bool):
        return [float(value)]
    try:
        return [float(value)]
    except (TypeError, ValueError):
        raise AssertionError(f"cannot read {type(value).__name__} as numbers") from None


def assert_finite(value, what: str = "output") -> None:
    """Raise NonFiniteOutput when any element is NaN/Inf — a numeric outcome the harness reports distinctly."""
    for index, item in enumerate(to_floats(value)):
        if not math.isfinite(item):
            raise NonFiniteOutput(f"{what}[{index}] is not finite: {item!r}")


def parity(candidate, reference, *, rtol: float, atol: float, what: str = "output") -> dict:
    """Assert |candidate - reference| <= atol + rtol*|reference| elementwise and return the measured deltas."""
    assert_finite(candidate, f"candidate {what}")
    assert_finite(reference, f"reference {what}")
    cand = to_floats(candidate)
    ref = to_floats(reference)
    if len(cand) != len(ref):
        raise AssertionError(f"{what}: {len(cand)} elements in the candidate vs {len(ref)} in the reference")
    max_abs = 0.0
    max_rel = 0.0
    for index, (got, want) in enumerate(zip(cand, ref, strict=True)):
        delta = abs(got - want)
        limit = atol + rtol * abs(want)
        if delta > limit:
            raise AssertionError(
                f"{what}[{index}]: |{got:.8g} - {want:.8g}| = {delta:.3g} exceeds rtol={rtol:g} atol={atol:g}"
            )
        max_abs = max(max_abs, delta)
        if want != 0.0:
            max_rel = max(max_rel, delta / abs(want))
    return {"max_abs_delta": max_abs, "max_rel_delta": max_rel, "numel": len(cand)}


def require(condition, message: str) -> None:
    """Assertion with a message that lands in the graded failure detail."""
    if not condition:
        raise AssertionError(message)
'''

_DRIVER_SOURCE = '''"""Sandbox driver written by ft_inkling.eval_verifier: load, (time), check, write result.json."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
import traceback

WORKDIR = os.path.dirname(os.path.abspath(__file__))
HIDDEN = os.path.join(WORKDIR, "hidden")
RESULT = os.path.join(WORKDIR, "result.json")

with open(os.path.join(WORKDIR, "config.json"), encoding="utf-8") as _fh:
    CONFIG = json.load(_fh)


def _write(payload):
    payload.setdefault("ok", False)
    with open(RESULT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True, default=float)


def _tail(exc, limit=800):
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return text[-limit:]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load a module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _inputs(hidden):
    builder = getattr(hidden, "inputs", None)
    if builder is None:
        return ()
    args = builder()
    return args if isinstance(args, tuple) else (args,)


def _pin_threads(seed):
    random.seed(seed)
    if "torch" in sys.modules:
        import torch

        torch.set_num_threads(int(CONFIG["threads"]))
        torch.manual_seed(seed)


def _fy(values):
    for item in values:
        if not math.isfinite(item):
            raise RuntimeError("a timing sample is not finite")
    return values


def main():
    sys.path.insert(0, WORKDIR)
    try:
        hidden = _load("hidden_test", os.path.join(HIDDEN, "hidden_test.py"))
        reference = _load("_eval_reference", os.path.join(HIDDEN, "reference.py")) if CONFIG["has_reference"] else None
        candidate = _load("candidate", os.path.join(WORKDIR, "candidate.py"))
    except BaseException as exc:
        _write({"ok": False, "reason": "runtime_error", "detail": "module import failed: " + _tail(exc)})
        return 0
    _pin_threads(int(CONFIG["seed"]))
    ctx = {
        "reference": reference,
        "rtol": float(CONFIG["rtol"]),
        "atol": float(CONFIG["atol"]),
        "seed": int(CONFIG["seed"]),
        "timing": None,
        "gate": CONFIG["min_speedup"],
    }
    timing = None
    try:
        if CONFIG["do_timing"]:
            baseline = _load("_eval_baseline", os.path.join(HIDDEN, "baseline.py"))
            entry = str(CONFIG["entrypoint"])
            args = _inputs(hidden)
            base_call = lambda: getattr(baseline, entry)(*args)
            cand_call = lambda: getattr(candidate, entry)(*args)
            for _ in range(int(CONFIG["warmup"])):
                base_call()
                cand_call()
            base_samples, cand_samples = [], []
            for _ in range(int(CONFIG["repeats"])):
                start = time.perf_counter()
                base_call()
                base_samples.append((time.perf_counter() - start) * 1000.0)
                start = time.perf_counter()
                cand_call()
                cand_samples.append((time.perf_counter() - start) * 1000.0)
            baseline_ms = statistics.median(_fy(base_samples))
            candidate_ms = statistics.median(_fy(cand_samples))
            speedup = baseline_ms / candidate_ms if candidate_ms > 0.0 else float("inf")
            timing = {"baseline_ms": baseline_ms, "candidate_ms": candidate_ms, "speedup": speedup}
            ctx["timing"] = timing
        metrics = hidden.check(candidate, ctx) or {}
        if not isinstance(metrics, dict):
            raise TypeError(f"hidden check() returned {type(metrics).__name__}, expected a dict")
        for key, value in metrics.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise FloatingPointError(f"metric {key!r} is not finite: {value!r}")
        payload = {"ok": True, "metrics": metrics, "timing": timing}
        if timing is not None and timing["speedup"] < float(CONFIG["min_speedup"]):
            payload = {
                "ok": False,
                "reason": "speedup_below_gate",
                "metrics": metrics,
                "timing": timing,
                "detail": "measured %.2fx below the %.2fx gate (baseline %.3f ms, candidate %.3f ms)"
                % (timing["speedup"], float(CONFIG["min_speedup"]), timing["baseline_ms"], timing["candidate_ms"]),
            }
        _write(payload)
        return 0
    except BaseException as exc:
        try:
            import evalkit
        except BaseException:
            evalkit = None
        if evalkit is not None and isinstance(exc, evalkit.NonFiniteOutput):
            reason = "non_finite_output"
        elif isinstance(exc, AssertionError):
            reason = "assertion_failed"
        else:
            reason = "runtime_error"
        _write({"ok": False, "reason": reason, "detail": _tail(exc), "timing": timing})
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def has_package_ancestor(path: Path) -> bool:
    """True when ``path`` or any of its parents holds an ``__init__.py``, i.e. Python would treat the chain as packages."""
    return any((candidate / "__init__.py").is_file() for candidate in (path, *path.parents))


def sandbox_base_dir() -> Path:
    """Pick a scratch parent for task workdirs whose ancestors are not Python packages.

    A host can carry a stray ``__init__.py`` at ``/tmp`` (this one does), which makes every directory
    under it a subpackage: a test process started with a workdir on ``sys.path`` then tries to import
    that ancestor's ``__init__.py`` and dies. So the base is the first of ``$TMPDIR``, ``$TMP``,
    ``tempfile.gettempdir()``, ``~/.cache/ft_inkling_eval``, ``~/tmp`` whose own chain is clean;
    failing that the verifier refuses to run rather than grading inside an ambiguous tree.
    """
    candidates = [
        os.environ.get("TMPDIR"),
        os.environ.get("TMP"),
        tempfile.gettempdir(),
        os.path.expanduser("~/.cache/ft_inkling_eval"),
        os.path.expanduser("~/tmp"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        base = Path(candidate).resolve()
        if has_package_ancestor(base):
            continue
        try:
            base.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if base.is_dir():
            return base
    raise RuntimeError("no scratch directory without a package-shaped ancestor is available for the eval sandbox")


def _child_env(workdir: str) -> dict[str, str]:
    """The child's whole environment: no inherited secrets, no proxy, one BLAS/OpenMP thread, fixed hash seed."""
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": str(DEFAULT_THREADS),
        "MKL_NUM_THREADS": str(DEFAULT_THREADS),
        "OPENBLAS_NUM_THREADS": str(DEFAULT_THREADS),
        "NUMEXPR_NUM_THREADS": str(DEFAULT_THREADS),
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def _kill(process: subprocess.Popen[bytes]) -> None:
    """Kill the child and anything it spawned; the sandbox must not outlive its timeout."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()
    process.wait(timeout=10)


def load_tasks(path: Path | str) -> list[dict[str, Any]]:
    """Read and validate a task JSONL file; every record is checked before any of them can be graded."""
    records: list[dict[str, Any]] = []
    task_path = Path(path)
    with task_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {task_path}:{line_no}: {exc}") from exc
            validate_task(record)
            records.append(record)
    if not records:
        raise ValueError(f"No task records found in {task_path}")
    ids = [str(record["id"]) for record in records]
    duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
    if duplicates:
        raise ValueError(f"Duplicate task ids in {task_path}: {duplicates}")
    return records


def run_task(
    task: dict[str, Any],
    candidate_code: str,
    *,
    timeout: float | None = None,
    python: str | None = None,
) -> TaskResult:
    """Execute ``candidate_code`` against ``task`` in an isolated subprocess and grade what actually happened."""
    task_id = str(task.get("id", "<unknown>")) if isinstance(task, dict) else "<unknown>"
    try:
        meta = validate_task(task)
    except (ValueError, TypeError) as exc:
        return _failure(task_id, "harness_error", str(exc))
    budget = float(meta.get("timeout_s", DEFAULT_TIMEOUT_S) if timeout is None else timeout)

    try:
        tree = ast.parse(candidate_code)
    except SyntaxError as exc:
        return _failure(task_id, "syntax_error", f"line {exc.lineno}: {exc.msg}")
    rejection = forbidden_reason(candidate_code)
    if rejection is not None:
        return _failure(task_id, rejection[0], rejection[1])
    if not any(
        isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == meta["entrypoint"]
        for node in tree.body
    ):
        return _failure(task_id, "runtime_error", f"no top-level def {meta['entrypoint']}(...) in the submitted code")

    config = {
        "entrypoint": meta["entrypoint"],
        "seed": int(meta.get("seed", DEFAULT_SEED)),
        "threads": int(meta.get("threads", DEFAULT_THREADS)),
        "rtol": float(meta.get("rtol", 0.0)),
        "atol": float(meta.get("atol", 0.0)),
        "do_timing": meta["check"] == "speedup",
        "has_reference": True,
        "warmup": int(meta.get("warmup", 2)),
        "repeats": int(meta.get("repeats", 5)),
        "min_speedup": float(meta.get("min_speedup", 0.0)),
    }

    workdir = tempfile.mkdtemp(prefix="ft_inkling_eval_", dir=str(sandbox_base_dir()))
    try:
        hidden_dir = Path(workdir) / "hidden"
        hidden_dir.mkdir()
        (hidden_dir / "hidden_test.py").write_text(meta["hidden_test"], encoding="utf-8")
        (hidden_dir / "reference.py").write_text(meta["reference_code"], encoding="utf-8")
        if config["do_timing"]:
            (hidden_dir / "baseline.py").write_text(str(meta["baseline_code"]), encoding="utf-8")
        Path(workdir, "evalkit.py").write_text(_EVALKIT_SOURCE, encoding="utf-8")
        Path(workdir, "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        Path(workdir, "driver.py").write_text(_DRIVER_SOURCE, encoding="utf-8")
        Path(workdir, "candidate.py").write_text(candidate_code, encoding="utf-8")

        process = subprocess.Popen(
            [python or sys.executable, "-B", "-s", str(Path(workdir) / "driver.py")],
            cwd=workdir,
            env=_child_env(workdir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=budget)
        except subprocess.TimeoutExpired:
            _kill(process)
            return _failure(task_id, "timeout", f"the driver exceeded the {budget:g}s task budget and was killed")
        result_path = Path(workdir, "result.json")
        if not result_path.is_file():
            tail = (stderr or b"").decode("utf-8", errors="replace")[-600:]
            return _failure(task_id, "no_result", f"driver exit={process.returncode} stderr tail:\n{tail}")
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return _failure(task_id, "no_result", f"unreadable result.json: {exc}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    metrics = payload.get("metrics") or {}
    timing = payload.get("timing") or {}
    parity_values = {key: metrics[key] for key in ("max_abs_delta", "max_rel_delta", "numel") if key in metrics}
    parity_delta = float(metrics["max_abs_delta"]) if "max_abs_delta" in metrics else None
    common = {
        "task_id": task_id,
        "parity_delta": parity_delta,
        "measured_ms": float(timing["candidate_ms"]) if "candidate_ms" in timing else None,
        "baseline_ms": float(timing["baseline_ms"]) if "baseline_ms" in timing else None,
        "speedup": float(timing["speedup"]) if "speedup" in timing else None,
    }
    if payload.get("ok") is True:
        return TaskResult(correct=True, metrics=parity_values, **common)
    reason = str(payload.get("reason") or "runtime_error")
    if reason not in FAILURE_REASONS:
        reason = "runtime_error"
    return TaskResult(
        correct=False,
        failure_reason=reason,
        detail=str(payload.get("detail", ""))[-800:],
        metrics=parity_values,
        **common,
    )


def grade_response(task: dict[str, Any], response: str, *, timeout: float | None = None) -> TaskResult:
    """Extract the fenced code block from a model response and grade it; a missing block is a distinct failure."""
    task_id = str(task.get("id", "<unknown>")) if isinstance(task, dict) else "<unknown>"
    try:
        code = extract_code_block(response)
    except CodeBlockMissing as exc:
        return _failure(task_id, "missing_code_block", str(exc))
    return run_task(task, code, timeout=timeout)


def summarise(results: Sequence[TaskResult]) -> dict[str, Any]:
    """Count verdicts by reason so a run reports what failed and why, not only a score."""
    reasons: dict[str, int] = {}
    for result in results:
        if result.correct:
            continue
        key = result.failure_reason or "unknown"
        reasons[key] = reasons.get(key, 0) + 1
    correct = sum(1 for result in results if result.correct)
    return {
        "num_tasks": len(results),
        "num_correct": correct,
        "pass_at_1": round(correct / len(results), 6) if results else 0.0,
        "failure_reasons": dict(sorted(reasons.items())),
    }


def iter_reference_solutions(tasks: Iterable[dict[str, Any]]) -> Iterable[tuple[str, str]]:
    """Yield ``(task_id, reference_code)``: the shipped proof that each task is gradeable."""
    for task in tasks:
        validate_task(task)
        yield str(task["id"]), str(task["metadata"]["reference_code"])


def select_tasks(tasks: Sequence[dict[str, Any]], only: str) -> list[dict[str, Any]]:
    """The tasks named by a comma-separated ``only`` list, or all of them when it is empty; an unknown id raises."""
    if not only.strip():
        return list(tasks)
    wanted = {part.strip() for part in only.split(",") if part.strip()}
    known = {str(task["id"]) for task in tasks}
    missing = sorted(wanted - known)
    if missing:
        raise ValueError(f"--only names task ids the task file does not hold: {missing}")
    return [task for task in tasks if str(task["id"]) in wanted]


def self_check(tasks: Sequence[dict[str, Any]], *, timeout: float | None = None) -> dict[str, Any]:
    """Grade every task's reference (it must pass) and its broken variant (it must fail).

    This is the claim the task set makes about itself, checked by execution: a reference that stops
    passing, or a broken variant that starts passing, means the hidden test stopped discriminating.
    """
    rows: list[dict[str, Any]] = []
    for task in tasks:
        task_id = str(task["id"])
        reference = run_task(task, str(task["metadata"]["reference_code"]), timeout=timeout)
        broken = run_task(task, build_broken_variant(task), timeout=timeout)
        rows.append(
            {
                "id": task_id,
                "check": str(task["metadata"]["check"]),
                "reference_correct": reference.correct,
                "reference_reason": reference.failure_reason,
                "broken_correct": broken.correct,
                "broken_reason": broken.failure_reason,
                "ok": reference.correct and not broken.correct,
            }
        )
    return {
        "mode": "self-check",
        "num_tasks": len(rows),
        "references_passing": sum(1 for row in rows if row["reference_correct"]),
        "broken_failing": sum(1 for row in rows if not row["broken_correct"]),
        "unexpected": [row for row in rows if not row["ok"]],
        "per_task": rows,
    }


def grade_responses(
    tasks: Sequence[dict[str, Any]],
    responses_path: Path | str,
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Grade a JSONL of ``{"id": ..., "response": ...}`` rows against the tasks; an unknown id is reported, not scored."""
    by_id = {str(task["id"]): task for task in tasks}
    path = Path(responses_path)
    results: list[TaskResult] = []
    unknown: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            task_id = str(record.get("id", ""))
            task = by_id.get(task_id)
            if task is None:
                unknown.append({"line": line_no, "id": task_id, "reason": "unknown_task_id"})
                continue
            results.append(grade_response(task, str(record.get("response", "")), timeout=timeout))
    return {
        "mode": "responses",
        "responses": str(path),
        "graded": len(results),
        "unknown_ids": unknown,
        "summary": summarise(results),
        "rows": [result.to_dict() for result in results],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the bench: prove the task set gradeable (``--self-check``) or score answers (``--responses``).

    Exit code 0 means every reference passed and every broken variant failed (self-check), or every
    response was graded (responses). A malformed run is a distinct, non-zero result, never a silent pass.
    """
    parser = argparse.ArgumentParser(
        prog="python -m ft_inkling.eval_verifier",
        description="Execution-graded evaluation of model answers against ft_inkling/eval_tasks.jsonl.",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(__file__).with_name("eval_tasks.jsonl"),
        help="task JSONL to grade against (default: the committed task set beside this module)",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="grade every reference (must pass) and its broken variant (must fail), then report",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        default=None,
        help='JSONL of {"id": ..., "response": ...} rows, one per graded answer',
    )
    parser.add_argument("--only", default="", help="comma-separated task ids to run; default is the whole file")
    parser.add_argument("--timeout", type=float, default=None, help="override each task's own seconds budget")
    parser.add_argument("--output", type=Path, default=None, help="also write the JSON report to this path")
    args = parser.parse_args(argv)

    if not args.self_check and args.responses is None:
        parser.error("choose --self-check (prove every task is gradeable) or --responses PATH (grade answers)")

    try:
        tasks = select_tasks(load_tasks(args.tasks), args.only)
    except ValueError as exc:
        parser.error(str(exc))

    report: dict[str, Any] = {"tasks": str(args.tasks), "num_selected": len(tasks)}
    exit_code = 0
    if args.self_check:
        check = self_check(tasks, timeout=args.timeout)
        report["self_check"] = check
        exit_code = 0 if not check["unexpected"] else 1
    if args.responses is not None:
        grading = grade_responses(tasks, args.responses, timeout=args.timeout)
        report["grading"] = grading
        if grading["unknown_ids"] or grading["graded"] == 0:
            exit_code = 1

    payload = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)  # noqa: T201 - CLI output is the interface
    return exit_code


__all__ = [
    "CATEGORIES",
    "CHECKS",
    "CodeBlockMissing",
    "DEFAULT_SEED",
    "DIFFICULTIES",
    "FAILURE_REASONS",
    "ForbiddenCode",
    "TaskResult",
    "build_broken_variant",
    "extract_code_block",
    "forbidden_reason",
    "grade_response",
    "grade_responses",
    "has_package_ancestor",
    "iter_reference_solutions",
    "load_tasks",
    "run_task",
    "sandbox_base_dir",
    "select_tasks",
    "self_check",
    "summarise",
    "validate_task",
]


if __name__ == "__main__":
    raise SystemExit(main())
