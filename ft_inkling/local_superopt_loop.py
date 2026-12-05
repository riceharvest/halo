#!/usr/bin/env python3
"""Provider-agnostic closed-loop autonomous Halo superoptimizer runner.

Queries any OpenAI-compatible server (local ``http://127.0.0.1:8080/v1`` such as
``llama-server``/vLLM, Baseten, OpenRouter, Nebius, or deterministic ``mock``),
generates ``--n-candidates`` candidate optimization patches per round in parallel,
evaluates each candidate in an isolated temporary git worktree (``git apply`` ->
``pytest`` parity gate -> optional benchmark gate), keeps the best winning patch
or reverts failures, and logs White Circle-compatible RL trajectories to JSONL.

Usage:
    python -m ft_inkling.local_superopt_loop \
        --repo-root . \
        --target-files halo/ops/moe_route_sort.py \
        --test-cmd "pytest -q tests/cpu/test_moe_route_sort.py" \
        --bench-cmd "python bench.py" \
        --base-url http://127.0.0.1:8080/v1 \
        --model local-superopt \
        --n-candidates 4 \
        --max-iters 5 \
        --trajectory-out data/ft_inkling/superopt_trajectories.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ft_inkling.build_superopt_dataset import SUPEROPT_SYSTEM_PROMPT
from ft_inkling.eval_verifier import has_package_ancestor
from ft_inkling.whitecircle_grade import build_whitecircle_events, grade_trajectory

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
NEBIUS_BASE_URL = "https://api.studio.nebius.com/v1"
BASETEN_BASE_URL = "https://inference.baseten.co/v1"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"

_DIFF_FENCE_RE = re.compile(r"```(?:diff|patch)\s*\n(.*?)```", re.DOTALL)
_METRIC_RE = re.compile(r"(?:metric|tok_s|tokens_per_sec|speedup)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


@dataclass
class CandidateResult:
    iteration: int
    candidate_index: int
    model: str
    provider: str
    base_url: str
    target_files: list[str]
    patch_extracted: bool
    patch_applied: bool
    parity_passed: bool
    benchmark_metric: float | None
    best_metric_before: float
    best_metric_after: float
    kept: bool
    decision: str  # "keep" | "revert"
    reward: float
    diff_text: str = ""
    error: str = ""
    test_stdout_tail: str = ""
    bench_stdout_tail: str = ""
    messages: list[dict[str, str]] = field(default_factory=list)
    whitecircle_events: list[dict[str, Any]] = field(default_factory=list)
    whitecircle_policy_ids: list[str] = field(default_factory=list)
    whitecircle_grade: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_unified_diff(response_text: str) -> str:
    """Extract a unified diff patch from a fenced ```diff block or raw --- / +++ lines."""
    match = _DIFF_FENCE_RE.search(response_text)
    if match:
        diff = match.group(1).strip()
        return diff + "\n" if diff else ""

    lines = response_text.splitlines()
    start_idx = None
    for idx, line in enumerate(lines):
        if line.startswith("--- ") and idx + 1 < len(lines) and lines[idx + 1].startswith("+++ "):
            start_idx = idx
            break
    if start_idx is None:
        return ""
    return "\n".join(lines[start_idx:]).strip() + "\n"


def parse_benchmark_metric(stdout: str) -> float | None:
    """Parse a numeric benchmark metric (higher is better) from JSON or key=value stdout."""
    text = stdout.strip()
    if not text:
        return None
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
                for key in ("metric", "tok_s", "tokens_per_sec", "speedup", "score"):
                    if key in obj and isinstance(obj[key], (int, float)):
                        return float(obj[key])
            except json.JSONDecodeError:
                pass
    matches = _METRIC_RE.findall(text)
    if matches:
        return float(matches[-1])
    return None


def _resolve_endpoint_and_key(provider: str, base_url: str | None) -> tuple[str, str]:
    if provider == "mock":
        return "", ""
    if provider == "baseten":
        url = (base_url or BASETEN_BASE_URL).rstrip("/")
        return f"{url}/chat/completions", os.environ.get("BASETEN_API_KEY", "").strip()
    if provider == "openrouter":
        url = (base_url or OPENROUTER_BASE_URL).rstrip("/")
        return f"{url}/chat/completions", os.environ.get("OPENROUTER_API_KEY", "").strip()
    if provider == "nebius":
        url = (base_url or NEBIUS_BASE_URL).rstrip("/")
        return f"{url}/chat/completions", os.environ.get("NEBIUS_API_KEY", "").strip()
    # Default: generic OpenAI-compatible local or remote server
    url = (base_url or DEFAULT_LOCAL_BASE_URL).rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    return url, os.environ.get("OPENAI_API_KEY", "").strip()


def query_openai_compatible(
    messages: Sequence[dict[str, str]],
    *,
    provider: str = "openai",
    base_url: str | None = DEFAULT_LOCAL_BASE_URL,
    model: str = "local-superopt",
    temperature: float = 0.2,
    max_tokens: int = 2048,
    seed: int = 42,
    timeout: int = 120,
) -> str:
    """Send a chat-completions request to an OpenAI-compatible server."""
    endpoint, api_key = _resolve_endpoint_and_key(provider, base_url)
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "halo-ft-inkling-superopt/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/whitecircle/halo"
        headers["X-Title"] = "Halo Superopt Loop"

    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"{provider} chat/completions error {exc.code}: {body}") from exc

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"{provider} returned empty choices")
    content = choices[0].get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"{provider} returned empty message content")
    return content.strip()


def build_superopt_prompt(
    *,
    target_files: Sequence[str],
    file_contents: dict[str, str],
    goal: str,
    best_metric: float,
    iteration: int,
    history_notes: Sequence[str],
) -> list[dict[str, str]]:
    """Construct system + user messages for one superopt proposal round."""
    lines = [
        f"Iteration: {iteration}",
        f"Goal: {goal}",
        f"CurrentBestMetric: {best_metric:.6f}",
        f"TargetFiles: {', '.join(target_files)}",
    ]
    if history_notes:
        lines.append("RecentHistory:")
        lines.extend(f"- {note}" for note in history_notes[-4:])

    for rel_path in target_files:
        src = file_contents.get(rel_path, "")
        lines.append(f"\nFile {rel_path}:\n```python\n{src}\n```")

    lines.append("\nRespond with:\n### Roofline\n<concise analysis>\n\n### Patch\n```diff\n<unified diff>\n```")
    return [
        {"role": "system", "content": SUPEROPT_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _run_shell(cmd: str, cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        shell=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def workspace_root() -> Path:
    """Directory the sandbox worktrees are created under.

    pytest imports the ``__init__.py`` of every ancestor of a collected module, so a workspace below a
    directory that is itself a Python package pulls in code we do not own: a stray ``/tmp/__init__.py``,
    as another project leaves behind, makes every parity command fail while importing it. Take the first
    root whose ancestors are free of ``__init__.py``: ``$HALO_SUPEROPT_TMP``, then the system temp dir,
    then a private cache directory, and create it on first use.
    """
    candidates = []
    override = os.environ.get("HALO_SUPEROPT_TMP", "").strip()
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(Path(tempfile.gettempdir()))
    candidates.append(Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "halo-superopt")

    for root in candidates:
        if has_package_ancestor(root):
            continue
        root.mkdir(parents=True, exist_ok=True)
        return root
    raise RuntimeError(
        "No safe sandbox root for the superopt loop: every candidate sits below a directory holding "
        f"__init__.py ({', '.join(str(c) for c in candidates)}). Set HALO_SUPEROPT_TMP to a clean path."
    )


def evaluate_patch_in_worktree(
    *,
    repo_root: Path,
    base_ref: str,
    diff_text: str,
    test_cmd: str,
    bench_cmd: str | None = None,
    baseline_diffs: Sequence[str] = (),
    timeout: int = 300,
) -> tuple[bool, bool, float | None, str, str, str]:
    """Apply ``diff_text`` in a clean temporary git worktree and run parity + benchmark gates.

    Returns ``(patch_applied, parity_passed, bench_metric, error, test_tail, bench_tail)``.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="halo-superopt-wt-", dir=workspace_root()))
    worktree_dir = tmp_dir / "wt"
    worktree_created = False
    try:
        add_res = subprocess.run(
            ["git", "worktree", "add", "--detach", str(worktree_dir), base_ref],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        if add_res.returncode != 0:
            return False, False, None, f"git worktree add failed: {add_res.stderr.strip()}", "", ""
        worktree_created = True

        # Re-apply any previously accepted winning diffs onto the base ref first.
        for prev_diff in baseline_diffs:
            prev_res = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                cwd=str(worktree_dir),
                input=prev_diff,
                capture_output=True,
                text=True,
            )
            if prev_res.returncode != 0:
                return False, False, None, f"baseline diff apply failed: {prev_res.stderr.strip()}", "", ""

        apply_res = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=str(worktree_dir),
            input=diff_text,
            capture_output=True,
            text=True,
        )
        if apply_res.returncode != 0:
            return False, False, None, f"git apply failed: {apply_res.stderr.strip()}", "", ""

        test_res = _run_shell(test_cmd, cwd=worktree_dir, timeout=timeout)
        test_tail = (test_res.stdout + "\n" + test_res.stderr).strip()[-800:]
        if test_res.returncode != 0:
            return True, False, None, f"parity test failed (rc={test_res.returncode})", test_tail, ""

        if bench_cmd:
            bench_res = _run_shell(bench_cmd, cwd=worktree_dir, timeout=timeout)
            bench_tail = (bench_res.stdout + "\n" + bench_res.stderr).strip()[-800:]
            if bench_res.returncode != 0:
                return True, True, None, f"benchmark failed (rc={bench_res.returncode})", test_tail, bench_tail
            metric = parse_benchmark_metric(bench_res.stdout)
            if metric is None:
                return True, True, None, "could not parse benchmark metric", test_tail, bench_tail
            return True, True, metric, "", test_tail, bench_tail

        return True, True, 1.0, "", test_tail, ""
    finally:
        if worktree_created:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(worktree_dir)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _compute_reward(
    *,
    patch_applied: bool,
    parity_passed: bool,
    kept: bool,
    metric: float | None,
    best_before: float,
) -> float:
    if not patch_applied:
        return 0.0
    if not parity_passed:
        return 0.2
    if not kept:
        return 0.5
    bonus = 0.0
    if metric is not None and best_before > 0:
        bonus = max(0.0, min(1.0, (metric - best_before) / best_before))
    return round(1.0 + bonus, 6)


def _read_current_files(
    repo_root: Path,
    base_ref: str,
    target_files: Sequence[str],
    accepted_diffs: Sequence[str],
) -> dict[str, str]:
    """Read target files reflecting ``base_ref`` plus all accepted winning diffs."""
    if not accepted_diffs:
        out: dict[str, str] = {}
        for rel in target_files:
            p = repo_root / rel
            if p.is_file():
                out[rel] = p.read_text(encoding="utf-8")
            else:
                res = subprocess.run(
                    ["git", "show", f"{base_ref}:{rel}"],
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                )
                out[rel] = res.stdout if res.returncode == 0 else ""
        return out

    tmp_dir = Path(tempfile.mkdtemp(prefix="halo-superopt-read-", dir=workspace_root()))
    wt = tmp_dir / "wt"
    created = False
    try:
        res = subprocess.run(
            ["git", "worktree", "add", "--detach", str(wt), base_ref],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return {
                rel: (repo_root / rel).read_text(encoding="utf-8")
                for rel in target_files
                if (repo_root / rel).is_file()
            }
        created = True
        for diff in accepted_diffs:
            subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"], cwd=str(wt), input=diff, capture_output=True, text=True
            )
        return {rel: (wt / rel).read_text(encoding="utf-8") for rel in target_files if (wt / rel).is_file()}
    finally:
        if created:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt)], cwd=str(repo_root), capture_output=True, text=True
            )
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_superopt_loop(
    *,
    repo_root: Path,
    target_files: Sequence[str],
    test_cmd: str,
    bench_cmd: str | None = None,
    goal: str = "Optimize throughput and memory efficiency while preserving exact numerical parity",
    provider: str = "openai",
    base_url: str | None = DEFAULT_LOCAL_BASE_URL,
    model: str = "local-superopt",
    base_ref: str = "HEAD",
    max_iters: int = 3,
    n_candidates: int = 1,
    initial_metric: float = 1.0,
    min_improvement_ratio: float = 1.0,
    temperature: float = 0.2,
    seed: int = 42,
    trajectory_out: Path | None = None,
    apply_winners: bool = False,
    whitecircle_mode: str = "offline",
    mock_proposer: Callable[[int, int, list[dict[str, str]]], str] | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Run the closed-loop superoptimizer with parallel candidate proposals per round."""
    if n_candidates < 1:
        raise ValueError(f"n_candidates must be >= 1, got {n_candidates}")
    if max_iters < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}")

    best_metric = float(initial_metric)
    accepted_diffs: list[str] = []
    history_notes: list[str] = []
    all_results: list[CandidateResult] = []

    if trajectory_out is not None:
        trajectory_out.parent.mkdir(parents=True, exist_ok=True)
        trajectory_out.write_text("", encoding="utf-8")

    def _propose(iteration: int, cand_idx: int, prompt_msgs: list[dict[str, str]]) -> str:
        if mock_proposer is not None:
            return mock_proposer(iteration, cand_idx, prompt_msgs)
        if provider == "mock":
            return "### Roofline\nNo-op mock candidate.\n\n### Patch\n```diff\n```"
        cand_temp = temperature if n_candidates == 1 else min(1.0, temperature + 0.1 * cand_idx)
        return query_openai_compatible(
            prompt_msgs,
            provider=provider,
            base_url=base_url,
            model=model,
            temperature=cand_temp,
            seed=seed + iteration * 100 + cand_idx,
            timeout=timeout,
        )

    for iteration in range(1, max_iters + 1):
        file_contents = _read_current_files(repo_root, base_ref, target_files, accepted_diffs)
        prompt_msgs = build_superopt_prompt(
            target_files=target_files,
            file_contents=file_contents,
            goal=goal,
            best_metric=best_metric,
            iteration=iteration,
            history_notes=history_notes,
        )

        # Generate n_candidates proposals in parallel for this round.
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_candidates) as pool:
            futs = [pool.submit(_propose, iteration, c_idx, prompt_msgs) for c_idx in range(n_candidates)]
            responses = [f.result() for f in futs]

        round_candidates: list[CandidateResult] = []
        best_round_idx: int | None = None
        best_round_metric = best_metric * min_improvement_ratio

        for c_idx, resp_text in enumerate(responses):
            diff_text = extract_unified_diff(resp_text)
            patch_extracted = bool(diff_text.strip())
            if not patch_extracted:
                patch_applied, parity_passed, metric = False, False, None
                err, test_tail, bench_tail = "no unified diff found in model response", "", ""
            else:
                patch_applied, parity_passed, metric, err, test_tail, bench_tail = evaluate_patch_in_worktree(
                    repo_root=repo_root,
                    base_ref=base_ref,
                    diff_text=diff_text,
                    test_cmd=test_cmd,
                    bench_cmd=bench_cmd,
                    baseline_diffs=accepted_diffs,
                    timeout=timeout,
                )

            qualifies = patch_applied and parity_passed and metric is not None and metric > best_round_metric
            if qualifies and metric is not None:
                best_round_metric = metric
                best_round_idx = c_idx

            events, policy_ids = build_whitecircle_events(prompt_msgs, resp_text)
            wc_grade = grade_trajectory(prompt_msgs, resp_text, mode=whitecircle_mode).to_dict()

            round_candidates.append(
                CandidateResult(
                    iteration=iteration,
                    candidate_index=c_idx,
                    model=model,
                    provider=provider,
                    base_url=base_url or "",
                    target_files=list(target_files),
                    patch_extracted=patch_extracted,
                    patch_applied=patch_applied,
                    parity_passed=parity_passed,
                    benchmark_metric=metric,
                    best_metric_before=best_metric,
                    best_metric_after=best_metric,
                    kept=False,
                    decision="revert",
                    reward=0.0,
                    diff_text=diff_text,
                    error=err,
                    test_stdout_tail=test_tail,
                    bench_stdout_tail=bench_tail,
                    messages=[*prompt_msgs, {"role": "assistant", "content": resp_text}],
                    whitecircle_events=events,
                    whitecircle_policy_ids=policy_ids,
                    whitecircle_grade=wc_grade,
                )
            )

        if best_round_idx is not None:
            winner = round_candidates[best_round_idx]
            winner.kept = True
            winner.decision = "keep"
            winner.best_metric_after = best_round_metric
            best_metric = best_round_metric
            accepted_diffs.append(winner.diff_text)
            if apply_winners:
                apply_res = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", "-"],
                    cwd=str(repo_root),
                    input=winner.diff_text,
                    capture_output=True,
                    text=True,
                )
                if apply_res.returncode != 0:
                    raise RuntimeError(f"Failed to apply winner patch to repo: {apply_res.stderr.strip()}")
            history_notes.append(f"iter {iteration} cand {best_round_idx}: KEPT (metric={best_metric:.4f})")
        else:
            history_notes.append(f"iter {iteration}: REVERTED all {n_candidates} candidate(s)")

        for cand in round_candidates:
            cand.reward = _compute_reward(
                patch_applied=cand.patch_applied,
                parity_passed=cand.parity_passed,
                kept=cand.kept,
                metric=cand.benchmark_metric,
                best_before=cand.best_metric_before,
            )
            all_results.append(cand)
            if trajectory_out is not None:
                with trajectory_out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(cand.to_dict(), ensure_ascii=False) + "\n")

    return {
        "model": model,
        "provider": provider,
        "base_url": base_url or "",
        "iterations": max_iters,
        "n_candidates": n_candidates,
        "initial_metric": initial_metric,
        "final_best_metric": best_metric,
        "kept_count": sum(1 for r in all_results if r.kept),
        "reverted_count": sum(1 for r in all_results if not r.kept),
        "total_candidates": len(all_results),
        "trajectory_out": str(trajectory_out) if trajectory_out is not None else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Closed-loop autonomous Halo superoptimizer runner.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--target-files", nargs="+", required=True, help="Relative repo paths to optimize.")
    parser.add_argument("--test-cmd", required=True, help="Parity test command (e.g., pytest -q ...).")
    parser.add_argument("--bench-cmd", default=None, help="Optional benchmark command emitting metric=<float>.")
    parser.add_argument("--goal", default="Optimize throughput and memory efficiency while preserving exact parity.")
    parser.add_argument("--provider", choices=("openai", "baseten", "openrouter", "nebius", "mock"), default="openai")
    parser.add_argument("--base-url", default=DEFAULT_LOCAL_BASE_URL, help="OpenAI-compatible /v1 base URL.")
    parser.add_argument("--model", default="local-superopt")
    parser.add_argument("--base-ref", default="HEAD")
    parser.add_argument("--max-iters", type=int, default=3)
    parser.add_argument("--n-candidates", type=int, default=1, help="Parallel candidate proposals per round.")
    parser.add_argument("--initial-metric", type=float, default=1.0)
    parser.add_argument("--min-improvement-ratio", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trajectory-out", type=Path, default=Path("data/ft_inkling/superopt_trajectories.jsonl"))
    parser.add_argument("--apply-winners", action="store_true", help="Apply accepted winning diffs to repo_root.")
    parser.add_argument("--whitecircle-mode", choices=("auto", "api", "offline"), default="offline")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args(argv)

    summary = run_superopt_loop(
        repo_root=args.repo_root,
        target_files=args.target_files,
        test_cmd=args.test_cmd,
        bench_cmd=args.bench_cmd,
        goal=args.goal,
        provider=args.provider,
        base_url=args.base_url,
        model=args.model,
        base_ref=args.base_ref,
        max_iters=args.max_iters,
        n_candidates=args.n_candidates,
        initial_metric=args.initial_metric,
        min_improvement_ratio=args.min_improvement_ratio,
        temperature=args.temperature,
        seed=args.seed,
        trajectory_out=args.trajectory_out,
        apply_winners=args.apply_winners,
        whitecircle_mode=args.whitecircle_mode,
        timeout=args.timeout,
    )
    print(json.dumps(summary, indent=2))  # noqa: T201 - CLI output is the interface
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
