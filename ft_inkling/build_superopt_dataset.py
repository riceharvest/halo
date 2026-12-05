#!/usr/bin/env python3
"""Build contamination-free Halo Superopt SFT/RL training traces.

Combines three complementary sources into Halo SFT-compatible ``messages`` JSONL
trajectories ``(profile/bottleneck + source) -> (roofline reasoning + unified diff + parity check)``:

1. Verified Halo git optimization commits/diffs across optimization branches
   (``work``, ``opt-hf-superopt``, ``opt-meta``, ``opt-gemma``, ``opt-nemotron``).
2. Firecrawl-scraped fresh Triton / PyTorch / Blackwell / Halo technical docs.
3. Nebius Token Factory / Baseten Model APIs / OpenRouter synthetic kernel-optimization traces
   (with a deterministic ``--provider mock`` mode for offline testing). Teacher calls run on a bounded
   thread pool (``--workers``, 16 by default) with a per-spec retry, so a 1,000-spec batch survives a
   dropped connection.

Enforces a strict file/module-level holdout split (``train_modules`` vs ``eval_modules``)
and verifies 0% module overlap + 0% text/URL/n-gram overlap via ``ft_inkling.check_overlap``.

Usage:
    python -m ft_inkling.build_superopt_dataset \
        --repo-root . \
        --branches work opt-hf-superopt opt-meta opt-gemma opt-nemotron \
        --base-ref halo/competition \
        --output-dir data/ft_inkling/superopt \
        --provider mock
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ft_inkling.check_overlap import (
    check_records_overlap,
    deduplicate_records,
    index_records,
    load_jsonl,
)
from ft_inkling.generate_dataset import (
    DEFAULT_WORKERS,
    ProviderConfig,
    _call_chat_completion_with_retry,
    _extract_json_object,
    parallel_map,
    resolve_provider,
)
from ft_inkling.openrouter_decisions import (
    DECISION_MODEL_FREE,
    DEFAULT_MIN_SIGNAL_DENSITY,
    gate_documents,
)

logger = logging.getLogger(__name__)

DEFAULT_OPT_BRANCHES: tuple[str, ...] = (
    "work",
    "opt-hf-superopt",
    "opt-meta",
    "opt-gemma",
    "opt-nemotron",
)

CODE_EXTENSIONS: frozenset[str] = frozenset({".py", ".cu", ".cuh", ".cpp", ".h", ".hpp", ".triton"})
IGNORED_FILENAMES: frozenset[str] = frozenset({"pyproject.toml", "uv.lock", "package-lock.json"})

SUPEROPT_SYSTEM_PROMPT = (
    "You are a specialist Halo/Triton GPU kernel and performance superoptimizer. "
    "Given a performance bottleneck and target source code, perform roofline analysis, "
    "propose a minimal unified diff patch, and specify exact parity and benchmark checks."
)

#: The row's ``tools`` column (`tools_field` in the recipe): the two tools a superopt trajectory calls.
SUPEROPT_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read one file of the checkout before changing it.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "repository-relative path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the module's parity and benchmark checks inside the Halo image.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "the command to run"}},
                "required": ["command"],
            },
        },
    },
)

SYNTHETIC_KERNEL_PROMPT = """\
You are generating a verified Halo/Triton GPU kernel optimization training trajectory.
Return ONE strict JSON object with keys:
- "roofline": concise roofline and memory-bandwidth bottleneck analysis (3-5 sentences).
- "diff": valid unified diff patch (starting with --- a/... and +++ b/...) optimizing the source.
- "verification": concise pytest parity + throughput check command.

MODULE: {module_id}
TARGET_FILE: {target_file}
HARDWARE: {hardware}
BOTTLENECK: {bottleneck}
SOURCE:
{source_code}

Return ONLY valid JSON with no surrounding prose."""


def normalize_module_id(file_path: str) -> str:
    """Map a repository file path to a canonical module identifier for holdout grouping."""
    clean = file_path.strip().replace("\\", "/").lstrip("./")
    parts = [p for p in clean.split("/") if p]
    if not parts:
        return "unknown"
    stem = Path(parts[-1]).stem
    if len(parts) >= 3 and parts[0] == "halo" and parts[1] == "models":
        return f"halo.models.{parts[2]}"
    if len(parts) >= 3 and parts[0] == "halo":
        return f"halo.{parts[1]}.{stem}"
    if len(parts) == 2:
        return f"{parts[0]}.{stem}"
    return stem


def _module_from_url(url: str) -> str:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "doc").lower().replace(".", "_")
    slug_parts = [p for p in parsed.path.strip("/").split("/") if p]
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", slug_parts[-1]) if slug_parts else "index"
    return f"doc.{host}.{slug}".lower()


def _run_git(repo_root: Path, args: Sequence[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=check,
    )


def _git_ref_exists(repo_root: Path, ref: str) -> bool:
    res = _run_git(repo_root, ["rev-parse", "--verify", "--quiet", ref])
    return res.returncode == 0


def _infer_optimization_tags(subject: str, diff_text: str) -> list[str]:
    haystack = f"{subject}\n{diff_text}".lower()
    patterns: list[tuple[str, str]] = [
        ("fused_ce", r"softcap|cross_entropy|fused.*ce|liger"),
        ("moe_tiling", r"moe_route|256-slot|expert|grouped_gemm|permute"),
        ("adaptive_gc", r"adaptive.*gc|checkpoint|reentrant|activation.*memory"),
        ("triton_kernel", r"@triton\.jit|tl\.load|tl\.store|triton"),
        ("mamba_scan", r"mamba|ssd|batched.?gemm|chunk_scan|fla"),
        ("low_precision", r"fp8|mxfp8|bf16|deepgemm|quant"),
    ]
    tags = [name for name, pat in patterns if re.search(pat, haystack)]
    return tags or ["kernel_opt"]


def _suggest_test_command(files: Sequence[str], module_group: str) -> str:
    for path in files:
        if path.startswith("tests/") and path.endswith(".py"):
            return f"pytest -q {path}"
    safe_mod = module_group.replace(".", "_")
    return f"pytest -q -k {safe_mod}"


def _format_user_prompt(
    *,
    module_group: str,
    branch: str,
    subject: str,
    hardware: str,
    files: Sequence[str],
    source_blocks: Sequence[tuple[str, str]],
) -> str:
    """The user turn: this trace's own module, goal and files, with no fixed run of eight words between them.

    The fields are ordered so the varying ones land within seven tokens of each other. A block of fixed
    scaffolding eight words long would be shared by every trace the builder makes, and the 8-gram gate would
    then read the builder's own header as one trace leaking into another.
    """
    lines = [
        f"Hardware: {hardware}",
        f"Module: {module_group}",
        f"Branch: {branch}",
        f"Files: {', '.join(files)}",
        f"Goal: {subject}",
    ]
    for path, snippet in source_blocks:
        lines.append(f"\nFile {path}:\n```python\n{snippet}\n```")
    return "\n".join(lines)


def _roofline_note(
    *,
    module_group: str,
    tags: Sequence[str],
    subject: str,
    roofline_note: str | None = None,
) -> str:
    """The assistant's reasoning for one trace: the teacher's roofline, else a derived statement of the goal."""
    tag_str = ", ".join(tags)
    return roofline_note or f"{module_group} bottleneck ({tag_str}): {subject}."


def _format_assistant_response(
    *,
    module_group: str,
    tags: Sequence[str],
    subject: str,
    diff_text: str,
    verification_cmd: str,
    roofline_note: str | None = None,
) -> str:
    """The final answer's text: the patch and the check, with the roofline kept as ``reasoning_content``.

    The heading names the module and the goal, so the text before the diff fence is this trace's own and the
    8-gram gate does not read the shared ``### Patch`` boilerplate as leakage between two modules.
    """
    tag_str = ", ".join(tags)
    return (
        f"### Patch - {module_group} ({tag_str}): {subject}\n```diff\n{diff_text.strip()}\n```\n\n"
        f"### Verification\n`{verification_cmd}`"
    )


def native_trajectory(
    *,
    user_content: str,
    reasoning: str,
    source_blocks: Sequence[tuple[str, str]],
    answer: str,
    verification_cmd: str | None = None,
    files: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """One trajectory in Halo's native thinking + tool-call shape.

    The assistant turn that acts carries its chain of thought as ``reasoning_content``, the key Halo hands a chat
    template beside ``content`` (``halo/data/chat_render.py``), and its calls as OpenAI-shaped ``tool_calls``; each
    ``tool`` turn answers one call by its ``tool_call_id``. The final assistant turn holds the deliverable, so a
    template that renders a tool round and a template that renders none both train on the patch.

    A tool result states only what this build actually knows: the pre-patch source it read, and the command it
    means to run with the paths that command covers. No test is claimed to have passed that was not run.
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SUPEROPT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    paths = [path for path, _ in source_blocks] or list(files or [])
    if paths and verification_cmd:
        source = next((snippet for path, snippet in source_blocks if path == paths[0]), "")
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": reasoning,
                "tool_calls": [
                    {
                        "id": "call_read",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": {"path": paths[0]}},
                    },
                    {
                        "id": "call_tests",
                        "type": "function",
                        "function": {"name": "run_tests", "arguments": {"command": verification_cmd}},
                    },
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": "call_read", "name": "read_file", "content": source.strip()})
        messages.append(
            {
                "role": "tool",
                "tool_call_id": "call_tests",
                "name": "run_tests",
                "content": f"{verification_cmd}\ncovers: {', '.join(paths)}",
            }
        )
    messages.append({"role": "assistant", "content": answer, "reasoning_content": reasoning})
    return messages


def extract_git_commit_traces(
    repo_root: Path,
    *,
    branches: Sequence[str] = DEFAULT_OPT_BRANCHES,
    base_ref: str = "halo/competition",
    max_commits_per_branch: int = 25,
    max_diff_chars: int = 8000,
    max_source_chars: int = 4000,
    hardware: str = "NVIDIA B200 SM100",
) -> list[dict[str, Any]]:
    """Extract verified optimization commit trajectories from Halo git branches."""
    traces: list[dict[str, Any]] = []
    seen_shas: set[str] = set()
    has_base = _git_ref_exists(repo_root, base_ref)

    for branch in branches:
        if not _git_ref_exists(repo_root, branch):
            continue

        rev_range = f"{base_ref}..{branch}" if has_base else branch
        log_res = _run_git(
            repo_root,
            [
                "log",
                "--no-merges",
                f"--max-count={max_commits_per_branch}",
                "--format=%H%x1f%P%x1f%s",
                rev_range,
            ],
        )
        if log_res.returncode != 0:
            continue

        for raw_line in log_res.stdout.splitlines():
            parts = raw_line.split("\x1f")
            if len(parts) != 3:
                continue
            sha, parents_raw, subject = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if not sha or sha in seen_shas:
                continue
            parent_sha = parents_raw.split()[0] if parents_raw else ""
            if not parent_sha:
                continue

            names_res = _run_git(repo_root, ["diff", "--name-only", parent_sha, sha])
            if names_res.returncode != 0:
                continue
            changed_files = [
                f.strip()
                for f in names_res.stdout.splitlines()
                if f.strip()
                and Path(f.strip()).suffix in CODE_EXTENSIONS
                and Path(f.strip()).name not in IGNORED_FILENAMES
            ]
            if not changed_files:
                continue

            diff_res = _run_git(repo_root, ["diff", "--unified=3", parent_sha, sha, "--", *changed_files])
            diff_text = diff_res.stdout.strip()
            if not diff_text:
                continue
            if len(diff_text) > max_diff_chars:
                diff_text = diff_text[:max_diff_chars].rstrip() + "\n# ... diff truncated ..."

            source_blocks: list[tuple[str, str]] = []
            remaining_chars = max_source_chars
            for rel_path in changed_files[:3]:
                if remaining_chars <= 200:
                    break
                show_res = _run_git(repo_root, ["show", f"{parent_sha}:{rel_path}"])
                if show_res.returncode == 0 and show_res.stdout.strip():
                    snippet = show_res.stdout[:remaining_chars].rstrip()
                    source_blocks.append((rel_path, snippet))
                    remaining_chars -= len(snippet)

            modules = sorted({normalize_module_id(f) for f in changed_files})
            module_group = modules[0]
            tags = _infer_optimization_tags(subject, diff_text)
            verification_cmd = _suggest_test_command(changed_files, module_group)

            user_content = _format_user_prompt(
                module_group=module_group,
                branch=branch,
                subject=subject,
                hardware=hardware,
                files=changed_files,
                source_blocks=source_blocks,
            )
            assistant_content = _format_assistant_response(
                module_group=module_group,
                tags=tags,
                subject=subject,
                diff_text=diff_text,
                verification_cmd=verification_cmd,
            )
            reasoning = _roofline_note(module_group=module_group, tags=tags, subject=subject)

            seen_shas.add(sha)
            traces.append(
                {
                    "id": f"git-{branch}-{sha[:10]}",
                    "source_kind": "git_commit",
                    "branch": branch,
                    "commit_sha": sha,
                    "modules": modules,
                    "module_group": module_group,
                    "files": changed_files,
                    "tags": tags,
                    "verification_cmd": verification_cmd,
                    "tools": [dict(tool) for tool in SUPEROPT_TOOLS],
                    "messages": native_trajectory(
                        user_content=user_content,
                        reasoning=reasoning,
                        source_blocks=source_blocks,
                        answer=assistant_content,
                        verification_cmd=verification_cmd,
                        files=changed_files,
                    ),
                }
            )

    return traces


def build_firecrawl_doc_traces(
    docs: Sequence[dict[str, Any]],
    *,
    provider: str = "none",
    model: str | None = None,
    gate_mode: str = "off",
    decision_model: str = DECISION_MODEL_FREE,
    min_signal_density: int = DEFAULT_MIN_SIGNAL_DENSITY,
    gate_report: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Convert Firecrawl-scraped Triton/PyTorch/Blackwell/Halo docs into superopt traces.

    Each document passes the decision gate first (:func:`~ft_inkling.openrouter_decisions.gate_documents`), so a
    page the gate calls thin never costs a teacher call. When the gate routes a document to a rung of the teacher
    ladder and the provider serves those ids, that rung generates the document's trace. The gate report is written
    into ``gate_report`` when the caller passes one, so a run records what was dropped and why.
    """
    gated, report = gate_documents(
        docs,
        mode=gate_mode,
        model=decision_model,
        min_signal_density=min_signal_density,
    )
    if gate_report is not None:
        gate_report.update(report)
    cfg = resolve_provider(provider, model) if provider in ("nebius", "openrouter", "baseten") else None
    traces: list[dict[str, Any]] = []

    for idx, (doc, decision) in enumerate(gated):
        url = str(doc.get("source_url") or doc.get("url") or f"https://docs.local/doc-{idx}")
        title = str(doc.get("title") or f"Kernel Doc {idx}")
        markdown = str(doc.get("markdown") or doc.get("text") or "").strip()
        if not markdown:
            continue

        module_id = str(doc.get("module_id") or _module_from_url(url))
        snippet = markdown[:3000]
        user_msg = f"Doc: {title}\nModule: {module_id}\nSource: {url}\n\n{snippet}"
        doc_cfg = (
            cfg
            if cfg is None or decision.rung is None or cfg.provider != "openrouter"
            else cfg.with_model(decision.rung.model)
        )

        if doc_cfg is not None:
            prompt = (
                f"Summarize GPU kernel optimization rules from this technical document as JSON "
                f'with keys "roofline" (str) and "checklist" (list[str]).\n\nTITLE: {title}\nURL: {url}\n{snippet}'
            )
            raw = _call_chat_completion_with_retry(doc_cfg, prompt)
            parsed = _extract_json_object(raw)
            roofline = str(parsed.get("roofline") or "").strip()
            checklist = [str(x).strip() for x in (parsed.get("checklist") or []) if str(x).strip()]
            bullet_lines = "\n".join(f"- {item}" for item in checklist[:4])
            answer = f"### Guidance\n{bullet_lines}\nSource: [{url}]"
            generator = doc_cfg.label
        else:
            first_para = next((p.strip() for p in markdown.split("\n\n") if p.strip()), markdown[:300])
            roofline = f"{title} ({module_id}): {first_para[:400]}"
            answer = f"### Reference\n[{url}]"
            generator = "firecrawl-doc"

        traces.append(
            {
                "id": f"doc-{idx}-{hashlib.sha256(url.encode('utf-8')).hexdigest()[:8]}",
                "source_kind": "firecrawl_doc",
                "source_url": url,
                "modules": [module_id],
                "module_group": module_id,
                "files": [url],
                "generator": generator,
                "gate": decision.to_dict(),
                "tools": [dict(tool) for tool in SUPEROPT_TOOLS],
                "messages": [
                    {"role": "system", "content": SUPEROPT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": answer, "reasoning_content": roofline},
                ],
            }
        )

    return traces


def _synthetic_kernel_trace(spec: dict[str, Any], cfg: ProviderConfig, *, index: int) -> dict[str, Any]:
    """One synthetic kernel-optimization trace: the teacher's roofline, patch and check, or the mock stand-in."""
    module_id = str(spec["module_id"])
    target_file = str(spec["target_file"])
    bottleneck = str(spec["bottleneck"])
    source_code = str(spec["source_code"])
    hardware = str(spec.get("hardware") or "NVIDIA B200 SM100")
    test_cmd = str(spec.get("test_cmd") or f"pytest -q -k {module_id.replace('.', '_')}")

    if cfg.provider == "mock":
        roofline = f"{module_id} ({hardware}): {bottleneck}."
        first_line = source_code.splitlines()[0] if source_code.splitlines() else "pass"
        # The hunk header names the module, so the stand-in patch is one spec's own text rather than a
        # string every mock trace shares.
        diff_text = (
            f"--- a/{target_file}\n"
            f"+++ b/{target_file}\n"
            f"@@ -1,1 +1,2 @@ {module_id}\n"
            f" {first_line}\n"
            f"+# optimized({module_id}): {bottleneck[:60]}"
        )
        verification = test_cmd
    else:
        prompt = SYNTHETIC_KERNEL_PROMPT.format(
            module_id=module_id,
            target_file=target_file,
            hardware=hardware,
            bottleneck=bottleneck,
            source_code=source_code[:4000],
        )
        raw = _call_chat_completion_with_retry(cfg, prompt)
        parsed = _extract_json_object(raw)
        roofline = str(parsed.get("roofline") or bottleneck).strip()
        diff_text = str(parsed.get("diff") or "").strip()
        verification = str(parsed.get("verification") or test_cmd).strip()

    user_msg = _format_user_prompt(
        module_group=module_id,
        branch=f"synthetic-{cfg.provider}",
        subject=bottleneck,
        hardware=hardware,
        files=[target_file],
        source_blocks=[(target_file, source_code)],
    )
    assistant_msg = _format_assistant_response(
        module_group=module_id,
        tags=["synthetic_kernel_opt"],
        subject=bottleneck,
        diff_text=diff_text,
        verification_cmd=verification,
        roofline_note=roofline,
    )

    return {
        "id": f"synth-{cfg.provider}-{index}-{hashlib.sha256(module_id.encode('utf-8')).hexdigest()[:8]}",
        "source_kind": f"synthetic_{cfg.provider}",
        "generator": cfg.label,
        "modules": [module_id],
        "module_group": module_id,
        "files": [target_file],
        "verification_cmd": verification,
        "tools": [dict(tool) for tool in SUPEROPT_TOOLS],
        "messages": native_trajectory(
            user_content=user_msg,
            reasoning=roofline,
            source_blocks=[(target_file, source_code)],
            answer=assistant_msg,
            verification_cmd=verification,
            files=[target_file],
        ),
    }


def generate_synthetic_kernel_traces(
    specs: Sequence[dict[str, Any]],
    *,
    provider: str = "mock",
    model: str | None = None,
    workers: int = DEFAULT_WORKERS,
) -> list[dict[str, Any]]:
    """Generate synthetic kernel-optimization traces via Baseten, Nebius, OpenRouter, or mock.

    Specs are generated on ``workers`` threads, because a 1,000-spec batch is wall-clock bound on the teacher.
    The traces come back in spec order whatever order the calls finish in, and a spec whose call failed after its
    retries is dropped with a warning; a run that produced nothing at all raises rather than writing an empty split.
    """
    cfg = resolve_provider(provider, model)
    if not specs:
        return []

    traces = parallel_map(
        lambda index, spec: _synthetic_kernel_trace(spec, cfg, index=index),
        specs,
        workers=workers,
        what=f"{cfg.provider} synthetic kernel spec",
    )
    if not traces:
        raise RuntimeError(
            f"the {cfg.provider} teacher generated none of {len(specs)} synthetic kernel traces; "
            f"see the warnings for the reason each call failed"
        )
    return traces


def check_module_overlap(
    train_records: Sequence[dict[str, Any]],
    eval_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Verify strict file and module disjointness between train and eval splits."""
    train_modules = {str(m) for rec in train_records for m in (rec.get("modules") or [])}
    eval_modules = {str(m) for rec in eval_records for m in (rec.get("modules") or [])}
    train_files = {str(f) for rec in train_records for f in (rec.get("files") or [])}
    eval_files = {str(f) for rec in eval_records for f in (rec.get("files") or [])}

    shared_modules = sorted(train_modules & eval_modules)
    shared_files = sorted(train_files & eval_files)
    return {
        "train_modules": sorted(train_modules),
        "eval_modules": sorted(eval_modules),
        "shared_modules": shared_modules,
        "shared_files": shared_files,
        "clean": not shared_modules and not shared_files,
    }


def split_by_module_holdout(
    records: Sequence[dict[str, Any]],
    *,
    eval_modules: Sequence[str] | None = None,
    eval_fraction: float = 0.25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Partition records into strictly disjoint train_modules vs eval_modules splits.

    Any record touching both a train module and an eval module is excluded so that
    no file or module leaks across the split boundary.
    """
    if not records:
        return [], [], {"train_modules": [], "eval_modules": [], "dropped_cross_module": 0}

    all_modules = sorted(
        {str(m) for rec in records for m in (rec.get("modules") or [rec.get("module_group", "unknown")])}
    )
    if eval_modules is not None:
        eval_mod_set = {m.strip() for m in eval_modules if m.strip()}
    else:
        n_eval = max(1, int(round(len(all_modules) * eval_fraction))) if len(all_modules) >= 2 else 0
        # Deterministic hash-based module selection for balanced, reproducible holdout.
        ranked = sorted(all_modules, key=lambda m: hashlib.sha256(m.encode("utf-8")).hexdigest())
        eval_mod_set = set(ranked[:n_eval])

    train_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []
    dropped_cross_module = 0

    for rec in records:
        rec_mods = {str(m) for m in (rec.get("modules") or [rec.get("module_group", "unknown")])}
        touches_eval = bool(rec_mods & eval_mod_set)
        touches_train = bool(rec_mods - eval_mod_set)
        if touches_eval and touches_train:
            dropped_cross_module += 1
            continue
        if touches_eval:
            eval_records.append(rec)
        else:
            train_records.append(rec)

    mod_report = check_module_overlap(train_records, eval_records)
    mod_report["dropped_cross_module"] = dropped_cross_module
    return train_records, eval_records, mod_report


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def render_superopt_dataset_card(
    *,
    dataset_repo: str,
    train_count: int,
    eval_count: int,
    module_report: dict[str, Any],
    overlap_report: dict[str, Any],
) -> str:
    return (
        f"---\n"
        f"license: apache-2.0\n"
        f"tags:\n"
        f"- halo\n"
        f"- triton\n"
        f"- superopt\n"
        f"- white-circle-halo-competition\n"
        f"---\n\n"
        f"# {dataset_repo}\n\n"
        f"Contamination-free Halo/Triton Kernel & Performance Superoptimizer SFT/RL dataset "
        f"built for the White Circle Halo Competition (`ft-inkling`, `thinkingmachines/Inkling-2-Mini`).\n\n"
        f"## Split & Contamination Verification\n\n"
        f"- `train` examples: `{train_count}` (`{len(module_report['train_modules'])}` modules)\n"
        f"- `eval` examples: `{eval_count}` (`{len(module_report['eval_modules'])}` held-out modules)\n"
        f"- Module overlap `clean`: `{module_report['clean']}` "
        f"(shared modules: `{len(module_report['shared_modules'])}`, shared files: `{len(module_report['shared_files'])}`)\n"
        f"- Text/URL/n-gram overlap `clean`: `{overlap_report['clean']}` "
        f"(exact: `{overlap_report['exact_matches']}`, url: `{overlap_report['url_matches']}`, "
        f"ngram: `{overlap_report['ngram_matches']}`)\n"
    )


def build_superopt_dataset(
    *,
    repo_root: Path,
    output_dir: Path,
    branches: Sequence[str] = DEFAULT_OPT_BRANCHES,
    base_ref: str = "halo/competition",
    docs_jsonl: Path | None = None,
    synthetic_specs: Sequence[dict[str, Any]] | None = None,
    provider: str = "none",
    model: str | None = None,
    workers: int = DEFAULT_WORKERS,
    eval_modules: Sequence[str] | None = None,
    eval_fraction: float = 0.25,
    ngram_size: int = 8,
    max_ngram_overlap: float = 0.0,
    max_commits_per_branch: int = 25,
    dataset_repo: str = "dario/halo-superopt-traces",
    strict_overlap: bool = True,
    gate_mode: str = "off",
    decision_model: str = DECISION_MODEL_FREE,
    min_signal_density: int = DEFAULT_MIN_SIGNAL_DENSITY,
) -> dict[str, Any]:
    """End-to-end dataset builder with module holdout and overlap verification."""
    all_records: list[dict[str, Any]] = []
    gate_report: dict[str, Any] = {}

    if branches:
        all_records.extend(
            extract_git_commit_traces(
                repo_root,
                branches=branches,
                base_ref=base_ref,
                max_commits_per_branch=max_commits_per_branch,
            )
        )

    if docs_jsonl is not None and docs_jsonl.is_file():
        docs = load_jsonl(docs_jsonl)
        all_records.extend(
            build_firecrawl_doc_traces(
                docs,
                provider=provider,
                model=model,
                gate_mode=gate_mode,
                decision_model=decision_model,
                min_signal_density=min_signal_density,
                gate_report=gate_report,
            )
        )

    if synthetic_specs:
        synth_provider = "mock" if provider == "none" else provider
        all_records.extend(
            generate_synthetic_kernel_traces(synthetic_specs, provider=synth_provider, model=model, workers=workers)
        )

    all_records = deduplicate_records(all_records)

    train_records, eval_records, module_report = split_by_module_holdout(
        all_records,
        eval_modules=eval_modules,
        eval_fraction=eval_fraction,
    )
    if not module_report["clean"]:
        raise RuntimeError(f"Module/file leakage detected: {module_report}")

    text_overlap = check_records_overlap(
        train_records,
        eval_records,
        ngram_size=ngram_size,
        max_ngram_overlap=max_ngram_overlap,
    ).to_dict()

    if strict_overlap and not text_overlap["clean"] and eval_records:
        # Automatically decontaminate any training record that shares an n-gram,
        # URL, or exact text with the held-out eval split so the final split is
        # provably 0%-contaminated.
        held_out = index_records(eval_records, ngram_size=ngram_size)
        kept = [rec for rec in train_records if not held_out.contaminated_by(rec, max_ngram_overlap=max_ngram_overlap)]
        if len(kept) != len(train_records):
            # Two traces of one module never straddle the holdout, so a drop here is a sibling pair: two
            # files of one package whose shared code reads as an 8-gram. Say which, and how many.
            logger.warning(
                "dropped %d of %d training traces whose text overlapped the held-out split; "
                "sibling modules from one package are the usual cause",
                len(train_records) - len(kept),
                len(train_records),
            )
        train_records = kept
        text_overlap = check_records_overlap(
            train_records,
            eval_records,
            ngram_size=ngram_size,
            max_ngram_overlap=max_ngram_overlap,
        ).to_dict()

    if strict_overlap and not text_overlap["clean"]:
        raise RuntimeError(f"Train/eval text overlap detected: {json.dumps(text_overlap, indent=2)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "train.jsonl", train_records)
    _write_jsonl(output_dir / "eval.jsonl", eval_records)

    manifest = {
        "dataset_repo": dataset_repo,
        "train_count": len(train_records),
        "eval_count": len(eval_records),
        "module_overlap": module_report,
        "text_overlap": text_overlap,
        "decision_gate": gate_report,
    }
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(
        render_superopt_dataset_card(
            dataset_repo=dataset_repo,
            train_count=len(train_records),
            eval_count=len(eval_records),
            module_report=module_report,
            overlap_report=text_overlap,
        ),
        encoding="utf-8",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build contamination-free Halo Superopt SFT/RL dataset.")
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Git repository root.")
    parser.add_argument(
        "--branches",
        nargs="*",
        default=list(DEFAULT_OPT_BRANCHES),
        help="Git branches containing verified Halo optimization commits.",
    )
    parser.add_argument("--base-ref", default="halo/competition", help="Base git ref for commit range.")
    parser.add_argument("--docs-jsonl", type=Path, default=None, help="Optional Firecrawl docs JSONL path.")
    parser.add_argument("--synthetic-specs", type=Path, default=None, help="Optional JSONL of synthetic kernel specs.")
    parser.add_argument("--provider", choices=("none", "mock", "nebius", "openrouter", "baseten"), default="none")
    parser.add_argument("--model", default=None, help="Optional override model name for provider.")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Concurrent teacher calls, one synthetic spec per call (default: %(default)s).",
    )

    parser.add_argument("--eval-modules", nargs="*", default=None, help="Explicit held-out eval module IDs.")
    parser.add_argument("--eval-fraction", type=float, default=0.25, help="Fraction of modules held out for eval.")
    parser.add_argument("--ngram-size", type=int, default=8, help="Word n-gram size for overlap verification.")
    parser.add_argument("--max-ngram-overlap", type=float, default=0.0, help="Max allowed n-gram containment.")
    parser.add_argument("--max-commits-per-branch", type=int, default=25)
    parser.add_argument("--dataset-repo", default="dario/halo-superopt-traces")
    parser.add_argument(
        "--decision-gate",
        choices=("off", "api", "mock"),
        default="off",
        help=(
            "Filter the Firecrawl documents through the OpenRouter Decisions API before a teacher reads one "
            "('api'), with a deterministic local stand-in ('mock') or no filter ('off', the default)."
        ),
    )
    parser.add_argument(
        "--decision-model",
        default=DECISION_MODEL_FREE,
        help=f"Decision model (default: {DECISION_MODEL_FREE}, $0.00 per Mtok).",
    )
    parser.add_argument(
        "--min-signal-density",
        type=int,
        default=DEFAULT_MIN_SIGNAL_DENSITY,
        help="0-based technical density a document needs to be kept (default: %(default)s).",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for train/eval JSONL.")
    parser.add_argument("--allow-overlap", action="store_true", help="Do not fail if text overlap is detected.")
    args = parser.parse_args(argv)

    specs = load_jsonl(args.synthetic_specs) if args.synthetic_specs and args.synthetic_specs.is_file() else None
    manifest = build_superopt_dataset(
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        branches=args.branches,
        base_ref=args.base_ref,
        docs_jsonl=args.docs_jsonl,
        synthetic_specs=specs,
        provider=args.provider,
        model=args.model,
        workers=args.workers,
        eval_modules=args.eval_modules,
        eval_fraction=args.eval_fraction,
        ngram_size=args.ngram_size,
        max_ngram_overlap=args.max_ngram_overlap,
        max_commits_per_branch=args.max_commits_per_branch,
        dataset_repo=args.dataset_repo,
        strict_overlap=not args.allow_overlap,
        gate_mode=args.decision_gate,
        decision_model=args.decision_model,
        min_signal_density=args.min_signal_density,
    )
    print(json.dumps(manifest, indent=2))  # noqa: T201 - CLI output is the interface
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
