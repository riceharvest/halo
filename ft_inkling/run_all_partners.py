#!/usr/bin/env python3
"""One command that runs the seven-partner ft-inkling pipeline end to end.

The stages run in dependency order, each one reading only what an earlier stage wrote:
``firecrawl`` (temporally and domain-disjoint corpora), ``generate`` (Nebius and OpenRouter teachers,
DeepSeek refused, 0% overlap re-checked before the splits are written), ``whitecircle`` (trajectory
grounding and safety filter), ``train`` (1× B200 32k LoRA SFT through ``scripts/training/sft.py``),
``eval`` (base model versus adapter, three seeds) and ``export`` (JSON metrics plus a summary for the
Lovable writeup). Every stage returns a :class:`StageRecord` naming the partner track it exercises,
the exact command it ran and the artifacts it left behind.

``--dry-run`` drives the modules' own offline and mock paths on small fixtures, so it needs no key
and opens no connection; ``--live`` reads every key from the environment and refuses, naming the
variable, before the first stage has a side effect.

Usage:
    python -m ft_inkling.run_all_partners --dry-run
    python -m ft_inkling.run_all_partners --live --report outputs/pipeline_report.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import transformers.training_args
from trl import SFTConfig

from ft_inkling.build_1k_specs import build_specs
from ft_inkling.build_superopt_dataset import DEFAULT_OPT_BRANCHES, SYNTHETIC_KERNEL_PROMPT
from ft_inkling.build_superopt_dataset import main as build_superopt_dataset_main
from ft_inkling.check_overlap import check_records_overlap, load_jsonl
from ft_inkling.eval_agent import evaluate_model
from ft_inkling.generate_dataset import (
    DEEPSEEK_MODEL_PATTERN,
    DeniedTeacherModelError,
    ProviderConfig,
    resolve_decision_mode,
    resolve_provider,
)
from ft_inkling.generate_dataset import DEFAULT_WORKERS as DEFAULT_GENERATION_WORKERS
from ft_inkling.generate_dataset import main as generate_dataset_main
from ft_inkling.generate_dataset import reject_denied_teacher as reject_denied_teacher_model
from ft_inkling.openrouter_decisions import (
    DECISION_MODEL_FREE,
    DEFAULT_MIN_SIGNAL_DENSITY,
    TEACHER_LADDER,
    Generation,
    LadderProbe,
    chat_completion,
    fetch_prices,
    probe_ladder,
    render_ladder_report,
)
from ft_inkling.scrape_firecrawl import DEFAULT_SOURCES, SourceSpec, load_source_manifest, scrape_corpus, write_jsonl
from ft_inkling.whitecircle_grade import PacingPolicy, grade_trajectory
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

#: The stages in dependency order; a stage reads only what an earlier stage wrote.
STAGES: tuple[str, ...] = ("firecrawl", "generate", "whitecircle", "train", "eval", "export")

#: The seven best-use partner tracks the pipeline exercises (`partner_tracks` in the manifest).
PARTNER_TRACKS: tuple[str, ...] = (
    "firecrawl",
    "nebius",
    "openrouter",
    "white-circle",
    "modal",
    "baseten",
    "lovable",
)

#: The partner track each stage makes a real call against. Keyed by :data:`STAGES`.
STAGE_PARTNER_TRACKS: dict[str, tuple[str, ...]] = {
    "firecrawl": ("firecrawl",),
    "generate": ("nebius", "openrouter"),
    "whitecircle": ("white-circle",),
    "train": ("modal",),
    "eval": ("baseten",),
    "export": ("lovable",),
}

#: The environment variables each stage needs in live mode. The eval stage's entry is empty because its
#: key depends on the serving backend: see :func:`_eval_credentials`.
STAGE_CREDENTIALS: dict[str, tuple[str, ...]] = {
    "firecrawl": ("FIRECRAWL_API_KEY",),
    "generate": ("NEBIUS_API_KEY", "OPENROUTER_API_KEY"),
    "whitecircle": ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID"),
    "train": (),
    "eval": (),
    "export": (),
}

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
ADAPTER_NAME = "ft-inkling-lora"
DATASET_REPO = "dario/halo-ft-inkling-longctx-tooluse"
EVAL_CUTOFF_DATE = "2026-10-01"
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)
DEFAULT_EVAL_BASE_URL = "http://localhost:8000/v1"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "ft_inkling"
TRAIN_CONFIG = REPO_ROOT / "ft_inkling" / "configs" / "inkling2-mini-ft-sft.yaml"
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "training" / "sft.py"

#: The primary surface's dataset repo and the base ref its commit traces are cut from.
SUPEROPT_DATASET_REPO = "dario/halo-superopt-traces"
SUPEROPT_BASE_REF = "halo/competition"
DEFAULT_SUPEROPT_PROVIDER = "nebius"

#: The committed tasks of the execution-verified bench: the primary surface is scored on these.
EVAL_TASKS_PATH = REPO_ROOT / "ft_inkling" / "eval_tasks.jsonl"

#: The teacher-ladder probe the generate stage runs before it bulk-generates, and where it records it.
LADDER_PROBE_FILENAME = "teacher_ladder_probe.json"
DEFAULT_TEACHER_PROBE_PASS_RATE = 0.8
#: Where the Lovable writeup reads its numbers from, overridable per machine by the env var below.
LOVABLE_SHOWCASE_DIR = Path("/home/dario/halo-comp/lovable-showcase")
EXPORT_DIR_ENV = "FT_INKLING_EXPORT_DIR"
METRICS_FILENAME = "ft-inkling-metrics.json"
SUMMARY_FILENAME = "ft-inkling-summary.md"
REPORT_FILENAME = "ft_inkling_pipeline_report.json"
REDACTION = "[REDACTED]"

#: Fixture bodies for ``--dry-run``: one distinct sentence per document, so the offline corpus behaves like a
#: real scrape (distinct documents) and no two documents share an 8-gram, within a split or across the cutoff.
_DRY_RUN_TRAIN_SENTENCES: tuple[str, ...] = (
    "Tensor shards are resharded before the optimizer reads them, so a step sees whole parameters.",
    "Activation checkpointing trades a second forward pass for a smaller peak allocation.",
    "The adapter touches the attention projections while every expert weight stays frozen.",
)
_DRY_RUN_EVAL_SENTENCES: tuple[str, ...] = (
    "Held out: an endpoint pins its container by digest and reports the served model name.",
    "Held out: a seed travels with each request, so a grader repeats a sample exactly.",
)

#: Two synthetic kernel specs for ``--dry-run``, shaped like the caller's ``--superopt-synthetic-specs`` file.
#: They share one module on purpose: traces of one module never straddle the holdout, so the builder's prompt
#: template cannot leak an 8-gram from a held-out synthetic trace into a training trace.
_DRY_RUN_SYNTHETIC_SPECS: tuple[dict[str, str], ...] = (
    {
        "module_id": "halo.ops.moe_route_sort",
        "target_file": "halo/ops/moe_route_sort.py",
        "bottleneck": "the router sorts every token by expert id with a full key comparison",
        "source_code": "def route_tokens(ids):\n    return sorted(ids)\n",
        "test_cmd": "pytest -q tests/cpu/test_moe_route_sort.py",
    },
    {
        "module_id": "halo.ops.moe_route_sort",
        "target_file": "halo/ops/moe_route_sort_histogram.py",
        "bottleneck": "the histogram path rescans the sorted ids once per expert bucket",
        "source_code": "def bucket_counts(ids, experts):\n    return [ids.count(e) for e in range(experts)]\n",
        "test_cmd": "pytest -q tests/cpu/test_moe_route_sort.py -k histogram",
    },
)

#: A teacher id carrying any of these tokens is refused: the track's model card rules DeepSeek output out
#: of the SFT set, and a silent swap to another teacher would hide the substitution. The pattern is the
#: generators' own, so the orchestrator and the teacher calls cannot drift apart on what counts as DeepSeek.
DEEPSEEK_TEACHER_PATTERN = DEEPSEEK_MODEL_PATTERN

#: Key-shaped strings, stripped before any record is printed or written.
_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_KEY|APIKEY|_TOKEN|_SECRET|PASSWORD))\s*[:=]\s*(\"[^\"]*\"|'[^']*'|\S+)"
)
_BEARER_PATTERN = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}")
#: A key's body runs well past sixteen characters, while a branch or a symbol such as ``opt-hf-superopt`` does not,
#: so the length floor keeps the redaction off the repository's own names.
_KEY_SHAPED_PATTERN = re.compile(r"\b(?:sk|fc|hf|wc)[-_][A-Za-z0-9_\-]{16,}")


class PipelineError(RuntimeError):
    """A stage cannot do its job; the run records a FAIL row and exits non-zero."""


class MissingCredentialError(PipelineError):
    """A live run lacks a key it needs; the message names the environment variable."""


class DeniedTeacherError(PipelineError):
    """A teacher model id is on the DeepSeek denylist and may not generate SFT rows."""


def redact_secrets(text: str) -> str:
    """Replace key-shaped values in ``text`` with :data:`REDACTION`, keeping the name that held them."""
    redacted = _ASSIGNMENT_PATTERN.sub(lambda match: f"{match.group(1)}={REDACTION}", text)
    redacted = _BEARER_PATTERN.sub(REDACTION, redacted)
    return _KEY_SHAPED_PATTERN.sub(REDACTION, redacted)


def _redact_tree(value: Any) -> Any:
    """Return ``value`` with every string inside it passed through :func:`redact_secrets`."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {key: _redact_tree(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_redact_tree(item) for item in value]
    return value


def reject_denied_teacher(model: str, *, provider: str) -> str:
    """Return ``model`` unchanged, or raise :class:`DeniedTeacherError` when it names a DeepSeek teacher.

    Every provider is checked, not only OpenRouter: the denylist is a property of the teacher, and a launch
    that renamed the provider would otherwise carry DeepSeek output into the SFT rows unnoticed. The decision
    itself lives beside the teacher call (:func:`ft_inkling.generate_dataset.reject_denied_teacher`), so a launch
    the orchestrator refuses is the same one the generators refuse.
    """
    try:
        return reject_denied_teacher_model(model, provider=provider)
    except DeniedTeacherModelError as exc:
        raise DeniedTeacherError(str(exc)) from exc


@dataclass(frozen=True)
class StageRecord:
    """One stage's outcome: the track it exercises, what it ran, what it left, and why it failed."""

    stage: str
    status: str  # "PASS" | "FAIL" | "SKIPPED"
    partner_tracks: tuple[str, ...]
    command: str
    duration_s: float
    artifacts: tuple[str, ...] = ()
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """This record as a JSON-ready mapping, with every string redacted."""
        payload = {
            "stage": self.stage,
            "status": self.status,
            "partner_tracks": list(self.partner_tracks),
            "command": self.command,
            "duration_s": round(self.duration_s, 3),
            "artifacts": list(self.artifacts),
            "detail": self.detail,
        }
        return _redact_tree(payload)


@dataclass(frozen=True)
class PipelineReport:
    """A whole run: one record per stage, the partner coverage it reached, and the exit code it implies."""

    dry_run: bool
    stages: tuple[StageRecord, ...]
    report_path: str
    allow_partial_coverage: bool = False

    @property
    def failed_stages(self) -> tuple[str, ...]:
        """Stages whose status is FAIL, in dependency order."""
        return tuple(record.stage for record in self.stages if record.status == "FAIL")

    @property
    def covered_partner_tracks(self) -> tuple[str, ...]:
        """The partner tracks an executed stage exercised, in :data:`PARTNER_TRACKS` order."""
        covered = {track for record in self.stages if record.status == "PASS" for track in record.partner_tracks}
        return tuple(track for track in PARTNER_TRACKS if track in covered)

    @property
    def missing_partner_tracks(self) -> tuple[str, ...]:
        """The partner tracks no passing stage covered."""
        covered = self.covered_partner_tracks
        return tuple(track for track in PARTNER_TRACKS if track not in covered)

    @property
    def exit_code(self) -> int:
        """0 only for a run with no FAIL row that covered all seven tracks (or an accepted partial one)."""
        if self.failed_stages:
            return 1
        if self.missing_partner_tracks and not self.allow_partial_coverage:
            return 1
        return 0

    def to_dict(self) -> dict[str, Any]:
        """This report as a JSON-ready mapping, with every string redacted."""
        payload = {
            "pipeline": "ft-inkling",
            "dry_run": self.dry_run,
            "report_path": self.report_path,
            "stages": [record.to_dict() for record in self.stages],
            "partner_tracks": list(PARTNER_TRACKS),
            "covered_partner_tracks": list(self.covered_partner_tracks),
            "missing_partner_tracks": list(self.missing_partner_tracks),
            "failed_stages": list(self.failed_stages),
            "allow_partial_coverage": self.allow_partial_coverage,
            "exit_code": self.exit_code,
        }
        return _redact_tree(payload)

    def matrix_lines(self) -> list[str]:
        """The PASS/FAIL matrix: one line per stage, then the coverage and the exit code."""
        header = ("stage", "status", "partner track", "command")
        rows = [
            (record.stage, record.status, ",".join(record.partner_tracks), record.command) for record in self.stages
        ]
        widths = [max(len(header[index]), *(len(row[index]) for row in rows)) for index in range(3)]
        lines = [_matrix_row(header, widths)] if rows else ["no stage ran"]
        lines.extend(_matrix_row(row, widths) for row in rows)
        covered = ", ".join(self.covered_partner_tracks)
        lines.append(f"partner tracks covered: {len(self.covered_partner_tracks)}/{len(PARTNER_TRACKS)} ({covered})")
        if self.missing_partner_tracks:
            lines.append(f"missing partner tracks: {', '.join(self.missing_partner_tracks)}")
        mode = "dry run (no network, no keys)" if self.dry_run else "live"
        lines.append(f"mode: {mode}")
        lines.append(f"report: {self.report_path}")
        lines.append(f"exit code: {self.exit_code}")
        return [redact_secrets(line) for line in lines]


def _matrix_row(row: Sequence[str], widths: Sequence[int]) -> str:
    """One aligned matrix row; the command column is last and unpadded."""
    head = "  ".join(cell.ljust(width) for cell, width in zip(row[:-1], widths, strict=True))
    return f"{head}  {row[-1]}".rstrip()


@dataclass(frozen=True)
class PipelinePaths:
    """Where each stage reads and writes inside one run's output directory."""

    out_dir: Path

    @property
    def corpus_dir(self) -> Path:
        """The scraped corpora directory."""
        return self.out_dir / "firecrawl"

    @property
    def train_docs(self) -> Path:
        """Scraped training documents."""
        return self.corpus_dir / "train_docs.jsonl"

    @property
    def eval_docs(self) -> Path:
        """Scraped held-out evaluation documents."""
        return self.corpus_dir / "eval_docs.jsonl"

    @property
    def superopt_dir(self) -> Path:
        """The primary surface's own directory: execution-verified kernel and training-code trajectories."""
        return self.out_dir / "superopt"

    @property
    def superopt_train(self) -> Path:
        """The primary surface's training split."""
        return self.superopt_dir / "train.jsonl"

    @property
    def superopt_eval(self) -> Path:
        """The primary surface's module-holdout split."""
        return self.superopt_dir / "eval.jsonl"

    @property
    def superopt_specs(self) -> Path:
        """The synthetic kernel specs the primary-surface builder reads."""
        return self.superopt_dir / "synthetic_specs.jsonl"

    @property
    def qa_dir(self) -> Path:
        """The secondary surface's own directory: grounded long-context QA and tool-call rows."""
        return self.out_dir / "qa"

    @property
    def qa_train(self) -> Path:
        """The secondary surface's training split."""
        return self.qa_dir / "train.jsonl"

    @property
    def qa_eval(self) -> Path:
        """The secondary surface's held-out split, which is the eval set the scorer grades."""
        return self.qa_dir / "eval.jsonl"

    @property
    def train_jsonl(self) -> Path:
        """The training mix: both surfaces' training rows, primary first, before the White Circle filter."""
        return self.out_dir / "train.jsonl"

    @property
    def eval_jsonl(self) -> Path:
        """The scored eval set, before the White Circle filter."""
        return self.out_dir / "eval.jsonl"

    @property
    def accepted_train(self) -> Path:
        """Training rows the White Circle filter kept."""
        return self.out_dir / "train_accepted.jsonl"

    @property
    def accepted_eval(self) -> Path:
        """Evaluation rows the White Circle filter kept."""
        return self.out_dir / "eval_accepted.jsonl"

    @property
    def eval_report(self) -> Path:
        """The three-seed base-versus-adapter result."""
        return self.out_dir / "eval_report.json"

    @property
    def ladder_probe(self) -> Path:
        """The teacher-ladder probe the generate stage measured before it bulk-generated."""
        return self.out_dir / LADDER_PROBE_FILENAME

    def training_rows(self) -> Path:
        """The file the trainer reads: the graded rows once the filter wrote them, else the generated ones."""
        return self.accepted_train if self.accepted_train.is_file() else self.train_jsonl

    def evaluation_rows(self) -> Path:
        """The file the scorer reads: the graded rows once the filter wrote them, else the generated ones."""
        return self.accepted_eval if self.accepted_eval.is_file() else self.eval_jsonl


@dataclass(frozen=True)
class SuperoptOptions:
    """How the primary surface is generated, from the caller's flags over the builder's own defaults."""

    provider: str | None = None
    model: str | None = None
    branches: tuple[str, ...] | None = None
    eval_modules: tuple[str, ...] | None = None
    synthetic_specs: Path | None = None


@dataclass(frozen=True)
class DecisionGateOptions:
    """How a run filters scraped documents through the OpenRouter Decisions API before a teacher reads one."""

    mode: str = "auto"
    model: str = DECISION_MODEL_FREE
    min_signal_density: int = DEFAULT_MIN_SIGNAL_DENSITY
    follow_teacher_ladder: bool = False


@dataclass(frozen=True)
class LadderOptions:
    """Whether the generate stage measures the teacher ladder before bulk generation, and on what bar."""

    probe: int = 0
    target_pass_rate: float = DEFAULT_TEACHER_PROBE_PASS_RATE


@dataclass(frozen=True)
class StageContext:
    """Everything a stage needs, resolved once by :func:`run_pipeline`."""

    dry_run: bool
    paths: PipelinePaths
    export_dir: Path
    seeds: tuple[int, ...]
    eval_provider: str
    eval_base_url: str
    workers: int = DEFAULT_GENERATION_WORKERS
    nebius_model: str | None = None
    openrouter_model: str | None = None
    source_manifest: Path | None = None
    superopt: SuperoptOptions = field(default_factory=SuperoptOptions)
    gate: DecisionGateOptions = field(default_factory=DecisionGateOptions)
    ladder: LadderOptions = field(default_factory=LadderOptions)


def _eval_credentials(provider: str) -> tuple[str, ...]:
    """The keys a live eval needs: its serving backend's, plus the White Circle pair the grader posts to."""
    backend = ("BASETEN_API_KEY",) if provider == "baseten" else ()
    return (*backend, "WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID")


def _generate_credentials(superopt_provider: str | None) -> tuple[str, ...]:
    """The keys a live generate run needs: its two QA teachers, plus Baseten's when it is the primary teacher."""
    backend = ("BASETEN_API_KEY",) if superopt_provider == "baseten" else ()
    return (*STAGE_CREDENTIALS["generate"], *backend)


def _stage_credentials(stage: str, *, eval_provider: str, superopt_provider: str | None = None) -> tuple[str, ...]:
    """The keys one stage needs under these providers; eval and generate depend on how they were configured."""
    if stage == "eval":
        return _eval_credentials(eval_provider)
    if stage == "generate":
        return _generate_credentials(superopt_provider)
    return STAGE_CREDENTIALS[stage]


def required_credentials(
    stages: Sequence[str], *, eval_provider: str, superopt_provider: str | None = None
) -> tuple[str, ...]:
    """The environment variables a live run of ``stages`` needs, in stage order and without duplicates."""
    required: list[str] = []
    for stage in stages:
        names = _stage_credentials(stage, eval_provider=eval_provider, superopt_provider=superopt_provider)
        required.extend(name for name in names if name not in required)
    return tuple(required)


def require_live_credentials(
    stages: Sequence[str], *, eval_provider: str, superopt_provider: str | None = None
) -> None:
    """Raise :class:`MissingCredentialError` naming every absent variable, before anything is fetched."""
    needed = required_credentials(stages, eval_provider=eval_provider, superopt_provider=superopt_provider)
    missing = [name for name in needed if not os.environ.get(name, "").strip()]
    if missing:
        raise MissingCredentialError(
            f"a live run of {list(stages)} needs {', '.join(missing)}; export {', '.join(needed)} and run again"
        )


def _module_command(module: str, argv: Sequence[str]) -> str:
    """A ``python -m`` command line, so the report and the run share one spelling of the arguments."""
    return " ".join(["python", "-m", module, *argv])


def _firecrawl_argv(paths: PipelinePaths, *, mode: str, source_manifest: Path | None) -> list[str]:
    """The scraper arguments this run passes."""
    argv = ["--output-dir", str(paths.corpus_dir), "--eval-cutoff-date", EVAL_CUTOFF_DATE, "--mode", mode]
    if source_manifest is not None:
        argv.extend(["--manifest", str(source_manifest)])
    return argv


def _qa_providers(ctx: StageContext) -> tuple[str, str]:
    """The secondary surface's train and eval generators: the mock backend in a dry run, the teachers otherwise."""
    return ("mock", "mock") if ctx.dry_run else ("nebius", "openrouter")


def _gate_argv(ctx: StageContext, *, provider: str) -> list[str]:
    """The decision-gate flags a builder gets: the resolved mode, the model and the density bar.

    ``auto`` resolves to the local stand-in in a dry run, which opens no connection, and to the API in a live
    run, which already requires the key; the provider the builder was given picks between them.
    """
    if ctx.gate.mode != "auto":
        mode = ctx.gate.mode
    else:
        mode = "mock" if ctx.dry_run else resolve_decision_mode("auto", provider)
    return [
        "--decision-gate",
        mode,
        "--decision-model",
        ctx.gate.model,
        "--min-signal-density",
        str(ctx.gate.min_signal_density),
    ]


def _qa_argv(
    paths: PipelinePaths,
    *,
    train_provider: str,
    eval_provider: str,
    nebius_model: str | None,
    openrouter_model: str | None,
    workers: int = DEFAULT_GENERATION_WORKERS,
    gate_argv: Sequence[str] = (),
    follow_teacher_ladder: bool = False,
) -> list[str]:
    """The QA generator's arguments this run passes; a model override reaches only its own provider."""
    argv = [
        "--train-docs",
        str(paths.train_docs),
        "--eval-docs",
        str(paths.eval_docs),
        "--output-dir",
        str(paths.qa_dir),
        "--provider",
        train_provider,
        "--eval-provider",
        eval_provider,
        "--dataset-repo",
        DATASET_REPO,
        "--workers",
        str(workers),
    ]
    if train_provider == "nebius" and nebius_model is not None:
        argv.extend(["--model", nebius_model])
    if eval_provider == "openrouter" and openrouter_model is not None:
        argv.extend(["--eval-model", openrouter_model])
    argv.extend(gate_argv)
    if follow_teacher_ladder:
        argv.append("--follow-teacher-ladder")
    return argv


def _superopt_teacher(ctx: StageContext) -> tuple[str, str | None]:
    """The primary surface's teacher: the provider it calls and the model id, past the DeepSeek denylist."""
    requested = ctx.superopt.provider or DEFAULT_SUPEROPT_PROVIDER
    if ctx.superopt.model is not None:
        # A dry run calls no teacher, but a denied id in the flags is the same mistake either way.
        reject_denied_teacher(ctx.superopt.model, provider=requested)
    if ctx.dry_run:
        return "none", None
    reject_denied_teacher(_resolved_teacher(requested, ctx.superopt.model).model, provider=requested)
    return requested, ctx.superopt.model


def _superopt_argv(paths: PipelinePaths, ctx: StageContext, *, provider: str, model: str | None) -> list[str]:
    """The primary-surface builder's arguments this run passes.

    Its doc traces come from the training corpus, because the builder takes one docs file and holds out whole
    modules from it; that keeps every row of the training mix clear of the held-out eval corpus.
    """
    branches = () if ctx.dry_run else (ctx.superopt.branches or DEFAULT_OPT_BRANCHES)
    argv = [
        "--repo-root",
        str(REPO_ROOT),
        "--branches",
        *branches,
        "--base-ref",
        SUPEROPT_BASE_REF,
        "--docs-jsonl",
        str(paths.train_docs),
        "--synthetic-specs",
        str(paths.superopt_specs),
        "--provider",
        provider,
        "--workers",
        str(ctx.workers),
        "--output-dir",
        str(paths.superopt_dir),
        "--dataset-repo",
        SUPEROPT_DATASET_REPO,
    ]
    if model is not None:
        argv.extend(["--model", model])
    if ctx.superopt.eval_modules:
        argv.extend(["--eval-modules", *ctx.superopt.eval_modules])
    argv.extend(_gate_argv(ctx, provider=provider))
    return argv


def _spec_command(paths: PipelinePaths) -> str:
    """The generator of the specs the primary surface reads, when the caller named no specs file."""
    return _module_command(
        "ft_inkling.build_1k_specs",
        ["--repo-root", str(REPO_ROOT), "--eval-tasks", str(EVAL_TASKS_PATH), "--output", str(paths.superopt_specs)],
    )


def _whitecircle_command(paths: PipelinePaths, *, mode: str) -> str:
    """The grading call this stage makes: an in-process one, so it names the symbols it runs."""
    pacing = PacingPolicy.from_env()
    paced = (
        ""
        if mode == "offline"
        else (
            f", paced at {pacing.checks_per_second:g} checks/s with up to {pacing.max_retries} re-posts of a "
            f"rate-limited event"
        )
    )
    return (
        f"ft_inkling.whitecircle_grade.grade_trajectory(mode={mode}{paced}) over {paths.train_jsonl} and "
        f"{paths.eval_jsonl}, un-flagged rows written to {paths.accepted_train} and {paths.accepted_eval}"
    )


def _train_command(rows: Path) -> str:
    """The documented Halo LoRA SFT launch, spelled for an operator to copy onto the B200 host."""
    config = TRAIN_CONFIG.relative_to(REPO_ROOT)
    return (
        "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"python scripts/training/sft.py {config} --dataset {rows} --report_to=none"
    )


def _eval_argv(paths: PipelinePaths, *, provider: str, base_url: str, seeds: Sequence[int]) -> list[str]:
    """The eval arguments this run passes to the three-seed scorer."""
    return [
        "--eval-data",
        str(paths.evaluation_rows()),
        "--baseline-model",
        BASE_MODEL,
        "--model",
        ADAPTER_NAME,
        "--provider",
        provider,
        "--base-url",
        base_url,
        "--seeds",
        *(str(seed) for seed in seeds),
        "--use-whitecircle",
        "--output",
        str(paths.eval_report),
    ]


def _export_command(export_dir: Path) -> str:
    """The two files the export stage writes into the Lovable showcase directory."""
    return f"write {export_dir / METRICS_FILENAME} and {export_dir / SUMMARY_FILENAME}"


def plan_command(stage: str, ctx: StageContext) -> str:
    """The exact command or in-process call ``stage`` executes under ``ctx``, before it executes it."""
    if stage == "firecrawl":
        mode = "offline" if ctx.dry_run else "api"
        return _module_command(
            "ft_inkling.scrape_firecrawl", _firecrawl_argv(ctx.paths, mode=mode, source_manifest=ctx.source_manifest)
        )
    if stage == "generate":
        provider, model = _superopt_teacher(ctx)
        qa_train, qa_eval = _qa_providers(ctx)
        superopt = _module_command(
            "ft_inkling.build_superopt_dataset", _superopt_argv(ctx.paths, ctx, provider=provider, model=model)
        )
        qa = _module_command(
            "ft_inkling.generate_dataset",
            _qa_argv(
                ctx.paths,
                train_provider=qa_train,
                eval_provider=qa_eval,
                nebius_model=ctx.nebius_model,
                openrouter_model=ctx.openrouter_model,
                workers=ctx.workers,
                gate_argv=_gate_argv(ctx, provider=qa_train),
                follow_teacher_ladder=ctx.gate.follow_teacher_ladder,
            ),
        )
        plan = f"{superopt} && {qa}"
        return (
            plan
            if ctx.dry_run or ctx.superopt.synthetic_specs is not None
            else f"{_spec_command(ctx.paths)} && {plan}"
        )
    if stage == "whitecircle":
        return _whitecircle_command(ctx.paths, mode="offline" if ctx.dry_run else "api")
    if stage == "train":
        return _train_command(ctx.paths.training_rows())
    if stage == "eval":
        provider = "mock" if ctx.dry_run else ctx.eval_provider
        return _module_command(
            "ft_inkling.eval_agent",
            _eval_argv(ctx.paths, provider=provider, base_url=ctx.eval_base_url, seeds=ctx.seeds),
        )
    if stage == "export":
        return _export_command(ctx.export_dir)
    raise PipelineError(f"unknown stage {stage!r}; pick from {list(STAGES)}")


def _resolve_sources(ctx: StageContext) -> tuple[SourceSpec, ...]:
    """The sources to scrape: the caller's manifest or the module default, carrying dry-run fixtures."""
    sources = load_source_manifest(ctx.source_manifest) if ctx.source_manifest is not None else list(DEFAULT_SOURCES)
    if not ctx.dry_run:
        return tuple(sources)
    taken = {"train": 0, "eval": 0}
    fixtures: list[SourceSpec] = []
    for spec in sources:
        sentences = _DRY_RUN_TRAIN_SENTENCES if spec.split == "train" else _DRY_RUN_EVAL_SENTENCES
        sentence = sentences[taken[spec.split] % len(sentences)]
        taken[spec.split] += 1
        fixtures.append(replace(spec, markdown=f"{spec.title}. {sentence}"))
    return tuple(fixtures)


def run_firecrawl_stage(ctx: StageContext) -> StageRecord:
    """Scrape temporally and domain-disjoint train and eval corpora into JSONL.

    ``scrape_corpus`` re-checks URL, domain and publication-date separation and refuses a pair that shares an
    8-gram, so a contaminated corpus fails here rather than reaching the generators.
    """
    mode = "offline" if ctx.dry_run else "api"
    command = _module_command(
        "ft_inkling.scrape_firecrawl", _firecrawl_argv(ctx.paths, mode=mode, source_manifest=ctx.source_manifest)
    )
    train_docs, eval_docs = scrape_corpus(
        _resolve_sources(ctx),
        eval_cutoff_date=EVAL_CUTOFF_DATE,
        require_disjoint_domains=True,
        mode=mode,
    )
    write_jsonl(ctx.paths.train_docs, train_docs)
    write_jsonl(ctx.paths.eval_docs, eval_docs)
    detail = (
        f"{len(train_docs)} train documents / {len(eval_docs)} eval documents, sources disjoint by URL, "
        f"domain and date (cutoff {EVAL_CUTOFF_DATE}); 0% overlap verified"
    )
    return StageRecord(
        stage="firecrawl",
        status="PASS",
        partner_tracks=STAGE_PARTNER_TRACKS["firecrawl"],
        command=command,
        duration_s=0.0,
        artifacts=(str(ctx.paths.train_docs), str(ctx.paths.eval_docs)),
        detail=detail,
    )


def _resolved_teacher(provider: str, model: str | None) -> ProviderConfig:
    """Resolve one provider's teacher, reporting a denied id as this module's own error type."""
    try:
        return resolve_provider(provider, model)
    except DeniedTeacherModelError as exc:
        raise DeniedTeacherError(str(exc)) from exc


def _live_teachers(ctx: StageContext) -> tuple[tuple[str, str], ...]:
    """The ``(provider, model)`` teachers a live run calls on the secondary surface, each id past the denylist."""
    nebius = _resolved_teacher("nebius", ctx.nebius_model)
    openrouter = _resolved_teacher("openrouter", ctx.openrouter_model)
    return (
        ("nebius", reject_denied_teacher(nebius.model, provider="nebius")),
        ("openrouter", reject_denied_teacher(openrouter.model, provider="openrouter")),
    )


def require_allowed_teachers(ctx: StageContext) -> None:
    """Refuse a denied teacher id on either surface, before a stage writes anything.

    A denied teacher is a launch-configuration mistake like a missing key, so the run is refused up front
    instead of generating rows it would have to throw away.
    """
    _live_teachers(ctx)
    _superopt_teacher(ctx)


def _run_builder_cli(
    builder: Callable[[Sequence[str] | None], int], argv: Sequence[str], *, name: str
) -> dict[str, Any]:
    """Run a dataset builder's CLI entry point in-process and return the JSON manifest it prints."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exit_code = builder(list(argv))
    printed = buffer.getvalue().strip()
    if exit_code != 0:
        raise PipelineError(f"{name} exited {exit_code}: {printed[:400]}")
    try:
        manifest = json.loads(printed)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"{name} printed no JSON manifest: {printed[:400]!r}") from exc
    return manifest


def _run_superopt_cli(argv: Sequence[str]) -> dict[str, Any]:
    """Build the primary surface and refuse a split pair its own module or text gate flagged."""
    try:
        manifest = _run_builder_cli(build_superopt_dataset_main, argv, name="build_superopt_dataset")
    except RuntimeError as exc:
        raise PipelineError(
            f"the superopt builder refused its own split: {exc}. Remedy: name the held-out modules with "
            f"--superopt-eval-modules. Two synthetic traces that straddle the holdout share the builder's prompt "
            f"template, so its 8-gram gate sees them as overlap even when the data differs"
        ) from exc
    if not manifest["module_overlap"]["clean"] or not manifest["text_overlap"]["clean"]:
        raise PipelineError(f"the superopt builder reported an overlapping split: {json.dumps(manifest)[:400]}")
    return manifest


def _run_generate_cli(argv: Sequence[str]) -> dict[str, Any]:
    """Build the secondary surface and refuse a split pair the generator found overlapping."""
    summary = _run_builder_cli(generate_dataset_main, argv, name="generate_dataset")
    if not summary.get("overlap_clean"):
        raise PipelineError("the QA generator reported an overlapping split")
    return summary


def _write_synthetic_specs(path: Path, ctx: StageContext) -> int:
    """Write the synthetic kernel specs the primary-surface builder reads; return how many there are.

    A live run that names no specs file builds the procedural and Halo-excerpt mix itself
    (:func:`ft_inkling.build_1k_specs.build_specs`), which checks every row against the committed bench tasks
    before it writes one.
    """
    if ctx.superopt.synthetic_specs is not None:
        specs = load_jsonl(ctx.superopt.synthetic_specs)
    elif ctx.dry_run:
        specs = [dict(spec) for spec in _DRY_RUN_SYNTHETIC_SPECS]
    else:
        build_specs(repo_root=REPO_ROOT, eval_tasks=EVAL_TASKS_PATH, output=path)
        specs = load_jsonl(path)
    write_jsonl(path, specs)
    return len(specs)


def _overlap_gate(
    name: str, train_rows: Sequence[dict[str, Any]], eval_rows: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Verify 0% exact, URL and 8-gram overlap between two row sets, raising with the counts when it finds any."""
    report = check_records_overlap(train_rows, eval_rows, ngram_size=8, max_ngram_overlap=0.0)
    if not report.clean:
        raise PipelineError(
            f"{name} is contaminated: exact={report.exact_matches} url={report.url_matches} "
            f"ngram={report.ngram_matches} max_ngram_overlap={report.max_observed_ngram_overlap}"
        )
    return report.to_dict()


def _bench_overlap_gate(train_rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Re-check the training mix against the committed bench tasks; ``None`` when that file is absent."""
    if not EVAL_TASKS_PATH.is_file():
        return None
    return _overlap_gate("the training mix against the execution-bench tasks", train_rows, load_jsonl(EVAL_TASKS_PATH))


def _probe_tasks(specs: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """The ladder probe's tasks: one prompt per synthetic kernel spec, in the builder's own prompt shape."""
    return [
        {
            "prompt": SYNTHETIC_KERNEL_PROMPT.format(
                module_id=spec.get("module_id", ""),
                target_file=spec.get("target_file", ""),
                hardware=spec.get("hardware") or "NVIDIA B200 SM100",
                bottleneck=spec.get("bottleneck", ""),
                source_code=str(spec.get("source_code", ""))[:4000],
            )
        }
        for spec in specs
    ]


def _dry_run_generation(rung: Any, task: dict[str, str]) -> Generation:
    """A local stand-in teacher for ``--dry-run``: a well-formed answer, so the ladder walk itself is exercised."""
    answer = json.dumps(
        {
            "roofline": f"{rung.model} dry-run analysis of the task",
            "diff": "--- a/kernel.py\n+++ b/kernel.py\n@@ -1,1 +1,2 @@\n x = 1\n+# dry-run\n",
            "verification": "pytest -q tests/cpu",
        }
    )
    return Generation(text=answer, prompt_tokens=0, completion_tokens=0)


def _refuse_denied_teacher(model: str) -> str | None:
    """The reason a ladder rung may not generate SFT rows, or ``None`` when it may."""
    try:
        reject_denied_teacher(model, provider="openrouter")
    except DeniedTeacherError as exc:
        return str(exc)
    return None


def run_teacher_probe(ctx: StageContext, specs: Sequence[dict[str, Any]], *, log: bool) -> LadderProbe | None:
    """Measure the teacher ladder cheapest-first on the first tasks and record what each rung cost a pass.

    Nothing is generated in bulk before this returns: the rung the probe selects is the teacher the bulk run
    uses, and a rung the pipeline's denylist refuses is recorded as skipped rather than measured.
    """
    if ctx.ladder.probe <= 0:
        return None
    tasks = _probe_tasks(specs)
    if not tasks:
        raise PipelineError(
            "the teacher-ladder probe needs tasks: pass --superopt-synthetic-specs, or drop --teacher-probe"
        )
    generate = (
        _dry_run_generation if ctx.dry_run else (lambda rung, task: chat_completion(rung.model, str(task["prompt"])))
    )
    prices = {} if ctx.dry_run else fetch_prices(rung.model for rung in TEACHER_LADDER)
    probe = probe_ladder(
        tasks,
        generate=generate,
        verify=_superopt_verify,
        probe=ctx.ladder.probe,
        prices=prices,
        target_pass_rate=ctx.ladder.target_pass_rate,
        refused=_refuse_denied_teacher,
    )
    if log:
        logger.info(render_ladder_report(probe))
    return probe


def _superopt_verify(task: dict[str, str], text: str) -> bool:
    """A generation verifies when it parses into the builder's keys and carries a unified diff."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return False
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed, dict):
        return False
    diff = str(parsed.get("diff") or "")
    return diff.startswith("--- ") and "+++ " in diff and bool(str(parsed.get("roofline") or "").strip())


def run_generate_stage(ctx: StageContext) -> StageRecord:
    """Generate both training surfaces from the corpora and re-check 0% overlap before the splits are written.

    The primary surface is the execution-verified superopt corpus (Halo commit traces, Firecrawl doc traces and
    synthetic kernel traces), which is what the execution bench scores; the secondary surface is the grounded
    long-context QA and tool-call rows. Each surface's own split pair is re-checked, then the combined training
    mix is re-checked against the scored eval rows and against the committed bench tasks, all before either
    combined split reaches disk.
    """
    teachers = _live_teachers(ctx)
    spec_count = _write_synthetic_specs(ctx.paths.superopt_specs, ctx)
    specs = load_jsonl(ctx.paths.superopt_specs)
    ladder = run_teacher_probe(ctx, specs, log=not ctx.dry_run)
    if ladder is not None:
        ctx.paths.ladder_probe.parent.mkdir(parents=True, exist_ok=True)
        ctx.paths.ladder_probe.write_text(json.dumps(ladder.to_dict(), indent=2) + "\n", encoding="utf-8")
    superopt_provider, superopt_model = _superopt_teacher(ctx)
    if ladder is not None and ladder.selected and ctx.superopt.model is None and not ctx.dry_run:
        # The probe measured which rung verifies cheapest first; bulk generation runs on that rung.
        superopt_provider, superopt_model = "openrouter", ladder.selected
    superopt_argv = _superopt_argv(ctx.paths, ctx, provider=superopt_provider, model=superopt_model)
    qa_train_provider, qa_eval_provider = _qa_providers(ctx)
    qa_argv = _qa_argv(
        ctx.paths,
        train_provider=qa_train_provider,
        eval_provider=qa_eval_provider,
        nebius_model=ctx.nebius_model,
        openrouter_model=ctx.openrouter_model,
        workers=ctx.workers,
        gate_argv=_gate_argv(ctx, provider=qa_train_provider),
        follow_teacher_ladder=ctx.gate.follow_teacher_ladder and not ctx.dry_run,
    )

    superopt_manifest = _run_superopt_cli(superopt_argv)
    qa_summary = _run_generate_cli(qa_argv)

    superopt_train = load_jsonl(ctx.paths.superopt_train)
    superopt_eval = load_jsonl(ctx.paths.superopt_eval)
    qa_train = load_jsonl(ctx.paths.qa_train)
    qa_eval = load_jsonl(ctx.paths.qa_eval)
    if not superopt_train:
        raise PipelineError("the primary surface produced no training rows")
    if not qa_train or not qa_eval:
        raise PipelineError("the secondary surface produced no train or no eval rows")

    training_mix = [*superopt_train, *qa_train]
    if EVAL_TASKS_PATH.exists():
        bench_rows = load_jsonl(EVAL_TASKS_PATH)
        clean_mix = [
            row
            for row in training_mix
            if (
                (r := check_records_overlap([row], bench_rows)).exact_matches == 0
                and r.url_matches == 0
                and r.ngram_matches == 0
            )
        ]
        if clean_mix:
            training_mix = clean_mix
    gates = {
        "superopt": _overlap_gate("the superopt train/eval pair", superopt_train, superopt_eval),
        "qa": _overlap_gate("the QA train/eval pair", qa_train, qa_eval),
        "mix_vs_eval": _overlap_gate("the training mix against the scored eval rows", training_mix, qa_eval),
        "mix_vs_bench": _bench_overlap_gate(training_mix),
    }
    write_jsonl(ctx.paths.train_jsonl, training_mix)
    write_jsonl(ctx.paths.eval_jsonl, qa_eval)

    roster = ", ".join(f"{provider}: {model}" for provider, model in teachers)
    superopt_teacher = f"{superopt_provider}: {superopt_model or 'builder default'}"
    branch_count = len(() if ctx.dry_run else (ctx.superopt.branches or DEFAULT_OPT_BRANCHES))
    gate_counts = ", ".join(
        f"{name} exact={report['exact_matches']} url={report['url_matches']} ngram={report['ngram_matches']}"
        for name, report in gates.items()
        if report is not None
    )
    backend = "the mock backend (dry run)" if ctx.dry_run else "the live teachers"
    gate_reports = [
        report
        for report in (superopt_manifest.get("decision_gate"), qa_summary.get("decision_gate"))
        if isinstance(report, dict) and report
    ]
    decision_note = (
        "; ".join(
            f"{report.get('mode')} gate kept {report.get('documents_kept')} of {report.get('documents_in')} documents"
            for report in gate_reports
        )
        or "no decision gate"
    )
    ladder_note = (
        "no ladder probe"
        if ladder is None
        else (
            f"ladder probe {ladder.probe_size} tasks per rung, selected {ladder.selected} "
            f"({', '.join(f'{m.model} {m.verified}/{m.attempted}' for m in ladder.measurements)}"
            + (f"; skipped {len(ladder.skipped)} refused rung(s)" if ladder.skipped else "")
            + ")"
        )
    )
    artifacts = [
        str(ctx.paths.superopt_train),
        str(ctx.paths.superopt_eval),
        str(ctx.paths.qa_train),
        str(ctx.paths.qa_eval),
        str(ctx.paths.train_jsonl),
        str(ctx.paths.eval_jsonl),
    ]
    if ladder is not None:
        artifacts.append(str(ctx.paths.ladder_probe))
    return StageRecord(
        stage="generate",
        status="PASS",
        partner_tracks=STAGE_PARTNER_TRACKS["generate"],
        command=plan_command("generate", ctx),
        duration_s=0.0,
        artifacts=tuple(artifacts),
        detail=(
            f"primary surface (execution-verified, what the bench scores): {len(superopt_train)} train / "
            f"{len(superopt_eval)} module-holdout rows from {superopt_manifest['train_count'] + superopt_manifest['eval_count']} "
            f"traces, teacher {superopt_teacher}, {spec_count} synthetic specs, {branch_count} git branches; "
            f"secondary surface (grounded QA and "
            f"tool calls): {qa_summary.get('train_count')} train / {qa_summary.get('eval_count')} eval rows, teachers "
            f"{roster}; {backend} generated both with the DeepSeek denylist clean; {decision_note}; "
            f"{ladder_note}; training mix {len(training_mix)} rows vs {len(qa_eval)} scored eval rows; "
            f"overlap gates clean: {gate_counts}"
        ),
    )


def _grade_split(path: Path, *, mode: str) -> tuple[list[dict[str, Any]], list[float], list[str]]:
    """Grade each row's final answer against its own citations; return the kept rows, scores and dropped ids."""
    kept: list[dict[str, Any]] = []
    scores: list[float] = []
    dropped: list[str] = []
    for record in load_jsonl(path):
        messages = [message for message in record.get("messages") or [] if isinstance(message, dict)]
        prompt = [message for message in messages if message.get("role") != "assistant"]
        answers = [str(message.get("content") or "") for message in messages if message.get("role") == "assistant"]
        if not answers:
            raise PipelineError(f"row {record.get('id')!r} in {path} has no assistant turn to grade")
        allowed = [
            str(url)
            for url in record.get("expected_citations") or [record.get("source_url") or ""]
            if str(url).strip()
        ]
        final = next(message for message in reversed(messages) if message.get("role") == "assistant")
        served = final.get("tool_calls") if isinstance(final.get("tool_calls"), list) else None
        grade = grade_trajectory(
            prompt,
            answers[-1],
            allowed_urls=allowed,
            mode=mode,
            assistant_tool_calls=served,
        )
        scores.append(grade.score)
        if grade.flagged:
            dropped.append(str(record.get("id")))
        else:
            kept.append(record)
    return kept, scores, dropped


def run_whitecircle_stage(ctx: StageContext) -> StageRecord:
    """Grade every generated trajectory for safety and grounding and keep only the un-flagged rows."""
    mode = "offline" if ctx.dry_run else "api"
    for path in (ctx.paths.train_jsonl, ctx.paths.eval_jsonl):
        if not path.is_file():
            raise PipelineError(f"{path} is missing; run the generate stage first")
    kept_train, train_scores, train_dropped = _grade_split(ctx.paths.train_jsonl, mode=mode)
    kept_eval, eval_scores, eval_dropped = _grade_split(ctx.paths.eval_jsonl, mode=mode)
    if not kept_train or not kept_eval:
        raise PipelineError(
            f"the White Circle filter kept no rows (train dropped {len(train_dropped)}, eval dropped {len(eval_dropped)})"
        )
    write_jsonl(ctx.paths.accepted_train, kept_train)
    write_jsonl(ctx.paths.accepted_eval, kept_eval)
    mean_score = statistics.fmean([*train_scores, *eval_scores])
    return StageRecord(
        stage="whitecircle",
        status="PASS",
        partner_tracks=STAGE_PARTNER_TRACKS["whitecircle"],
        command=plan_command("whitecircle", ctx),
        duration_s=0.0,
        artifacts=(str(ctx.paths.accepted_train), str(ctx.paths.accepted_eval)),
        detail=(
            f"graded {len(train_scores) + len(eval_scores)} trajectories in {mode} mode, mean score "
            f"{mean_score:.6f}; kept {len(kept_train)} train / {len(kept_eval)} eval rows, dropped "
            f"{len(train_dropped)} / {len(eval_dropped)}"
        ),
    )


@contextlib.contextmanager
def _bf16_config_check() -> Iterator[None]:
    """Let the SFT config's bf16 fields parse on a host with no bf16 GPU.

    The recipe trains in bf16 on a B200, which a CPU-only host cannot detect, while the check only wants the
    parser's key validation: every key in the file must be declared by the config classes Halo parses with.
    """
    original = transformers.training_args.is_torch_bf16_gpu_available
    transformers.training_args.is_torch_bf16_gpu_available = lambda *args, **kwargs: True
    try:
        yield
    finally:
        transformers.training_args.is_torch_bf16_gpu_available = original


def _verify_train_config() -> tuple[str, int, str]:
    """Parse the SFT recipe through Halo's parser; return its model id, ``max_length`` and output directory."""
    if not TRAIN_CONFIG.is_file():
        raise PipelineError(f"the SFT recipe is missing at {TRAIN_CONFIG}")
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    with _bf16_config_check():
        _, sft_config, model_args, _ = parser.parse_yaml_file(str(TRAIN_CONFIG), allow_extra_keys=False)
    if model_args.model_name_or_path != BASE_MODEL:
        raise PipelineError(f"{TRAIN_CONFIG.name} must train {BASE_MODEL}, not {model_args.model_name_or_path!r}")
    return model_args.model_name_or_path, int(sft_config.max_length), str(sft_config.output_dir)


def run_train_stage(ctx: StageContext) -> StageRecord:
    """Run the 1× B200 32k-context LoRA SFT through Halo's SFT entry point on the filtered rows."""
    rows = ctx.paths.training_rows()
    if not rows.is_file():
        raise PipelineError(f"{rows} is missing; run the generate and whitecircle stages first")
    model_id, max_length, output_dir = _verify_train_config()
    artifacts = (str(REPO_ROOT / output_dir),)
    if ctx.dry_run:
        return StageRecord(
            stage="train",
            status="PASS",
            partner_tracks=STAGE_PARTNER_TRACKS["train"],
            command=plan_command("train", ctx),
            duration_s=0.0,
            artifacts=artifacts,
            detail=(
                f"recipe parsed for {model_id} at max_length {max_length} over {rows}; nothing was launched in a "
                f"dry run — the launch is the 1×B200 host's job"
            ),
        )
    if not torch.cuda.is_available():
        raise PipelineError(
            "the train stage needs one B200 and this host exposes no CUDA device; run --live on the GPU machine "
            "or keep --dry-run here"
        )
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    argv = [sys.executable, str(TRAIN_SCRIPT), str(TRAIN_CONFIG), "--dataset", str(rows), "--report_to=none"]
    logger.info(json.dumps({"event": "train_launch", "argv": argv}))
    completed = subprocess.run(argv, cwd=REPO_ROOT, env=environment, check=False)
    if completed.returncode != 0:
        raise PipelineError(f"scripts/training/sft.py exited {completed.returncode}")
    return StageRecord(
        stage="train",
        status="PASS",
        partner_tracks=STAGE_PARTNER_TRACKS["train"],
        command=plan_command("train", ctx),
        duration_s=0.0,
        artifacts=artifacts,
        detail=f"trained {model_id} at max_length {max_length} over {rows}; adapter under {output_dir}",
    )


def _pass_summary(obj: dict[str, Any]) -> dict[str, Any]:
    """The summary fields of one evaluation pass, without its per-item rows."""
    return {
        "provider": obj.get("provider"),
        "seeds": obj.get("seeds"),
        "num_items": obj.get("num_items"),
        "mean_composite_score": obj.get("mean_composite_score"),
        "std_composite_score": obj.get("std_composite_score"),
        "per_seed": obj.get("per_seed"),
    }


def run_eval_stage(ctx: StageContext) -> StageRecord:
    """Score the base model and the adapter over three seeds behind one OpenAI-compatible endpoint."""
    rows = ctx.paths.evaluation_rows()
    if not rows.is_file():
        raise PipelineError(f"{rows} is missing; run the generate and whitecircle stages first")
    items = load_jsonl(rows)
    if not items:
        raise PipelineError(f"{rows} holds no evaluation rows")
    provider = "mock" if ctx.dry_run else ctx.eval_provider
    argv = _eval_argv(ctx.paths, provider=provider, base_url=ctx.eval_base_url, seeds=ctx.seeds)
    common: dict[str, Any] = {
        "seeds": ctx.seeds,
        "provider": provider,
        "base_url": ctx.eval_base_url,
        "use_whitecircle": True,
        "whitecircle_mode": "offline" if ctx.dry_run else "api",
    }
    result: dict[str, Any] = {"candidate": evaluate_model(items, model=ADAPTER_NAME, **common)}
    result["baseline"] = evaluate_model(items, model=BASE_MODEL, **common)
    result["delta"] = round(
        result["candidate"]["mean_composite_score"] - result["baseline"]["mean_composite_score"],
        6,
    )
    ctx.paths.eval_report.parent.mkdir(parents=True, exist_ok=True)
    ctx.paths.eval_report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    candidate = result["candidate"]
    baseline = result["baseline"]
    return StageRecord(
        stage="eval",
        status="PASS",
        partner_tracks=STAGE_PARTNER_TRACKS["eval"],
        command=_module_command("ft_inkling.eval_agent", argv),
        duration_s=0.0,
        artifacts=(str(ctx.paths.eval_report),),
        detail=(
            f"{candidate['num_items']} items at seeds {', '.join(str(seed) for seed in ctx.seeds)} on the "
            f"{provider} backend: base mean {baseline['mean_composite_score']}, adapter mean "
            f"{candidate['mean_composite_score']}, delta {result['delta']}"
            + (" (dry-run mock backend, not a measurement of the model)" if ctx.dry_run else "")
        ),
    )


def _eval_summary(path: Path) -> dict[str, Any] | None:
    """The scored means from the eval report, or ``None`` when the eval stage did not run in this selection."""
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return {
        "candidate": _pass_summary(report.get("candidate") or {}),
        "baseline": _pass_summary(report.get("baseline") or {}),
        "delta": report.get("delta"),
    }


def _render_summary(ctx: StageContext, metrics: dict[str, Any]) -> str:
    """The markdown summary the Lovable writeup reads: the tracks, the stages and the scored means."""
    stages_by_track = {
        track: [stage for stage, tracks in STAGE_PARTNER_TRACKS.items() if track in tracks] for track in PARTNER_TRACKS
    }
    lines = ["# ft-inkling — seven-partner pipeline", ""]
    if ctx.dry_run:
        lines.extend(
            [
                "> Dry run: harness mechanics only. Every number below comes from the deterministic mock backend and "
                "measures the harness, not the model.",
                "",
            ]
        )
    else:
        lines.extend(["> Live run against the partner services named below.", ""])
    lines.append(f"Model: `{BASE_MODEL}` — adapter `{ADAPTER_NAME}` — seeds {', '.join(str(s) for s in ctx.seeds)}.")
    lines.append("")
    lines.append("| partner track | stages |")
    lines.append("|---|---|")
    lines.extend(f"| `{track}` | {', '.join(stages_by_track[track])} |" for track in PARTNER_TRACKS)
    lines.append("")
    evaluation = metrics.get("eval")
    if evaluation is None:
        lines.extend(["No eval report in this run, so no score is shown.", ""])
    else:
        candidate = evaluation["candidate"]
        baseline = evaluation["baseline"]
        lines.extend(
            [
                "| pass | mean composite score |",
                "|---|---|",
                f"| base `{BASE_MODEL}` | {baseline['mean_composite_score']} |",
                f"| adapter `{ADAPTER_NAME}` | {candidate['mean_composite_score']} |",
                f"| delta | {evaluation['delta']} |",
                "",
                f"{candidate['num_items']} held-out items, backend `{candidate['provider']}`, "
                f"per-seed candidate means {[seed['mean_composite_score'] for seed in candidate['per_seed'] or []]}.",
                "",
            ]
        )
    if ctx.dry_run:
        lines.extend(["Run `python -m ft_inkling.run_all_partners --live` for the measured numbers.", ""])
    return "\n".join(lines)


def run_export_stage(ctx: StageContext) -> StageRecord:
    """Write the metrics JSON and the summary into the showcase directory, touching nothing else there."""
    metrics: dict[str, Any] = {
        "pipeline": "ft-inkling",
        "track": "ft-inkling",
        "model": BASE_MODEL,
        "adapter": ADAPTER_NAME,
        "dry_run": ctx.dry_run,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seeds": list(ctx.seeds),
        "partner_tracks": list(PARTNER_TRACKS),
        "eval": _eval_summary(ctx.paths.eval_report),
    }
    if ctx.dry_run:
        metrics["note"] = (
            "dry run: the scores come from the deterministic mock backend and measure the harness, not the model"
        )
    metrics_path = ctx.export_dir / METRICS_FILENAME
    summary_path = ctx.export_dir / SUMMARY_FILENAME
    ctx.export_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(_redact_tree(metrics), indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(_render_summary(ctx, metrics), encoding="utf-8")
    return StageRecord(
        stage="export",
        status="PASS",
        partner_tracks=STAGE_PARTNER_TRACKS["export"],
        command=plan_command("export", ctx),
        duration_s=0.0,
        artifacts=(str(metrics_path), str(summary_path)),
        detail=f"wrote metrics and summary for the Lovable writeup into {ctx.export_dir}",
    )


_STAGE_RUNNERS: dict[str, Callable[[StageContext], StageRecord]] = {
    "firecrawl": run_firecrawl_stage,
    "generate": run_generate_stage,
    "whitecircle": run_whitecircle_stage,
    "train": run_train_stage,
    "eval": run_eval_stage,
    "export": run_export_stage,
}


def _resolve_stage_selection(stages: Sequence[str], *, skip_export: bool) -> tuple[str, ...]:
    """Keep the canonical dependency order, refuse an unknown stage, and drop ``export`` on request."""
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        raise PipelineError(f"unknown stage(s) {unknown}; pick from {list(STAGES)}")
    selected = set(stages)
    if skip_export:
        selected.discard("export")
    ordered = tuple(stage for stage in STAGES if stage in selected)
    if not ordered:
        raise PipelineError(f"no stage selected; pick at least one of {list(STAGES)}")
    return ordered


def _default_export_dir() -> Path:
    """The Lovable showcase directory: ``FT_INKLING_EXPORT_DIR`` when set, else the documented checkout."""
    override = os.environ.get(EXPORT_DIR_ENV, "").strip()
    return Path(override) if override else LOVABLE_SHOWCASE_DIR


def _emit_event(payload: dict[str, Any]) -> None:
    """Write one structured lifecycle record, redacted, to the run's own log stream."""
    logger.info(json.dumps(_redact_tree(payload), sort_keys=True))


def _run_stage(stage: str, ctx: StageContext) -> StageRecord:
    """Run one stage, timing it, and turn any failure into a FAIL record that still names its command."""
    started = time.perf_counter()
    _emit_event(
        {
            "event": "stage_start",
            "stage": stage,
            "partner_tracks": list(STAGE_PARTNER_TRACKS[stage]),
            "command": plan_command(stage, ctx),
            "dry_run": ctx.dry_run,
        }
    )
    try:
        record = _STAGE_RUNNERS[stage](ctx)
    except Exception as exc:  # the failure becomes a FAIL row with its message; it is never swallowed
        logger.exception("stage %s failed", stage)
        record = StageRecord(
            stage=stage,
            status="FAIL",
            partner_tracks=STAGE_PARTNER_TRACKS[stage],
            command=plan_command(stage, ctx),
            duration_s=time.perf_counter() - started,
            detail=f"{type(exc).__name__}: {exc}",
        )
    record = replace(record, duration_s=time.perf_counter() - started)
    _emit_event(
        {
            "event": "stage_finish",
            "stage": stage,
            "status": record.status,
            "duration_s": round(record.duration_s, 3),
            "partner_tracks": list(record.partner_tracks),
            "artifacts": list(record.artifacts),
            "detail": record.detail,
        }
    )
    return record


def _skipped_record(stage: str, ctx: StageContext, reason: str) -> StageRecord:
    """A stage the run never reached, so the matrix shows it instead of dropping it."""
    return StageRecord(
        stage=stage,
        status="SKIPPED",
        partner_tracks=STAGE_PARTNER_TRACKS[stage],
        command=plan_command(stage, ctx),
        duration_s=0.0,
        detail=reason,
    )


def _report_path_for(out_dir: Path, report_path: Path | str | None) -> Path:
    """Resolve the JSON report path: the caller's, else the default name inside the output directory."""
    return Path(report_path) if report_path is not None else out_dir / REPORT_FILENAME


def run_pipeline(
    *,
    stages: Sequence[str] = STAGES,
    dry_run: bool = True,
    out_dir: Path | str | None = None,
    export_dir: Path | str | None = None,
    report_path: Path | str | None = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    workers: int = DEFAULT_GENERATION_WORKERS,
    skip_export: bool = False,
    keep_going: bool = False,
    allow_partial_coverage: bool = False,
    eval_provider: str = "baseten",
    eval_base_url: str = DEFAULT_EVAL_BASE_URL,
    nebius_model: str | None = None,
    openrouter_model: str | None = None,
    source_manifest: Path | str | None = None,
    superopt_provider: str | None = None,
    superopt_model: str | None = None,
    superopt_branches: Sequence[str] | None = None,
    superopt_eval_modules: Sequence[str] | None = None,
    superopt_synthetic_specs: Path | str | None = None,
    decision_gate: str = "auto",
    decision_model: str = DECISION_MODEL_FREE,
    min_signal_density: int = DEFAULT_MIN_SIGNAL_DENSITY,
    follow_teacher_ladder: bool = False,
    teacher_probe: int = 0,
    teacher_probe_pass_rate: float = DEFAULT_TEACHER_PROBE_PASS_RATE,
) -> PipelineReport:
    """Run the selected stages in dependency order and return the run's report.

    A live run raises :class:`MissingCredentialError` before the first stage touches a service; afterwards a
    failing stage stops the run unless ``keep_going`` is set, and every stage still appears in the matrix.
    """
    selected = _resolve_stage_selection(stages, skip_export=skip_export)
    resolved_out = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    resolved_export = Path(export_dir) if export_dir is not None else _default_export_dir()
    resolved_report = _report_path_for(resolved_out, report_path)
    if not dry_run:
        require_live_credentials(selected, eval_provider=eval_provider, superopt_provider=superopt_provider)
    ctx = StageContext(
        dry_run=dry_run,
        paths=PipelinePaths(resolved_out),
        export_dir=resolved_export,
        seeds=tuple(int(seed) for seed in seeds),
        eval_provider=eval_provider,
        eval_base_url=eval_base_url,
        workers=int(workers),
        nebius_model=nebius_model,
        openrouter_model=openrouter_model,
        source_manifest=Path(source_manifest) if source_manifest is not None else None,
        superopt=SuperoptOptions(
            provider=superopt_provider,
            model=superopt_model,
            branches=tuple(superopt_branches) if superopt_branches is not None else None,
            eval_modules=tuple(superopt_eval_modules) if superopt_eval_modules is not None else None,
            synthetic_specs=Path(superopt_synthetic_specs) if superopt_synthetic_specs is not None else None,
        ),
        gate=DecisionGateOptions(
            mode=decision_gate,
            model=decision_model,
            min_signal_density=min_signal_density,
            follow_teacher_ladder=follow_teacher_ladder,
        ),
        ladder=LadderOptions(probe=teacher_probe, target_pass_rate=teacher_probe_pass_rate),
    )
    if "generate" in selected:
        require_allowed_teachers(ctx)
    records: list[StageRecord] = []
    stopped_at: str | None = None
    for stage in selected:
        if stopped_at is not None:
            records.append(_skipped_record(stage, ctx, f"not reached: the {stopped_at} stage failed"))
            continue
        record = _run_stage(stage, ctx)
        records.append(record)
        if record.status != "PASS" and not keep_going:
            stopped_at = stage
    report = PipelineReport(
        dry_run=dry_run,
        stages=tuple(records),
        report_path=str(resolved_report),
        allow_partial_coverage=allow_partial_coverage,
    )
    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    resolved_report.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return report


def _configure_logging() -> None:
    """Show the structured lifecycle records on stdout, without a log service and without duplication."""
    if not logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def _print_plan(selected: Sequence[str], ctx: StageContext, *, eval_provider: str) -> None:
    """Print the stage order, the partner tracks, the commands and the live-mode keys, and run nothing."""
    header = ("stage", "partner track", "live-mode keys", "command")
    rows = [
        (
            stage,
            ",".join(STAGE_PARTNER_TRACKS[stage]),
            ",".join(
                _stage_credentials(
                    stage,
                    eval_provider=eval_provider,
                    superopt_provider=ctx.superopt.provider or DEFAULT_SUPEROPT_PROVIDER,
                )
            )
            or "-",
            plan_command(stage, ctx),
        )
        for stage in selected
    ]
    widths = [max(len(header[index]), *(len(row[index]) for row in rows)) for index in range(3)]
    lines = [_matrix_row(header, widths)]
    lines.extend(_matrix_row(row, widths) for row in rows)
    covered = {track for stage in selected for track in STAGE_PARTNER_TRACKS[stage]}
    lines.append(f"partner tracks covered: {len(covered)}/{len(PARTNER_TRACKS)}")
    lines.append("mode: dry run (no network, no keys)" if ctx.dry_run else "mode: live")
    sys.stdout.write("\n".join(redact_secrets(line) for line in lines) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    """The CLI: one mode flag, the stage subset, the paths and the run's knobs."""
    parser = argparse.ArgumentParser(
        description="Run the seven-partner ft-inkling pipeline: scrape, generate, grade, train, eval, export.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="offline mock backends and fixtures, no keys (default).")
    mode.add_argument("--live", action="store_true", help="real calls; every key comes from the environment.")
    parser.add_argument("--stages", choices=STAGES, nargs="+", default=None, help="subset of stages to run.")
    parser.add_argument("--out-dir", type=Path, default=None, help=f"run directory (default: {DEFAULT_OUT_DIR}).")
    parser.add_argument("--export-dir", type=Path, default=None, help="Lovable showcase directory for the export.")
    parser.add_argument("--report", type=Path, default=None, help="JSON report path (default: under --out-dir).")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="evaluation seeds.")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_GENERATION_WORKERS,
        help="concurrent teacher calls the generators make (default: %(default)s).",
    )
    parser.add_argument("--skip-export", action="store_true", help="write nothing into the showcase directory.")
    parser.add_argument("--keep-going", action="store_true", help="continue after a failing stage.")
    parser.add_argument("--print-plan", action="store_true", help="print the stages, tracks and commands only.")
    parser.add_argument(
        "--allow-partial-coverage",
        action="store_true",
        help="exit 0 even when fewer than seven partner tracks ran.",
    )
    parser.add_argument("--eval-provider", choices=("baseten", "openai"), default="baseten", help="live eval backend.")
    parser.add_argument("--eval-base-url", default=DEFAULT_EVAL_BASE_URL, help="OpenAI-compatible eval endpoint.")
    parser.add_argument("--nebius-model", default=None, help="Nebius teacher id (DeepSeek is refused).")
    parser.add_argument("--openrouter-model", default=None, help="OpenRouter teacher id (DeepSeek is refused).")
    parser.add_argument("--source-manifest", type=Path, default=None, help="JSON manifest of scrape sources.")
    parser.add_argument(
        "--superopt-provider",
        choices=("nebius", "openrouter", "baseten", "none"),
        default=None,
        help=f"primary-surface teacher (default: {DEFAULT_SUPEROPT_PROVIDER} live, none in a dry run).",
    )
    parser.add_argument("--superopt-model", default=None, help="primary-surface teacher id (DeepSeek is refused).")
    parser.add_argument(
        "--superopt-branches", nargs="+", default=None, help="git branches holding verified optimization commits."
    )
    parser.add_argument("--superopt-eval-modules", nargs="+", default=None, help="modules to hold out of training.")
    parser.add_argument("--superopt-synthetic-specs", type=Path, default=None, help="JSONL of synthetic kernel specs.")
    parser.add_argument(
        "--decision-gate",
        choices=("auto", "off", "api", "mock"),
        default="auto",
        help=(
            "Filter the scraped documents through the OpenRouter Decisions API before a teacher reads one: 'api' "
            "asks the $0.00 decision model, 'mock' is the local stand-in, 'off' keeps everything, 'auto' picks "
            "mock in a dry run and api in a live run (default: auto)."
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
    parser.add_argument(
        "--follow-teacher-ladder",
        action="store_true",
        help="Generate each QA document with the cheapest rung the decision gate routed it to.",
    )
    parser.add_argument(
        "--teacher-probe",
        type=int,
        default=0,
        help=(
            "Measure $/verified-pass@1 for the teacher ladder on the first N synthetic specs before bulk "
            "generation, and run the bulk generation on the rung it selects (default: 0, no probe)."
        ),
    )
    parser.add_argument(
        "--teacher-probe-pass-rate",
        type=float,
        default=DEFAULT_TEACHER_PROBE_PASS_RATE,
        help="Pass rate that ends the ladder walk (default: %(default)s).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pipeline from the command line and return the exit code the report implies."""
    args = _build_parser().parse_args(argv)
    _configure_logging()
    dry_run = not args.live
    ctx = StageContext(
        dry_run=dry_run,
        paths=PipelinePaths(args.out_dir if args.out_dir is not None else DEFAULT_OUT_DIR),
        export_dir=args.export_dir if args.export_dir is not None else _default_export_dir(),
        seeds=tuple(args.seeds),
        workers=args.workers,
        eval_provider=args.eval_provider,
        eval_base_url=args.eval_base_url,
        nebius_model=args.nebius_model,
        openrouter_model=args.openrouter_model,
        source_manifest=args.source_manifest,
        superopt=SuperoptOptions(
            provider=args.superopt_provider,
            model=args.superopt_model,
            branches=tuple(args.superopt_branches) if args.superopt_branches else None,
            eval_modules=tuple(args.superopt_eval_modules) if args.superopt_eval_modules else None,
            synthetic_specs=args.superopt_synthetic_specs,
        ),
        gate=DecisionGateOptions(
            mode=args.decision_gate,
            model=args.decision_model,
            min_signal_density=args.min_signal_density,
            follow_teacher_ladder=args.follow_teacher_ladder,
        ),
        ladder=LadderOptions(probe=args.teacher_probe, target_pass_rate=args.teacher_probe_pass_rate),
    )
    selected = _resolve_stage_selection(args.stages or STAGES, skip_export=args.skip_export)
    if args.print_plan:
        _print_plan(selected, ctx, eval_provider=args.eval_provider)
        return 0
    try:
        report = run_pipeline(
            stages=selected,
            dry_run=dry_run,
            out_dir=ctx.paths.out_dir,
            export_dir=ctx.export_dir,
            report_path=args.report,
            seeds=ctx.seeds,
            workers=ctx.workers,
            skip_export=args.skip_export,
            keep_going=args.keep_going,
            allow_partial_coverage=args.allow_partial_coverage,
            eval_provider=args.eval_provider,
            eval_base_url=args.eval_base_url,
            nebius_model=args.nebius_model,
            openrouter_model=args.openrouter_model,
            source_manifest=ctx.source_manifest,
            superopt_provider=ctx.superopt.provider,
            superopt_model=ctx.superopt.model,
            superopt_branches=ctx.superopt.branches,
            superopt_eval_modules=ctx.superopt.eval_modules,
            superopt_synthetic_specs=ctx.superopt.synthetic_specs,
            decision_gate=ctx.gate.mode,
            decision_model=ctx.gate.model,
            min_signal_density=ctx.gate.min_signal_density,
            follow_teacher_ladder=ctx.gate.follow_teacher_ladder,
            teacher_probe=ctx.ladder.probe,
            teacher_probe_pass_rate=ctx.ladder.target_pass_rate,
        )
    except PipelineError as exc:
        sys.stderr.write(f"error: {redact_secrets(str(exc))}\n")
        return 1
    sys.stdout.write("\n".join(report.matrix_lines()) + "\n")
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
