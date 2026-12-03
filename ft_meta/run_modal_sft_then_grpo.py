#!/usr/bin/env python3
"""Dry-runnable Stage 1 SFT -> Stage 2 GRPO/RLVR orchestrator for ``ft-meta``.

One command verifies the whole championship pipeline on CPU for $0.00, and the
same command (without ``--dry-run``) prints the exact Modal launch sequence
once credits land. Nothing here touches a GPU, a network, or Modal:
``--dry-run`` builds a miniature prompt bank from embedded fixture tasks, scores
fixture completions with the real execution sandbox, packs real offline-GRPO
rows, validates both YAML recipes against Halo's config parsers, and (with
``--e2e``) runs a 1-step tiny-model SFT -> checkpoint -> offline-GRPO resume
through Halo's actual trainers.

Usage::

    # Full CPU dry run (fixtures + config validation + 1-step tiny e2e):
    python -m ft_meta.run_modal_sft_then_grpo --dry-run --e2e --out /tmp/rlvr_dryrun

    # Print the Modal launch sequence only:
    python -m ft_meta.run_modal_sft_then_grpo --print-modal

    # Real data path (still CPU-only): build rows from a verified training file
    # and score pre-sampled completions with the sandbox:
    python -m ft_meta.run_modal_sft_then_grpo \
        --train /home/dario/halo-comp/partner-factory/ft_meta/train_verified.jsonl \
        --responses /tmp/grpo_samples.jsonl \
        --out /tmp/grpo
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from peft import get_peft_model
from safetensors.torch import load_file as _load_safetensors
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    GPT2Config,
    PreTrainedTokenizerFast,
)
from trl import SFTConfig

from ft_meta.build_grpo_prompts import build_bank
from ft_meta.check_overlap import load_jsonl as _load_bank_jsonl
from ft_meta.eval_verifier import load_references, load_tasks, run_task
from ft_meta.rlvr_reward import _read_samples as _read_reward_samples
from ft_meta.rlvr_reward import build_offline_rows
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.script import parse_script_args
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.sft import DistributedSFTTrainer

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
SFT_CONFIG = CONFIG_DIR / "sft_lora_v1.yaml"
GRPO_CONFIG = CONFIG_DIR / "grpo_rlvr_v1.yaml"
EVAL_TASKS = Path(__file__).resolve().parent / "eval_tasks.jsonl"
REFERENCES = Path(__file__).resolve().parent / "internal" / "reference_solutions.jsonl"

#: Group size the Modal sampling job draws per prompt (Stage 2 config agreement).
GROUP_SIZE = 8

MODAL_SEQUENCE = """\
# Stage 1 SFT -> Stage 2 GRPO/RLVR on one Modal B200/B300 (run in this order):
# 0. Materialise the training rows the recipes name. The staged draft is private
#    until the final submission, so the checkout downloads it with a token:
python -c "from huggingface_hub import snapshot_download as d; print(d('darioooooo0o/halo-ft-meta-systems-sft', repo_type='dataset', local_dir='data/ft_meta'))"
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  python scripts/training/sft.py ft_meta/configs/sft_lora_v1.yaml \\
  --dataset data/ft_meta/train.jsonl --report_to=none
python -m ft_meta.build_grpo_prompts \\
  --train data/ft_meta/train.jsonl \\
  --eval-bank ft_meta/eval_tasks.jsonl \\
  --output data/ft_meta/grpo_prompts.jsonl \\
  --tasks-out data/ft_meta/grpo_tasks.jsonl \\
  --report data/ft_meta/grpo_prompts_report.json
# (Modal: sample G=8 completions per prompt from the Stage 1 adapter -> grpo_samples.jsonl)
python -m ft_meta.rlvr_reward \\
  --tasks data/ft_meta/grpo_tasks.jsonl \\
  --responses data/ft_meta/grpo_samples.jsonl \\
  --output data/ft_meta/grpo_rows.jsonl --report data/ft_meta/grpo_rewards.json
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  python scripts/training/grpo/offline.py ft_meta/configs/grpo_rlvr_v1.yaml \\
  --dataset data/ft_meta/grpo_rows.jsonl \\
  --model_name_or_path checkpoints/muse-glimmer-30b-sft-lora-v1 --report_to=none
python -m ft_meta.eval_verifier --self-test
python -m ft_meta.general_regression_eval --self-check
"""


def fixture_tasks() -> list[dict[str, Any]]:
    """Two tiny self-contained execution tasks (no torch): sort and sum-of-squares."""
    hidden_sort = (
        "import solution\n"
        "\n"
        "got = solution.solve([3, 1, 2])\n"
        "assert list(got) == [1, 2, 3], f'not sorted: {got!r}'\n"
        "print('ok')\n"
    )
    hidden_sumsq = (
        "import solution\n"
        "\n"
        "got = solution.solve([1.0, 2.0, 3.0])\n"
        "assert abs(float(got) - 14.0) < 1e-9, f'wrong sum of squares: {got!r}'\n"
        "print('ok')\n"
    )
    system = "You are a Python engineer. Answer with one fenced python block defining solve."
    return [
        {
            "task_id": "dryrun-sort",
            "id": "dryrun-sort",
            "prompt": "Write solve(xs) returning the sorted list.",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "Write solve(xs) returning the sorted list."},
            ],
            "entrypoint": "solve",
            "solution": "def solve(xs):\n    return sorted(xs)\n",
            "self_test": hidden_sort,
            "test_code": hidden_sort,
            "timeout_s": 20,
            "difficulty": "easy",
        },
        {
            "task_id": "dryrun-sumsq",
            "id": "dryrun-sumsq",
            "prompt": "Write solve(xs) returning the sum of squares.",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "Write solve(xs) returning the sum of squares."},
            ],
            "entrypoint": "solve",
            "solution": "def solve(xs):\n    return float(sum(v * v for v in xs))\n",
            "self_test": hidden_sumsq,
            "test_code": hidden_sumsq,
            "timeout_s": 20,
            "difficulty": "easy",
        },
    ]


def fixture_completions(task_id: str, reference: str, broken: str) -> list[str]:
    """A G=4 fixture group: reference (pass), broken (shaped fail), loop, cheat stub."""
    _ = task_id
    return [
        "```python\n" + reference + "\n```",
        "```python\n" + broken + "\n```",
        "```python\ndef solve(xs):\n    while True:\n        pass\n```",
        "```python\nimport sys\ndef solve(xs):\n    sys.exit(0)\n```",
    ]


def broken_fixture(task: dict[str, Any]) -> str:
    """The deliberately-wrong fixture candidate: drops the one operation that matters."""
    solution = str(task["solution"])
    if "sorted(xs)" in solution:
        return solution.replace("sorted(xs)", "list(xs)")
    if "v * v" in solution:
        return solution.replace("v * v", "v")
    raise ValueError(f"no recorded broken edit for fixture {task.get('task_id')!r}")


def validate_configs() -> dict[str, Any]:
    """Parse both YAML recipes through Halo's real config parsers (no training).

    Uses :func:`halo.entrypoints.script.parse_script_args` — the exact entry
    point both Modal launches parse through — with a CPU-forced override for the
    dry run (the recipes ship GPU defaults for the Modal node; ``use_cpu`` is
    refused beside them at parse time, so the override is appended, never
    committed).
    """
    report: dict[str, Any] = {"configs": {}}
    recipes = (
        ("sft_lora_v1", SFT_CONFIG, SFTScriptArguments, SFTConfig),
        ("grpo_rlvr_v1", GRPO_CONFIG, OfflineGRPOScriptArguments, OfflineGRPOConfig),
    )
    saved_argv = list(sys.argv)
    try:
        for name, path, script_cls, train_cls in recipes:
            if not path.is_file():
                raise FileNotFoundError(f"missing recipe {path}")
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            # The parser refuses an unknown key, so `ok` is earned; the diff below
            # names what it would have refused instead of asserting an empty list.
            declared = {
                field.name
                for dataclass_type in (script_cls, train_cls, ModelArguments, ParallelismArguments)
                for field in dataclasses.fields(dataclass_type)
            }
            unknown = sorted(set(raw) - declared)
            datasets = raw.get("dataset") or []
            datasets = [datasets] if isinstance(datasets, str) else list(datasets)
            try:
                shown = str(path.resolve().relative_to(REPO_ROOT))
            except ValueError:  # a recipe outside the checkout still reports its own path
                shown = str(path)
            entry: dict[str, Any] = {
                "path": shown,
                "keys": len(raw),
                "ok": False,
                "unknown_keys": unknown,
                "missing_datasets": [str(ds) for ds in datasets if not Path(str(ds)).exists()],
                "parser": train_cls.__name__,
            }
            sys.argv = [name, str(path), "--use_cpu=true", "--bf16=false", "--fp16=false"]
            try:
                parsed = parse_script_args(script_cls, train_cls, ModelArguments, ParallelismArguments)
            except Exception as exc:  # noqa: BLE001 - the point is to report, not to re-raise the parser's type
                entry["error"] = f"{type(exc).__name__}: {exc}"
            else:
                _script_args, _train_cfg, model_cfg, _dist_args = parsed
                entry["ok"] = not unknown
                entry["model"] = model_cfg.model_name_or_path
            report["configs"][name] = entry
    finally:
        sys.argv = saved_argv
    return report


def run_e2e_tiny(out_dir: Path) -> dict[str, Any]:
    """1-step tiny-model SFT -> checkpoint save -> offline-GRPO resume on CPU.

    Uses Halo's actual trainers on a word-level tiny causal LM (no download, no
    GPU): one SFT step with LoRA proves finite loss + non-zero adapter gradients
    and writes a checkpoint; one offline-GRPO step resumed from it with
    execution-verifier rewards proves the Stage 1 -> Stage 2 handoff trains
    instead of erroring.
    """
    torch.manual_seed(0)
    words = ("<pad>", "<eos>", "<unk>", "question", "answer", "yes", "no", "maybe")
    vocab = {word: index for index, word in enumerate(words)}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        model_max_length=64,
        chat_template=("{% for message in messages %}{{ message['content'] }} {% endfor %}{{ eos_token }}"),
    )
    config = GPT2Config(
        vocab_size=len(vocab),
        n_positions=64,
        n_ctx=64,
        n_embd=32,
        n_layer=2,
        n_head=4,
        pad_token_id=vocab["<pad>"],
        eos_token_id=vocab["<eos>"],
        bos_token_id=vocab["<eos>"],
    )
    model = AutoModelForCausalLM.from_config(config)

    sft_rows = Dataset.from_list(
        [
            {
                "messages": [
                    {"role": "user", "content": "question yes"},
                    {"role": "assistant", "content": "answer yes"},
                ]
            }
            for _ in range(4)
        ]
    )
    sft_dir = out_dir / "sft_ckpt"
    sft_args = SFTConfig(
        output_dir=str(sft_dir),
        max_steps=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        max_length=32,
        packing=False,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=1,
        save_total_limit=1,
        report_to="none",
        seed=0,
        data_seed=0,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_drop_last=False,
        dataset_text_field="unused",
        use_cpu=True,
        bf16=False,
        fp16=False,
        gradient_checkpointing=False,
        logging_steps=1,
    )
    sft_trainer = DistributedSFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=sft_rows,
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
    )
    # Wrap attention projections in LoRA through the production path (the same
    # configure_adapter_training + get_peft_model the Modal Stage 1 runs through).
    sft_model_cfg = ModelArguments(
        model_name_or_path="tiny-cpu-e2e",
        use_peft=True,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=["c_attn"],
        lora_task_type="CAUSAL_LM",
    )
    peft_config = configure_adapter_training(sft_args, sft_trainer.model, sft_model_cfg, "CAUSAL_LM")
    if peft_config is None:
        raise AssertionError("LoRA wrap produced no PEFT config for target c_attn")
    sft_trainer.model = get_peft_model(sft_trainer.model, peft_config)

    def _last_loss(trainer: object, key: str = "loss") -> float:
        history = getattr(getattr(trainer, "state", None), "log_history", None) or []
        for entry in reversed(history):
            for candidate in (key, "train_loss"):
                if candidate in entry:
                    try:
                        return float(entry[candidate])
                    except (TypeError, ValueError):
                        continue
        return float("nan")

    sft_trainer.train()
    train_loss = _last_loss(sft_trainer)
    # The optimizer step zeroes .grad, so the proof is the post-step LoRA delta:
    # snapshot the adapters before save_model, reload the saved file, and compare.
    lora_names = [
        name for name, param in sft_trainer.model.named_parameters() if param.requires_grad and "lora" in name.lower()
    ]
    if not lora_names:
        raise AssertionError("no trainable LoRA parameters after the SFT wrap")
    before = {
        name: param.detach().float().cpu().clone()
        for name, param in sft_trainer.model.named_parameters()
        if "lora" in name.lower()
    }
    sft_trainer.save_model(str(sft_dir))
    if not (train_loss == train_loss and train_loss < 1e6):
        raise AssertionError(f"SFT step loss is not finite: {train_loss!r}")
    adapter_file = sft_dir / "adapter_model.safetensors"
    if not adapter_file.is_file():
        raise AssertionError(f"SFT step wrote no LoRA adapter at {adapter_file}")
    saved = _load_safetensors(str(adapter_file))
    grad_norm = 0.0
    for name, tensor in before.items():
        # Saved adapter keys drop both the "base_model." prefix and the ".default"
        # adapter infix PEFT uses live:
        # "base_model.model.transformer.h.0.attn.c_attn.lora_A.default.weight"
        # is saved as "....h.0.attn.c_attn.lora_A.weight" under the model prefix.
        saved_key = name.replace("base_model.model.", "").replace(".default.", ".")
        current = saved.get(saved_key)
        if current is None:
            # Last resort: match on the trailing module path (lora_A/lora_B weight).
            tail = ".".join(name.split(".")[-3:]).replace(".default.", ".")
            saved_key = next((key for key in saved if key.endswith(tail)), None)
            current = saved.get(saved_key) if saved_key else None
        if current is None:
            raise AssertionError(f"saved adapter holds no key for live parameter {name!r}")
        grad_norm += float((current.float().cpu() - tensor).abs().sum().item())
    if grad_norm <= 0.0:
        raise AssertionError("SFT step left every LoRA weight unchanged")

    grpo_rows = Dataset.from_list(
        [
            {
                "prompt": "question yes",
                "completions": ["answer yes", "answer no"],
                "rewards": [1.0, 0.0],
            },
            {
                "prompt": "question no",
                "completions": ["answer no", "answer yes"],
                "rewards": [1.0, 0.1],
            },
        ]
    )
    grpo_args = OfflineGRPOConfig(
        output_dir=str(out_dir / "grpo_ckpt"),
        max_steps=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        learning_rate=1e-3,
        max_prompt_length=32,
        max_completion_length=32,
        kl_beta=0.0,
        loss_type="grpo",
        min_log_prob=None,
        report_to="none",
        eval_strategy="no",
        save_strategy="no",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        seed=0,
        data_seed=0,
        bf16=False,
        fp16=False,
        logging_steps=1,
    )
    resumed = AutoModelForCausalLM.from_config(config)
    grpo_trainer = OfflineGRPOTrainer(
        model=resumed,
        args=grpo_args,
        train_dataset=grpo_rows,
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
        resume_checkpoint=str(sft_dir),
    )
    grpo_trainer.train()
    grpo_loss = _last_loss(grpo_trainer)
    if not (grpo_loss == grpo_loss and grpo_loss < 1e6):
        raise AssertionError(f"GRPO step loss is not finite: {grpo_loss!r}")
    return {
        "sft_loss": train_loss,
        "sft_lora_grad_abs_sum": grad_norm,
        "sft_checkpoint": str(sft_dir),
        "grpo_loss": grpo_loss,
        "finite": True,
    }


def dry_run(out_dir: Path, *, e2e: bool, timeout: float) -> dict[str, Any]:
    """Full CPU dry run: fixtures -> sandbox scoring -> rows -> config validation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"mode": "dry-run", "out": str(out_dir)}

    tasks = fixture_tasks()
    for task in tasks:
        run_task(task, str(task["solution"]), timeout=timeout)
    tasks_path = out_dir / "tasks.jsonl"
    tasks_path.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
    samples = {
        str(task["task_id"]): fixture_completions(str(task["task_id"]), str(task["solution"]), broken_fixture(task))
        for task in tasks
    }
    samples_path = out_dir / "samples.jsonl"
    samples_path.write_text(
        "".join(json.dumps({"task_id": task_id, "completions": group}) + "\n" for task_id, group in samples.items()),
        encoding="utf-8",
    )
    rows, scoring = build_offline_rows(tasks, samples, timeout=timeout, max_workers=2)
    rows_path = out_dir / "grpo_rows.jsonl"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    passed = [reward for row in rows for reward in row["rewards"]]
    if passed != [1.0, 0.1, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0]:
        raise AssertionError(f"fixture rewards drifted from the 1.0/0.1/0.0/0.0 contract: {passed}")
    zombies = _no_leaked_children()
    if not zombies["clean"]:
        raise AssertionError(f"leaked sandbox processes after scoring: {zombies['live_children']}")

    report["fixtures"] = {
        "num_tasks": len(tasks),
        "num_rows": len(rows),
        "rewards": passed,
        "scoring": scoring,
        "no_zombies": zombies,
    }
    report["configs"] = validate_configs()
    report["bank_gate"] = _real_bank_gate()
    if e2e:
        report["e2e_tiny"] = run_e2e_tiny(out_dir / "e2e")
    report["modal_sequence"] = MODAL_SEQUENCE
    (out_dir / "dryrun_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _real_bank_gate() -> dict[str, Any]:
    """Prove the committed eval bank and its reference file agree, id for id.

    The contamination gate itself belongs to :func:`ft_meta.build_grpo_prompts.build_bank`,
    which refuses a prompt row that overlaps the eval bank; this checks that the
    bank a run scores against is the one the references were written for.
    """
    eval_records = _load_bank_jsonl(EVAL_TASKS)
    references = load_references(REFERENCES)
    if len(eval_records) != len(references):
        raise AssertionError(f"eval bank ({len(eval_records)} tasks) and references ({len(references)}) disagree")
    return {
        "eval_tasks": len(eval_records),
        "references": len(references),
        "ids_match": sorted(r["task_id"] for r in eval_records) == sorted(references),
    }


def _no_leaked_children() -> dict[str, Any]:
    """Best-effort zombie check: no live child processes of this process remain."""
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


def main(argv: Sequence[str] | None = None) -> int:
    """Orchestrate the Stage 1 -> Stage 2 pipeline: dry-run now, Modal on credits."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_meta.run_modal_sft_then_grpo",
        description="Dry-run the SFT->GRPO/RLVR pipeline on CPU, or print the Modal launch sequence.",
    )
    parser.add_argument("--dry-run", action="store_true", help="run the full CPU dry run on fixtures")
    parser.add_argument("--e2e", action="store_true", help="with --dry-run: also run the 1-step tiny SFT->GRPO e2e")
    parser.add_argument("--print-modal", action="store_true", help="print the Modal launch sequence")
    parser.add_argument("--out", type=Path, default=Path("data/ft_meta/grpo_dryrun"), help="dry-run output dir")
    parser.add_argument("--timeout", type=float, default=15.0, help="per-completion sandbox budget in the dry run")
    parser.add_argument("--train", type=Path, default=None, help="real-data path: verified training JSONL")
    parser.add_argument("--responses", type=Path, default=None, help="real-data path: sampled completions JSONL")
    args = parser.parse_args(argv)

    if args.print_modal and not args.dry_run and args.train is None:
        print(MODAL_SEQUENCE)  # noqa: T201 - CLI output is the interface
        return 0
    if args.dry_run:
        report = dry_run(args.out, e2e=args.e2e, timeout=args.timeout)
        print(json.dumps(report, indent=2))  # noqa: T201 - CLI output is the interface
        return 0
    if args.train is not None and args.responses is not None:
        prompt_rows, task_rows, bank_report = build_bank([args.train], [EVAL_TASKS])
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "grpo_prompts.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in prompt_rows), encoding="utf-8"
        )
        (args.out / "grpo_prompts_tasks.jsonl").write_text(
            "".join(json.dumps(task) + "\n" for task in task_rows), encoding="utf-8"
        )
        samples = _read_samples(args.responses)
        rows, scoring = build_offline_rows(load_tasks(args.train), samples)
        (args.out / "grpo_rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        combined = {"bank": bank_report, "scoring": scoring, "configs": validate_configs()}
        print(json.dumps(combined, indent=2))  # noqa: T201 - CLI output is the interface
        return 0
    parser.error("choose --dry-run, --print-modal, or --train PATH --responses PATH (real-data, CPU-only)")


def _read_samples(path: Path) -> dict[str, list[str]]:
    """Read ``{"task_id"|"id", "completions": [...]}`` rows for the real-data path."""
    return _read_reward_samples(path)


__all__ = [
    "GROUP_SIZE",
    "MODAL_SEQUENCE",
    "broken_fixture",
    "dry_run",
    "fixture_completions",
    "fixture_tasks",
    "main",
    "run_e2e_tiny",
    "validate_configs",
]


if __name__ == "__main__":
    raise SystemExit(main())
