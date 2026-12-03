#!/usr/bin/env python3
"""Dry-runnable Stage 1 SFT -> Stage 2 GRPO/RLVR orchestrator for `ft-gpt-oss`.

One command verifies the whole pipeline on CPU for $0.00, and the same command (without
``--dry-run``) prints the exact Modal launch sequence once credits land. Nothing here
touches a GPU, a network or Modal: ``--dry-run`` builds fixture task groups, scores them with
the real execution sandbox, packs real offline-GRPO rows, runs the decontamination gate both
ways (a clean bank passes, a contaminated one is refused), validates both YAML recipes
through Halo's own config parsers, and with ``--e2e`` runs a 1-step tiny-model SFT ->
checkpoint -> offline-GRPO resume through Halo's actual trainers.

Usage::

    # Full CPU dry run (fixtures + config validation + 1-step tiny e2e):
    python -m ft_gpt_oss.run_modal_sft_then_grpo --dry-run --e2e --out /tmp/ft_gpt_oss_dryrun

    # Print the Modal launch sequence only:
    python -m ft_gpt_oss.run_modal_sft_then_grpo --print-modal

    # Real data path (still CPU-only): build the prompt bank from the verified rows and
    # score pre-sampled completions with the sandbox:
    python -m ft_gpt_oss.run_modal_sft_then_grpo \\
        --train data/ft_gpt_oss/train_verified.jsonl \\
        --responses data/ft_gpt_oss/grpo_samples.jsonl \\
        --out data/ft_gpt_oss/grpo
"""

from __future__ import annotations

import argparse
import json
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
from transformers import AutoModelForCausalLM, GPT2Config, PreTrainedTokenizerFast
from trl import SFTConfig

from ft_gpt_oss.build_grpo_prompts import EVAL_TASKS_PATH, build_bank
from ft_gpt_oss.eval_verifier import load_tasks, validate_task
from ft_gpt_oss.rlvr_reward import build_offline_rows, no_leaked_children, read_samples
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

#: Group size the sampling job draws per prompt (agrees with `grpo_rlvr_v1.yaml`).
GROUP_SIZE = 8

MODAL_SEQUENCE = """\
# Stage 1 SFT -> Stage 2 GRPO/RLVR on one Modal B200 (run in this order, inside the Halo image):
# Stage 0, once: download the staged dataset into data/ft_gpt_oss/ (train.jsonl + train_verified.jsonl).
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  python scripts/training/sft.py ft_gpt_oss/configs/sft_lora_v1.yaml \\
  --dataset data/ft_gpt_oss/train.jsonl --report_to=none
python -m ft_gpt_oss.build_grpo_prompts \\
  --train data/ft_gpt_oss/train_verified.jsonl \\
  --output data/ft_gpt_oss/grpo_prompts.jsonl \\
  --report data/ft_gpt_oss/grpo_prompts_report.json
# (Modal: sample G=8 completions per prompt from the Stage 1 adapter -> grpo_samples.jsonl)
python -m ft_gpt_oss.rlvr_reward \\
  --tasks data/ft_gpt_oss/grpo_prompts_tasks.jsonl \\
  --responses data/ft_gpt_oss/grpo_samples.jsonl \\
  --output data/ft_gpt_oss/grpo_rows.jsonl --report data/ft_gpt_oss/grpo_rewards.json
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  python scripts/training/grpo/offline.py ft_gpt_oss/configs/grpo_rlvr_v1.yaml \\
  --dataset data/ft_gpt_oss/grpo_rows.jsonl \\
  --model_name_or_path checkpoints/ft-gpt-oss-20b-sft-lora-v1 --report_to=none
python -m ft_gpt_oss.eval_verifier --self-test
python -m ft_gpt_oss.general_regression_eval --self-test --overlap
# Scored runs, base and adapter, in the same job at seeds 42/43/44 (fills result.* in the manifest):
python -m ft_gpt_oss.eval_verifier --base-url http://localhost:8000/v1 --model gpt-oss-20b-base --seeds 42,43,44
python -m ft_gpt_oss.eval_verifier --base-url http://localhost:8000/v1 --model ft-gpt-oss-lora --seeds 42,43,44
"""

_FIXTURE_SYSTEM = "You are a Python engineer. Answer with one fenced python block defining solve."


def fixture_tasks() -> list[dict[str, Any]]:
    """Two tiny self-contained tasks in the bench's own shape (stdlib only, so the dry run needs no wheel)."""
    return [
        {
            "task_id": "dryrun-sort",
            "prompt": "Write solve(xs) returning a new list with the values of xs sorted ascending.",
            "test_code": (
                "from solution import solve\n\n"
                "assert solve([3, 1, 2]) == [1, 2, 3], solve([3, 1, 2])\n"
                "assert solve([]) == [], solve([])\n"
            ),
            "timeout_s": 20,
            "reference_code": "def solve(xs):\n    return sorted(xs)\n",
            "broken_code": "def solve(xs):\n    return list(xs)\n",
        },
        {
            "task_id": "dryrun-prefix-sums",
            "prompt": "Write solve(xs) returning the running totals of xs, so [1, 2, 3] gives [1, 3, 6].",
            "test_code": (
                "from solution import solve\n\n"
                "assert solve([1, 2, 3]) == [1, 3, 6], solve([1, 2, 3])\n"
                "assert solve([]) == [], solve([])\n"
            ),
            "timeout_s": 20,
            "reference_code": "def solve(xs):\n    out, total = [], 0\n    for value in xs:\n        total += value\n        out.append(total)\n    return out\n",
            "broken_code": "def solve(xs):\n    return list(xs)\n",
        },
    ]


def fixture_completions(task: dict[str, Any]) -> list[str]:
    """One G=4 fixture group: reference (pass), broken (shaped fail), hang, cheat stub."""
    reference = str(task.get("reference_code", ""))
    broken = str(task.get("broken_code", ""))
    return [
        "```python\n" + reference + "\n```",
        "```python\n" + broken + "\n```",
        "```python\ndef solve(xs):\n    while True:\n        pass\n```",
        "```python\nimport sys\n\ndef solve(xs):\n    sys.exit(0)\n```",
    ]


def validate_configs() -> dict[str, Any]:
    """Parse both YAML recipes through Halo's real config parsers (no training).

    Uses :func:`halo.entrypoints.script.parse_script_args` — the entry point both launches
    parse through — with a CPU-forced override for the dry run, so a key no config declares
    is refused here rather than an hour into a paid job.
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
            sys.argv = [name, str(path), "--use_cpu=true", "--bf16=false", "--fp16=false"]
            parsed = parse_script_args(script_cls, train_cls, ModelArguments, ParallelismArguments)
            _script_args, train_cfg, model_cfg, _dist_args = parsed
            report["configs"][name] = {
                "path": str(path.relative_to(REPO_ROOT)),
                "keys": len(raw),
                "ok": True,
                "parser": train_cls.__name__,
                "model": model_cfg.model_name_or_path,
                "learning_rate": train_cfg.learning_rate,
                "epochs": train_cfg.num_train_epochs,
            }
    finally:
        sys.argv = saved_argv
    return report


def _lora_names(model: torch.nn.Module) -> list[str]:
    """Every trainable adapter parameter's name on ``model``."""
    return [name for name, param in model.named_parameters() if param.requires_grad and "lora" in name.lower()]


def _last_loss(trainer: object, key: str = "loss") -> float:
    """The last logged loss of ``trainer``, or NaN when it logged none."""
    history = getattr(getattr(trainer, "state", None), "log_history", None) or []
    for entry in reversed(history):
        for candidate in (key, "train_loss"):
            if candidate in entry:
                try:
                    return float(entry[candidate])
                except (TypeError, ValueError):
                    continue
    return float("nan")


def _tiny_tokenizer() -> PreTrainedTokenizerFast:
    """A word-level tokenizer with a chat template, so no download and no GPU is needed."""
    words = ("<pad>", "<eos>", "<unk>", "question", "answer", "yes", "no", "maybe")
    vocab = {word: index for index, word in enumerate(words)}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        model_max_length=64,
        chat_template=("{% for message in messages %}{{ message['content'] }} {% endfor %}{{ eos_token }}"),
    )


def run_e2e_tiny(out_dir: Path) -> dict[str, Any]:
    """1-step tiny-model SFT -> checkpoint save -> offline-GRPO resume on CPU.

    Uses Halo's actual trainers on a word-level tiny causal LM (no download, no GPU): one SFT
    step with LoRA proves a finite loss and a non-zero adapter delta and writes a checkpoint;
    one offline-GRPO step resumed from it proves the Stage 1 -> Stage 2 handoff trains, with
    finite loss and non-zero LoRA gradients captured during the GRPO backward.
    """
    torch.manual_seed(0)
    tokenizer = _tiny_tokenizer()
    config = GPT2Config(
        vocab_size=8,
        n_positions=64,
        n_ctx=64,
        n_embd=32,
        n_layer=2,
        n_head=4,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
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

    sft_trainer.train()
    sft_loss = _last_loss(sft_trainer)
    if not _lora_names(sft_trainer.model):
        raise AssertionError("no trainable LoRA parameters after the SFT wrap")
    # The optimizer step zeroes .grad, so the proof is the post-step delta: snapshot the
    # adapters, save, reload the file, and compare.
    before = {
        name: param.detach().float().cpu().clone()
        for name, param in sft_trainer.model.named_parameters()
        if "lora" in name.lower()
    }
    sft_trainer.save_model(str(sft_dir))
    if not (sft_loss == sft_loss and sft_loss < 1e6):
        raise AssertionError(f"SFT step loss is not finite: {sft_loss!r}")
    adapter_file = sft_dir / "adapter_model.safetensors"
    if not adapter_file.is_file():
        raise AssertionError(f"SFT step wrote no LoRA adapter at {adapter_file}")
    saved = _load_safetensors(str(adapter_file))
    sft_delta = 0.0
    for name, tensor in before.items():
        saved_key = name.replace("base_model.model.", "").replace(".default.", ".")
        current = saved.get(saved_key)
        if current is None:
            tail = ".".join(name.split(".")[-3:]).replace(".default.", ".")
            saved_key = next((key for key in saved if key.endswith(tail)), None)
            current = saved.get(saved_key) if saved_key else None
        if current is None:
            raise AssertionError(f"saved adapter holds no key for live parameter {name!r}")
        sft_delta += float((current.float().cpu() - tensor).abs().sum().item())
    if sft_delta <= 0.0:
        raise AssertionError("SFT step left every LoRA weight unchanged")

    grpo_rows = Dataset.from_list(
        [
            {"prompt": "question yes", "completions": ["answer yes", "answer no"], "rewards": [1.0, 0.0]},
            {"prompt": "question no", "completions": ["answer no", "answer yes"], "rewards": [1.0, 0.1]},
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
    grpo_model_cfg = ModelArguments(
        model_name_or_path="tiny-cpu-e2e",
        use_peft=True,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=["c_attn"],
        lora_task_type="CAUSAL_LM",
    )
    grpo_peft_config = configure_adapter_training(grpo_args, resumed, grpo_model_cfg, "CAUSAL_LM")
    if grpo_peft_config is None:
        raise AssertionError("the GRPO stage produced no PEFT config for target c_attn")
    grpo_trainer = OfflineGRPOTrainer(
        model=resumed,
        args=grpo_args,
        train_dataset=grpo_rows,
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
        peft_config=grpo_peft_config,
        resume_checkpoint=str(sft_dir),
    )
    # Stage 2 wraps the frozen base exactly as production does, then restores the Stage 1
    # adapter over the wrap — the handoff under test is the weights, not a fresh random LoRA.
    grpo_trainer.model.load_adapter(str(sft_dir), adapter_name="default", is_trainable=True)
    # Leaf-tensor hooks fire on every backward, which is the only place a gradient exists
    # after the optimizer step has zeroed it.
    observed: dict[str, float] = {}

    def _hook(name: str) -> Any:
        def _record(grad: torch.Tensor) -> None:
            value = float(grad.detach().float().abs().max().item())
            observed[name] = max(observed.get(name, 0.0), value)

        return _record

    handles = [
        param.register_hook(_hook(name))
        for name, param in grpo_trainer.model.named_parameters()
        if param.requires_grad and "lora" in name.lower()
    ]
    if not handles:
        raise AssertionError("the resumed GRPO model carries no trainable LoRA parameters")
    try:
        grpo_trainer.train()
    finally:
        for handle in handles:
            handle.remove()
    grpo_loss = _last_loss(grpo_trainer)
    if not (grpo_loss == grpo_loss and grpo_loss < 1e6):
        raise AssertionError(f"GRPO step loss is not finite: {grpo_loss!r}")
    grpo_grad = max(observed.values()) if observed else 0.0
    if grpo_grad <= 0.0:
        raise AssertionError("the GRPO step computed no non-zero LoRA gradient")
    return {
        "sft_loss": sft_loss,
        "sft_lora_delta_abs_sum": sft_delta,
        "sft_checkpoint": str(sft_dir),
        "grpo_loss": grpo_loss,
        "grpo_lora_grad_max_abs": grpo_grad,
        "grpo_hooked_params": len(observed),
        "finite": True,
    }


def dry_run(out_dir: Path, *, e2e: bool, timeout: float) -> dict[str, Any]:
    """Full CPU dry run: fixtures -> sandbox scoring -> rows -> gate -> config validation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"mode": "dry-run", "out": str(out_dir)}

    tasks = fixture_tasks()
    for task in tasks:
        validate_task(task)
    tasks_path = out_dir / "tasks.jsonl"
    tasks_path.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
    samples = {task["task_id"]: fixture_completions(task) for task in tasks}
    samples_path = out_dir / "samples.jsonl"
    samples_path.write_text(
        "".join(json.dumps({"id": task_id, "completions": group}) + "\n" for task_id, group in samples.items()),
        encoding="utf-8",
    )

    rows, scoring = build_offline_rows(tasks, samples, timeout=timeout, max_workers=2)
    rows_path = out_dir / "grpo_rows.jsonl"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    rewards = [reward for row in rows for reward in row["rewards"]]
    if rewards != [1.0, 0.1, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0]:
        raise AssertionError(f"fixture rewards drifted from the 1.0/0.1/0.0/0.0 contract: {rewards}")
    zombies = no_leaked_children()
    if not zombies["clean"]:
        raise AssertionError(f"leaked sandbox processes after scoring: {zombies}")

    # The gate, both ways: a clean fixture bank must pass and a copy of an eval prompt must be
    # refused. A gate that only ever agrees is not a gate.
    fixture_rows = [
        {
            "task_id": f"dryrun-row-{index}",
            "prompt": task["prompt"],
            "self_test": task["test_code"],
        }
        for index, task in enumerate(tasks)
    ]
    fixture_train = out_dir / "fixture_train.jsonl"
    fixture_train.write_text("".join(json.dumps(row) + "\n" for row in fixture_rows), encoding="utf-8")
    prompt_rows, task_rows, bank_report = build_bank([fixture_train], [EVAL_TASKS_PATH])
    contaminated = list(fixture_rows)
    contaminated.append(
        {
            "task_id": "dryrun-contaminated",
            "prompt": load_tasks(EVAL_TASKS_PATH)[0]["prompt"],
            "self_test": "from solution import solve\n",
        }
    )
    contaminated_path = out_dir / "contaminated_train.jsonl"
    contaminated_path.write_text("".join(json.dumps(row) + "\n" for row in contaminated), encoding="utf-8")
    refused = False
    try:
        build_bank([contaminated_path], [EVAL_TASKS_PATH])
    except ValueError:
        refused = True
    if not refused:
        raise AssertionError("the decontamination gate accepted a row copied from the eval bank")

    report["fixtures"] = {
        "num_tasks": len(tasks),
        "num_rows": len(rows),
        "rewards": rewards,
        "scoring": scoring,
        "no_zombies": zombies,
        "bank": {
            "num_prompts": bank_report["num_prompts"],
            "num_verifiable": bank_report["num_verifiable"],
            "overlap": bank_report["overlap"],
            "gate_refused_eval_prompt": refused,
            "prompt_rows": len(prompt_rows),
            "task_rows": len(task_rows),
        },
    }
    report["configs"] = validate_configs()
    if e2e:
        report["e2e_tiny"] = run_e2e_tiny(out_dir / "e2e")
    report["modal_sequence"] = MODAL_SEQUENCE
    (out_dir / "dryrun_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Dry-run the Stage 1 -> Stage 2 pipeline on CPU, or print the Modal launch sequence."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_gpt_oss.run_modal_sft_then_grpo",
        description="Dry-run the SFT->GRPO/RLVR pipeline on CPU, or print the Modal launch sequence.",
    )
    parser.add_argument("--dry-run", action="store_true", help="run the full CPU dry run on fixtures")
    parser.add_argument("--e2e", action="store_true", help="with --dry-run: also run the 1-step tiny SFT->GRPO e2e")
    parser.add_argument("--print-modal", action="store_true", help="print the Modal B200 launch sequence")
    parser.add_argument("--out", type=Path, default=Path("data/ft_gpt_oss/dryrun"), help="dry-run output dir")
    parser.add_argument("--timeout", type=float, default=15.0, help="per-completion sandbox budget, seconds")
    parser.add_argument("--train", type=Path, default=None, help="real-data path: verified training JSONL")
    parser.add_argument("--responses", type=Path, default=None, help="real-data path: sampled completions JSONL")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.print_modal and not args.dry_run and args.train is None:
        print(MODAL_SEQUENCE)  # noqa: T201 - CLI output is the interface
        return 0
    if args.dry_run:
        report = dry_run(args.out, e2e=args.e2e, timeout=args.timeout)
        print(json.dumps(report, indent=2))  # noqa: T201 - CLI output is the interface
        return 0
    if args.train is not None and args.responses is not None:
        prompt_rows, task_rows, bank_report = build_bank([args.train], [EVAL_TASKS_PATH])
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "grpo_prompts.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in prompt_rows), encoding="utf-8"
        )
        (args.out / "grpo_prompts_tasks.jsonl").write_text(
            "".join(json.dumps(task) + "\n" for task in task_rows), encoding="utf-8"
        )
        rows, scoring = build_offline_rows(task_rows, read_samples(args.responses))
        (args.out / "grpo_rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        combined = {"bank": bank_report, "scoring": scoring, "configs": validate_configs()}
        print(json.dumps(combined, indent=2))  # noqa: T201 - CLI output is the interface
        return 0
    parser.error("choose --dry-run, --print-modal, or --train PATH --responses PATH (real-data, CPU-only)")


__all__ = [
    "GROUP_SIZE",
    "MODAL_SEQUENCE",
    "dry_run",
    "fixture_completions",
    "fixture_tasks",
    "main",
    "run_e2e_tiny",
    "validate_configs",
]


if __name__ == "__main__":
    raise SystemExit(main())
