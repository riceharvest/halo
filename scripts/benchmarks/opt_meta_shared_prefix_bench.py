#!/usr/bin/env python3
"""Local measurement for opt-meta: the shared-prompt fold's step time, memory and parity on one GPU.

Two arms score the same stored group of ``G`` completions over one prompt of ``P`` tokens: the row batch offline GRPO
forwards today (``G`` rows, each carrying the prompt again) and the folded batch
(:mod:`halo.trainers.grpo.offline.shared_prefix`: one row per group, prompt once, block mask). Both feed the same
completion log-probs into the trainer's own GRPO objective — ``offline_token_objective`` and ``offline_loss`` — so
the timing covers the step the row is scored on, and the parity numbers cover the loss and every weight gradient.

This is a local measurement, not a competition receipt: it runs on whatever single GPU this machine has, and the
report labels it with that device's name. A ``result`` block belongs to a ``compare.py`` run on the row's own GPUs.

Usage:
    python scripts/benchmarks/opt_meta_shared_prefix_bench.py
    python scripts/benchmarks/opt_meta_shared_prefix_bench.py --group 8 --prompt 1024 --completion 256 --dtype bf16
    python scripts/benchmarks/opt_meta_shared_prefix_bench.py --repeats 9 --json-out /tmp/shared-prefix.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from trl.trainer.utils import selective_log_softmax

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective  # noqa: E402
from halo.trainers.grpo.offline.group_prefix_fold import fold_and_score  # noqa: E402

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def build_model(args: argparse.Namespace, dtype: torch.dtype) -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=args.vocab,
        hidden_size=args.hidden,
        intermediate_size=args.hidden * 2,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        max_position_embeddings=max(args.prompt + args.completion * args.group + 8, 4096),
        attn_implementation=args.attn,
    )
    model = LlamaForCausalLM(config).to(dtype=dtype, device=args.device)
    model.train()
    return model


def make_group(args: argparse.Namespace, device: str) -> dict[str, torch.Tensor]:
    """One stored group as the offline collator lays it out: ``G`` rows, same prompt, own completion each."""
    generator = torch.Generator().manual_seed(1)
    prompt = torch.randint(0, args.vocab, (1, args.prompt), generator=generator)
    batch = {
        "prompt_input_ids": prompt.expand(args.group, args.prompt).contiguous(),
        "prompt_attention_mask": torch.ones((args.group, args.prompt), dtype=torch.long),
        "completion_input_ids": torch.randint(0, args.vocab, (args.group, args.completion), generator=generator),
        "completion_attention_mask": torch.ones((args.group, args.completion), dtype=torch.long),
        "group_id": torch.zeros(args.group, dtype=torch.long),
        "group_size": torch.full((args.group,), args.group, dtype=torch.long),
        "advantage": torch.linspace(-1.0, 1.0, args.group),
    }
    return {key: value.to(device) for key, value in batch.items()}


def unfolded_logps(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """The row batch as the trainer scores it today: one row per completion, its own copy of the prompt."""
    width = batch["completion_input_ids"].size(1)
    input_ids = torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1)
    attention_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=width + 1).logits
    return selective_log_softmax(logits[:, :-1, :][:, -width:], input_ids[:, -width:])


def grpo_loss(logps: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    per_token_loss, _ = offline_token_objective(
        logps, logps, batch["advantage"], policy_gradient_formulation="prob_weighted"
    )
    return offline_loss(
        per_token_loss,
        batch["completion_attention_mask"],
        batch["group_size"],
        loss_type="dapo",
        max_completion_length=batch["completion_input_ids"].size(1),
    )


def timed(compute, repeats: int, device: str) -> tuple[float, torch.Tensor]:
    """Median of ``repeats`` runs after one warm-up, in milliseconds, plus the last result."""
    result = compute()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = compute()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - started) * 1e3)
    return statistics.median(samples), result


def measure_arm(arm: str, model, batch, args, attn: str) -> dict:
    """Forward-only and forward+backward timings for one arm, with the loss it produced."""

    def forward():
        return grpo_loss(score(arm, model, batch, attn), batch)

    model.zero_grad(set_to_none=True)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    forward_ms, loss = timed(forward, args.repeats, args.device)

    def step():
        value = grpo_loss(score(arm, model, batch, attn), batch)
        value.backward()
        return value

    model.zero_grad(set_to_none=True)
    step_ms, _ = timed(step, args.repeats, args.device)
    peak = torch.cuda.max_memory_allocated() / 2**20 if args.device.startswith("cuda") else 0.0
    return {"arm": arm, "forward_ms": forward_ms, "step_ms": step_ms, "loss": float(loss.detach()), "peak_mib": peak}


def score(arm: str, model, batch, attn: str) -> torch.Tensor:
    """The completion log-probs one arm produces: folded groups share the prompt forward, the default repeats it."""
    if arm == "folded":
        logps, _ = fold_and_score(model, batch, attn_impl=attn)
        return logps
    if arm == "flex-folded":
        logps, _ = fold_and_score(model, batch, attn_impl="flex_attention", use_block_sparse=True)
        return logps
    return unfolded_logps(model, batch)


def parity(args, dtype: torch.dtype) -> dict:
    """The folded and unfolded arms on the same group: log-prob, loss and weight-gradient agreement."""
    model = build_model(args, dtype)
    batch = make_group(args, args.device)
    supervised = batch["completion_attention_mask"].bool()
    flex = args.attn == "flex_attention"
    impl = "flex_attention" if flex else "sdpa"
    sparse_kwargs = {"use_block_sparse": True} if flex else {}

    folded, report = fold_and_score(model, batch, attn_impl=impl, **sparse_kwargs)
    folded_loss = grpo_loss(folded, batch)
    model.zero_grad(set_to_none=True)
    folded_loss.backward()
    folded_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}

    unfolded = unfolded_logps(model, batch)
    unfolded_loss = grpo_loss(unfolded, batch)
    model.zero_grad(set_to_none=True)
    unfolded_loss.backward()
    unfolded_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}

    grad_scale = max(float(value.abs().max()) for value in unfolded_grads.values()) or 1.0
    return {
        "logp_max_abs_diff": float((folded[supervised] - unfolded[supervised]).abs().max()),
        "loss_abs_diff": float((folded_loss - unfolded_loss).abs()),
        "grad_max_abs_diff": max(
            float((folded_grads[name] - unfolded_grads[name]).abs().max()) for name in unfolded_grads
        ),
        "grad_scale": grad_scale,
        "forwarded_positions": report.forwarded_positions,
        "unfolded_positions": report.unfolded_positions,
    }


def main(args: argparse.Namespace) -> int:
    dtype = DTYPES[args.dtype]
    device_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    print(f"{device_name} · G={args.group} P={args.prompt} C={args.completion} {args.dtype}")  # noqa: T201

    if args.attn == "flex_attention":
        arms = ("unfolded", "flex-folded")
        attn = "flex_attention"
    else:
        arms = ("unfolded", "folded")
        attn = "sdpa"
    readings = []
    for arm in arms:
        torch.manual_seed(0)
        model = build_model(args, dtype)
        batch = make_group(args, args.device)
        readings.append(measure_arm(arm, model, batch, args, attn))
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    report = parity(args, dtype)
    unfolded, folded = readings[0], readings[1]
    summary = {
        "device": device_name,
        "dtype": args.dtype,
        "prompt": args.prompt,
        "completion": args.completion,
        "group": args.group,
        "layers": args.layers,
        "hidden": args.hidden,
        "attn": args.attn,
        "arm": {
            reading["arm"]: {k: reading[k] for k in ("forward_ms", "step_ms", "loss", "peak_mib")}
            for reading in readings
        },
        "forward_speedup": unfolded["forward_ms"] / folded["forward_ms"],
        "step_speedup": unfolded["step_ms"] / folded["step_ms"],
        "positions": {"unfolded": report["unfolded_positions"], "folded": report["forwarded_positions"]},
        "parity": {k: report[k] for k in ("logp_max_abs_diff", "loss_abs_diff", "grad_max_abs_diff", "grad_scale")},
        "repeats": args.repeats,
    }
    print(  # noqa: T201
        f"unfolded forward {unfolded['forward_ms']:.2f} ms · {folded['arm']} {folded['forward_ms']:.2f} ms "
        f"({summary['forward_speedup']:.3f}x)\n"
        f"unfolded step    {unfolded['step_ms']:.2f} ms · {folded['arm']} {folded['step_ms']:.2f} ms "
        f"({summary['step_speedup']:.3f}x)\n"
        f"peak MiB         {unfolded['peak_mib']:.0f} · {folded['peak_mib']:.0f}\n"
        f"parity           logp {report['logp_max_abs_diff']:.3e} · loss {report['loss_abs_diff']:.3e} · "
        f"grad {report['grad_max_abs_diff']:.3e} (scale {report['grad_scale']:.3e})"
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json_out}")  # noqa: T201
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", type=int, default=8, help="completions per group (G)")
    parser.add_argument("--prompt", type=int, default=1024, help="prompt tokens (P)")
    parser.add_argument("--completion", type=int, default=256, help="completion tokens (C)")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=768)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=32000)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bf16")
    parser.add_argument("--attn", choices=("sdpa", "flex_attention"), default="sdpa")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
