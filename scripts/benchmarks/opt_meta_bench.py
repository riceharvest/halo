#!/usr/bin/env python3
"""1-GPU B200 benchmark for opt-meta: measures SFT step time on a tiny Muse Glimmer model at
sequence lengths 1k..32k, comparing fused vs unfused cross-entropy loss paths.

Usage:
    python scripts/benchmarks/opt_meta_bench.py [--fused] [--unfused] [--max-length 32768]

The script builds a tiny Muse Glimmer model (same layout as the 30B release), warms up for 3 steps,
then reports per-step time and peak GPU memory for each sequence length. With --fused (the default
on opt-meta) it uses Liger's fused linear cross-entropy with final_logit_softcapping; with --unfused
it materializes the full logits plane. Both paths produce identical loss values.
"""

from __future__ import annotations

import argparse
import time
import sys
from pathlib import Path

import torch

# Allow running from repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo.model_loading.liger.applier import apply_fused_modules_to_model
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS

# Tiny Muse Glimmer config matching the release layout, scaled to exercise GPU.
TEXT_CONFIG = {
    "model_type": "muse_glimmer_text",
    "num_hidden_layers": 16,
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 202048,
    "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 500000.0},
    "sliding_window": 2048,
    "layer_types": ["sliding_attention"] * 12 + ["full_attention"] * 4,
    "layer_rope_theta": [500000.0] * 3 + [0.0] + [500000.0] * 3 + [0.0] + [500000.0] * 3 + [0.0] + [500000.0] * 3 + [0.0],
    "output_multiplier": 0.19611613513818404,
    "final_logit_softcapping": 20.0,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "mlp_bias": False,
    "use_cache": False,
}

VISION_CONFIG = {
    "model_type": "muse_glimmer_vision",
    "num_hidden_layers": 4,
    "hidden_size": 1024,
    "intermediate_size": 4096,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "head_dim": 64,
    "patch_size": 14,
    "image_size": 224,
}

WRAPPER_CONFIG: dict = {}

WARMUP_STEPS = 3
MEASURE_STEPS = 5


def _layer_types_and_ropes(config: dict) -> tuple[list[str], list[float]]:
    """Every 4th layer from the last is full-attention with NoPE (rope_theta=0)."""
    n = config["num_hidden_layers"]
    theta = config["rope_parameters"]["rope_theta"]
    layer_types = []
    layer_rope_theta = []
    for i in range(n):
        if (n - 1 - i) % 4 == 0:
            layer_types.append("full_attention")
            layer_rope_theta.append(0.0)
        else:
            layer_types.append("sliding_attention")
            layer_rope_theta.append(theta)
    return layer_types, layer_rope_theta


def build_model(fused: bool) -> MuseGlimmerForConditionalGeneration:
    """Build a tiny Muse Glimmer model on CUDA. When *fused*, install the Liger fused-loss forward."""
    text_cfg = dict(TEXT_CONFIG)
    text_cfg["layer_types"], text_cfg["layer_rope_theta"] = _layer_types_and_ropes(text_cfg)

    config = MuseGlimmerConfig(
        text_config=text_cfg,
        vision_config=VISION_CONFIG,
        **WRAPPER_CONFIG,
    )
    config.text_config._attn_implementation = "sdpa"

    torch.manual_seed(42)
    model = MuseGlimmerForConditionalGeneration(config)
    model = model.to("cuda", dtype=torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    if fused:
        spec = next(s for s in LIGER_FAMILY_SPECS if "muse_glimmer" in s.model_types)
        apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    return model


def step(model: torch.nn.Module, input_ids: torch.Tensor, labels: torch.Tensor, fused: bool):
    """One training step. Returns (loss_value, peak_memory_mib)."""
    torch.cuda.reset_peak_memory_stats()
    if fused:
        out = model(input_ids=input_ids, labels=labels)
    else:
        out = model(input_ids=input_ids, labels=labels, skip_logits=False)
    loss = out.loss
    loss.backward()
    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    model.zero_grad(set_to_none=True)
    return loss.item(), peak_mib


def main():
    parser = argparse.ArgumentParser(description="opt-meta Muse Glimmer benchmark")
    parser.add_argument("--fused", action="store_true", default=True, help="Use fused CE (default)")
    parser.add_argument("--unfused", action="store_true", help="Use unfused CE (full logits materialization)")
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    fused = not args.unfused

    if not torch.cuda.is_available():
        print("CUDA not available; exiting.", file=sys.stderr)
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    print(f"# opt-meta benchmark on {device_name}")
    print(f"# fused={fused}  batch_size={args.batch_size}")
    print(
        f"# model: tiny Muse Glimmer  h={TEXT_CONFIG['hidden_size']}  "
        f"layers={TEXT_CONFIG['num_hidden_layers']}  vocab={TEXT_CONFIG['vocab_size']}"
    )

    model = build_model(fused)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"# parameters: {param_count / 1e9:.2f}B")

    seq_lengths = []
    base = 1024
    while base <= args.max_length:
        seq_lengths.append(base)
        base *= 2

    print(f"# {'seq_len':>8s}  {'step_ms':>10s}  {'peak_mem_mib':>14s}  {'loss':>12s}")
    for seq_len in seq_lengths:
        generator = torch.Generator(device="cuda").manual_seed(1234)
        vocab = TEXT_CONFIG["vocab_size"]
        input_ids = torch.randint(0, vocab, (args.batch_size, seq_len), generator=generator, device="cuda")
        labels = input_ids.clone()

        for _ in range(WARMUP_STEPS):
            step(model, input_ids, labels, fused)

        torch.cuda.synchronize()
        times = []
        peak_mems = []
        losses = []
        for _ in range(MEASURE_STEPS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss_val, peak_mib = step(model, input_ids, labels, fused)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            times.append(elapsed)
            peak_mems.append(peak_mib)
            losses.append(loss_val)

        avg_ms = sum(times) / len(times) * 1000
        avg_mem = sum(peak_mems) / len(peak_mems)
        avg_loss = sum(losses) / len(losses)
        print(f"  {seq_len:>8d}  {avg_ms:>10.1f}  {avg_mem:>14.0f}  {avg_loss:>12.6f}")

    # Verify fused vs unfused parity at seq=1024.
    if fused:
        print("# Verifying fused vs unfused parity at seq=1024...")
        generator = torch.Generator(device="cuda").manual_seed(9999)
        input_ids = torch.randint(0, TEXT_CONFIG["vocab_size"], (1, 1024), generator=generator, device="cuda")
        labels = input_ids.clone()
        model_unfused = build_model(False)
        with torch.no_grad():
            fused_out = model(input_ids=input_ids, labels=labels)
            unfused_out = model_unfused(input_ids=input_ids, labels=labels, skip_logits=False)
        loss_delta = abs(fused_out.loss.item() - unfused_out.loss.item())
        print(
            f"# fused loss: {fused_out.loss.item():.8f}  "
            f"unfused loss: {unfused_out.loss.item():.8f}  delta: {loss_delta:.2e}"
        )
        if loss_delta > 1e-4:
            print("# WARNING: fused and unfused losses differ beyond 1e-4!", file=sys.stderr)
        else:
            print("# Parity OK (delta < 1e-4)")

    print("# Done.")


if __name__ == "__main__":
    main()