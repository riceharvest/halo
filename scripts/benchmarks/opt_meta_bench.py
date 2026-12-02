#!/usr/bin/env python3
"""1-GPU B200 benchmark for opt-meta: measures SFT step time and peak memory of a tiny Muse Glimmer model at
sequence lengths 1k..32k, comparing the unfused cross-entropy loss path with the fused one.

Usage:
    python scripts/benchmarks/opt_meta_bench.py [--max-length 32768] [--batch-size 1] [--fused | --unfused]

By default the command measures both arms at every sequence length, in turn, so one run reports the result
without and with the change: the unfused arm materializes the full [B*S, vocab] logits plane, which is all the
base commit can do for a softcapped model, and the fused arm scores the loss through Liger's fused linear
cross-entropy with final_logit_softcapping applied inside the kernel. `--fused` and `--unfused` measure one arm.

Each arm builds its own model, warms up for 3 steps, then reports the mean over 5 timed steps of the step time,
the peak allocated and reserved GPU memory, and the loss. The two arms run the same input ids at every sequence
length, so the report also gives the loss delta between them at each point.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

# Allow running from repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration  # noqa: E402

from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS  # noqa: E402
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model  # noqa: E402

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
    "layer_rope_theta": [500000.0] * 3
    + [0.0]
    + [500000.0] * 3
    + [0.0]
    + [500000.0] * 3
    + [0.0]
    + [500000.0] * 3
    + [0.0],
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
GIB = 1024 * 1024 * 1024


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
    """One training step. Returns (loss_value, peak_allocated_mib, peak_reserved_mib)."""
    torch.cuda.reset_peak_memory_stats()
    if fused:
        out = model(input_ids=input_ids, labels=labels)
    else:
        out = model(input_ids=input_ids, labels=labels, skip_logits=False)
    loss = out.loss
    loss.backward()
    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    reserved_mib = torch.cuda.max_memory_reserved() / (1024 * 1024)
    model.zero_grad(set_to_none=True)
    return loss.item(), peak_mib, reserved_mib


def batch(vocab: int, batch_size: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The step's input ids and labels, the same tensors for every arm at this sequence length."""
    generator = torch.Generator(device="cuda").manual_seed(1234)
    input_ids = torch.randint(0, vocab, (batch_size, seq_len), generator=generator, device="cuda")
    return input_ids, input_ids.clone()


def measure_arm(fused: bool, seq_lengths: list[int], batch_size: int) -> dict[int, dict]:
    """Warm up and measure one loss path at every sequence length, then free its model."""
    model = build_model(fused)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"# arm {'fused' if fused else 'unfused'}: {param_count / 1e9:.2f}B parameters")

    readings = {}
    for seq_len in seq_lengths:
        input_ids, labels = batch(TEXT_CONFIG["vocab_size"], batch_size, seq_len)
        for _ in range(WARMUP_STEPS):
            step(model, input_ids, labels, fused)

        times, allocated, reserved, losses = [], [], [], []
        for _ in range(MEASURE_STEPS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss_val, peak_mib, reserved_mib = step(model, input_ids, labels, fused)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            allocated.append(peak_mib)
            reserved.append(reserved_mib)
            losses.append(loss_val)

        readings[seq_len] = {
            "ms": sum(times) / len(times) * 1000,
            "gib": sum(allocated) / len(allocated) * 1024 / 1024,
            "reserved_gib": sum(reserved) / len(reserved) * 1024 / 1024,
            "loss": sum(losses) / len(losses),
        }
        del input_ids, labels
        torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    return readings


def parity(fused_loss: float, unfused_loss: float) -> str:
    delta = abs(fused_loss - unfused_loss)
    verdict = "OK" if delta <= 1e-4 else "MISMATCH"
    return f"{delta:.2e} ({verdict})"


def main():
    parser = argparse.ArgumentParser(description="opt-meta Muse Glimmer benchmark")
    parser.add_argument("--fused", action="store_true", help="measure only the fused path")
    parser.add_argument("--unfused", action="store_true", help="measure only the unfused path")
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    if args.fused and args.unfused:
        parser.error("--fused and --unfused measure one arm each; give neither to measure both")
    arms = [args.fused] if args.fused or args.unfused else [False, True]

    if not torch.cuda.is_available():
        print("CUDA not available; exiting.", file=sys.stderr)
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    total_gib = torch.cuda.get_device_properties(0).total_memory / GIB
    print(f"# opt-meta benchmark on {device_name} ({total_gib:.1f} GiB)")
    print(f"# batch_size={args.batch_size}  warmup={WARMUP_STEPS}  measured={MEASURE_STEPS}")
    print(
        f"# model: tiny Muse Glimmer  h={TEXT_CONFIG['hidden_size']}  "
        f"layers={TEXT_CONFIG['num_hidden_layers']}  vocab={TEXT_CONFIG['vocab_size']}  "
        f"final_logit_softcapping={TEXT_CONFIG['final_logit_softcapping']}"
    )

    seq_lengths = []
    base = 1024
    while base <= args.max_length:
        seq_lengths.append(base)
        base *= 2

    readings = {fused: measure_arm(fused, seq_lengths, args.batch_size) for fused in arms}

    if len(arms) == 2:
        unfused, fused = readings[False], readings[True]
        print(
            f"# {'seq_len':>8s}  {'unfused_ms':>10s}  {'unfused_GiB':>11s}  {'res_GiB':>8s}  "
            f"{'fused_ms':>9s}  {'fused_GiB':>9s}  {'res_GiB':>8s}  {'delta_GiB':>9s}  {'loss_delta':>16s}"
        )
        for seq_len in seq_lengths:
            before, after = unfused[seq_len], fused[seq_len]
            print(
                f"  {seq_len:>8d}  {before['ms']:>10.1f}  {before['gib']:>11.1f}  {before['reserved_gib']:>8.1f}  "
                f"{after['ms']:>9.1f}  {after['gib']:>9.1f}  {after['reserved_gib']:>8.1f}  "
                f"{after['gib'] - before['gib']:>+9.1f}  {parity(after['loss'], before['loss']):>16s}"
            )
    else:
        arm = readings[arms[0]]
        print(f"# {'seq_len':>8s}  {'step_ms':>10s}  {'peak_GiB':>9s}  {'res_GiB':>8s}  {'loss':>12s}")
        for seq_len in seq_lengths:
            reading = arm[seq_len]
            print(
                f"  {seq_len:>8d}  {reading['ms']:>10.1f}  {reading['gib']:>9.1f}  "
                f"{reading['reserved_gib']:>8.1f}  {reading['loss']:>12.6f}"
            )

    # The change must not move the loss: scoring it in the kernel recomputes the same values.
    if len(arms) == 2:
        worst = max(abs(readings[True][s]["loss"] - readings[False][s]["loss"]) for s in seq_lengths)
        print(f"# worst loss delta over every point: {worst:.2e} ({'OK' if worst <= 1e-4 else 'MISMATCH'})")
    print("# Done.")


if __name__ == "__main__":
    main()
