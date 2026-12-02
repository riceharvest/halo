#!/usr/bin/env python3
"""1-GPU B200 benchmark for opt-meta: SFT step time and peak memory of a tiny Muse Glimmer, unfused against fused.

``--sweep-all`` measures the category's twelve points, each sequence length at batch 1 and at the largest batch that
fits; ``--max-length``/``--batch-size`` measure one batch size over the doubling ladder 1024..max_length, and ``--plan``
prints the point list without touching a device. Each arm builds its own model, warms up, then reports the mean over the
timed steps of the step time, the peak allocated and reserved GPU memory and the loss. Both arms run the same input ids
at every point, so the report also carries the loss delta between them.

The arms differ in one thing and it is the one this benchmark exists to measure: the unfused arm runs the forward
``base_commit`` runs (the composite's own head builds the ``[B*S, vocab]`` plane) with the cross-entropy kernel
``base_commit`` installs for this family, and the fused arm replaces the head contraction with Liger's fused loss.

Usage:
    python scripts/benchmarks/opt_meta_bench.py [--max-length 32768] [--batch-size 1] [--fused | --unfused]
    python scripts/benchmarks/opt_meta_bench.py --sweep-all [--max-batches 32] [--memory-fraction 0.9]
    python scripts/benchmarks/opt_meta_bench.py --sweep-all --json-out /tmp/opt-meta-sweep.json
    python scripts/benchmarks/opt_meta_bench.py --sweep-all --plan
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

# Allow running from repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration  # noqa: E402

from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy  # noqa: E402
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
MIB = 1024 * 1024

# The sft-step-time category's required sequence lengths; 64k and 128k are long-context work and stay behind a flag.
REQUIRED_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
LONG_CONTEXT_LENGTHS = (65536, 131072)
# Every required length at batch 1 and at the largest batch that fits.
BATCH_KINDS = ("batch 1", "largest batch")

# Share of the device's total memory a batch may claim. The budget is read before any allocation, so the allocator's
# own fragmentation is not in it; an out-of-memory probe is what keeps the search honest at the edge.
DEFAULT_MEMORY_FRACTION = 0.90
DEFAULT_MAX_BATCHES = 32
# Bounds of a single-point run through --max-length (the doubling starts here and the default is the category's top).
SINGLE_POINT_FIRST_LENGTH = 1024
SINGLE_POINT_DEFAULT_MAX_LENGTH = 32768

# A reader diffs two sweeps, so the payload carries no timestamp, duration or path that moves between runs.
SCHEMA_VERSION = 1
JSON_DECIMALS = 4
# Losses are ~10 and the parity bound is 1e-4, so they keep significant digits: a fixed decimal count would round the
# delta between two arms to nothing.
LOSS_SIGNIFICANT_DIGITS = 8
LOSS_TOLERANCE = 1e-4


def _round(value: float) -> float:
    return round(value, JSON_DECIMALS)


def _round_loss(value: float) -> float:
    return float(f"{value:.{LOSS_SIGNIFICANT_DIGITS}g}")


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


def install_base_arm_loss_kernel() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger, which is what ``base_commit`` runs here.

    At base_commit ``--use_liger_kernel=true`` resolves Muse Glimmer to ``{'rope': False, 'cross_entropy': True}``: the
    family declares no fused loss, so the composite's own head builds the plane and the cell swaps only the
    cross-entropy kernel. Without this the base arm would run torch's ``F.cross_entropy``, which materialises one more
    full-size tensor than the base commit does — the fp32 log-softmax over the whole plane — and the baseline would be a
    step that no commit runs. The patch is process-global; it does not reach the fused arm, which contracts through the
    Liger kernel itself and never calls ``loss_utils``.
    """
    patch_loss_utils_cross_entropy()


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
    else:
        install_base_arm_loss_kernel()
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
    peak_mib = torch.cuda.max_memory_allocated() / MIB
    reserved_mib = torch.cuda.max_memory_reserved() / MIB
    model.zero_grad(set_to_none=True)
    return loss.item(), peak_mib, reserved_mib


def batch(vocab: int, batch_size: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The step's input ids and labels, the same tensors for every arm at this shape."""
    generator = torch.Generator(device="cuda").manual_seed(1234)
    input_ids = torch.randint(0, vocab, (batch_size, seq_len), generator=generator, device="cuda")
    return input_ids, input_ids.clone()


def required_lengths(long_context: bool) -> tuple[int, ...]:
    """The category's sequence lengths, plus the two long-context ones when asked for."""
    return REQUIRED_LENGTHS + LONG_CONTEXT_LENGTHS if long_context else REQUIRED_LENGTHS


def sweep_points(long_context: bool = False) -> tuple[tuple[int, str], ...]:
    """Every (sequence length, batch kind) the sweep measures, longest length last.

    One entry per point, in the order the sweep runs them, so ``--plan`` and the JSON agree with the run.
    """
    return tuple((length, kind) for length in required_lengths(long_context) for kind in BATCH_KINDS)


def doubling_lengths(max_length: int) -> list[int]:
    """The single-point mode's lengths: 1024, 2048, ... up to *max_length*."""
    lengths = []
    length = SINGLE_POINT_FIRST_LENGTH
    while length <= max_length:
        lengths.append(length)
        length *= 2
    return lengths


def measure_shape(model: torch.nn.Module, fused: bool, batch_size: int, seq_len: int) -> dict:
    """Warm up and time one shape, then free it. The step resets the peak, so each reading is that step's own."""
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

    del input_ids, labels
    torch.cuda.empty_cache()

    step_seconds = sum(times) / len(times)
    return {
        "batch": batch_size,
        "seq_len": seq_len,
        "step_ms": _round(step_seconds * 1000),
        "tokens_per_second": _round(batch_size * seq_len / step_seconds),
        "peak_allocated_gib": _round(sum(allocated) / len(allocated) / 1024),
        "peak_reserved_gib": _round(sum(reserved) / len(reserved) / 1024),
        "loss": _round_loss(sum(losses) / len(losses)),
    }


def probe_peak(model: torch.nn.Module, fused: bool, batch_size: int, seq_len: int) -> tuple[float, bool]:
    """One step at this shape: its peak allocated GiB, and whether the device ran out of memory instead.

    The batch is built and dropped inside :func:`_probe_step`, so a failed allocation holds no tensor by the time the
    cache is cleared: the next probe and the winner's clean re-measurement see the pool an earlier attempt left.
    """
    try:
        peak_gib = _probe_step(model, fused, batch_size, seq_len)
        out_of_memory = False
    except torch.cuda.OutOfMemoryError:
        peak_gib, out_of_memory = 0.0, True
    torch.cuda.empty_cache()
    return peak_gib, out_of_memory


def _probe_step(model: torch.nn.Module, fused: bool, batch_size: int, seq_len: int) -> float:
    input_ids, labels = batch(TEXT_CONFIG["vocab_size"], batch_size, seq_len)
    _, peak_mib, _ = step(model, input_ids, labels, fused)
    return peak_mib / 1024


def memory_budget_gib(memory_fraction: float) -> float:
    """The peak a batch may reach: *memory_fraction* of the device's total memory."""
    return torch.cuda.get_device_properties(0).total_memory / GIB * memory_fraction


def largest_fitting_batch(max_batches: int, budget_gib: float, probe: Callable[[int], tuple[float, bool]]) -> dict:
    """Binary-search the largest batch whose probe peak fits *budget_gib*.

    A batch's peak grows with its size, so the boundary sits in log2(max_batches) probes. An out-of-memory probe counts
    as not fitting: the budget is arithmetic from the device's total memory, while the allocator's own refusal is the
    measurement. Every probe is recorded, so the report shows how the winner was found and a re-run can be compared.
    """
    probes = []
    winner = 0
    low, high = 1, max_batches
    while low <= high:
        candidate = (low + high) // 2
        peak_gib, out_of_memory = probe(candidate)
        fits = not out_of_memory and peak_gib <= budget_gib
        probes.append(
            {
                "batch": candidate,
                "peak_allocated_gib": None if out_of_memory else _round(peak_gib),
                "fits": fits,
                "out_of_memory": out_of_memory,
            }
        )
        if fits:
            winner = candidate
            low = candidate + 1
        else:
            high = candidate - 1
    return {"batch": winner or None, "budget_gib": _round(budget_gib), "probes": probes}


def shape_probe(model: torch.nn.Module, fused: bool, seq_len: int) -> Callable[[int], tuple[float, bool]]:
    """A one-shape probe for :func:`largest_fitting_batch`, built out here so the sweep's loop captures no variable
    into a closure that outlives the iteration."""
    return lambda candidate: probe_peak(model, fused, candidate, seq_len)


def sweep_arm(
    model: torch.nn.Module, fused: bool, points: tuple[tuple[int, str], ...], args: argparse.Namespace
) -> list[dict]:
    """Every point of one arm, each search followed by a clean measurement of the batch it chose."""
    budget_gib = memory_budget_gib(args.memory_fraction)
    arm = "fused" if fused else "unfused"
    readings = []
    for seq_len, kind in points:
        if kind == "batch 1":
            reading = measure_shape(model, fused, 1, seq_len) | {"search": None, "fits": True}
        else:
            search = largest_fitting_batch(args.max_batches, budget_gib, shape_probe(model, fused, seq_len))
            if search["batch"] is None:
                reading = {"batch": None, "seq_len": seq_len, "search": search, "fits": False}
            else:
                # Measured again from an empty cache, so the reported peak is the winning batch's alone.
                reading = measure_shape(model, fused, search["batch"], seq_len) | {"search": search, "fits": True}
        reading |= {"arm": arm, "kind": kind}
        readings.append(reading)
        print(f"# {arm:<8s} seq {seq_len:>6d} {kind:<14s} -> {_point_brief(reading)}", flush=True)
    return readings


def _point_brief(reading: dict) -> str:
    """One line per finished point, so a long sweep shows where it is without waiting for the table."""
    if reading.get("batch") is None:
        return "no batch fits the memory budget"
    return (
        f"batch {reading['batch']:<3d} {reading['step_ms']:>10.1f} ms {reading['peak_allocated_gib']:>6.1f} GiB peak"
    )


def parity(fused_loss: float, unfused_loss: float) -> str:
    delta = abs(fused_loss - unfused_loss)
    verdict = "OK" if delta <= LOSS_TOLERANCE else "MISMATCH"
    return f"{delta:.2e} ({verdict})"


def _row_key(reading: dict) -> tuple[int, str]:
    return reading["seq_len"], reading["kind"]


def render_table(readings: list[dict]) -> str:
    """A fixed-width table, one row per (arm, point), with the fused-against-unfused delta where both arms ran it."""
    paired = {}
    for reading in readings:
        paired.setdefault(_row_key(reading), {})[reading["arm"]] = reading

    lines = [
        f"# {'arm':<8s}  {'seq_len':>8s}  {'batch':>5s}  {'step_ms':>10s}  {'tok/s':>11s}  "
        f"{'peak_GiB':>8s}  {'res_GiB':>7s}  {'loss':>10s}  {'d_GiB':>7s}  {'loss_delta':>16s}  search"
    ]
    for reading in readings:
        pair = paired[_row_key(reading)]
        if len(pair) == 2:
            before, after = pair["unfused"], pair["fused"]
            delta_gib = (
                f"{after['peak_allocated_gib'] - before['peak_allocated_gib']:>+7.1f}"
                if after.get("batch") and before.get("batch")
                else f"{'-':>7s}"
            )
            loss_delta = (
                f"{parity(after['loss'], before['loss']):>16s}" if after.get("batch") and before.get("batch") else ""
            )
        else:
            delta_gib, loss_delta = f"{'-':>7s}", ""
        search = reading.get("search")
        probes = f"{len(search['probes'])} probes" if search else "-"
        if reading.get("batch") is None:
            lines.append(
                f"  {reading['arm']:<8s}  {reading['seq_len']:>8d}  {'-':>5s}  {'-':>10s}  {'-':>11s}  "
                f"{'-':>8s}  {'-':>7s}  {'-':>10s}  {delta_gib}  {loss_delta}  {probes}"
            )
            continue
        lines.append(
            f"  {reading['arm']:<8s}  {reading['seq_len']:>8d}  {reading['batch']:>5d}  "
            f"{reading['step_ms']:>10.1f}  {reading['tokens_per_second']:>11.1f}  "
            f"{reading['peak_allocated_gib']:>8.1f}  {reading['peak_reserved_gib']:>7.1f}  "
            f"{reading['loss']:>10.6f}  {delta_gib}  {loss_delta}  {probes}"
        )
    return "\n".join(lines)


def device_info() -> dict:
    """The device the readings were taken on."""
    return {
        "name": torch.cuda.get_device_name(0),
        "total_gib": _round(torch.cuda.get_device_properties(0).total_memory / GIB),
    }


def model_info() -> dict:
    """The benchmark model's shape, so a reader knows what the readings describe."""
    return {
        "text_layers": TEXT_CONFIG["num_hidden_layers"],
        "hidden_size": TEXT_CONFIG["hidden_size"],
        "vocab_size": TEXT_CONFIG["vocab_size"],
        "final_logit_softcapping": TEXT_CONFIG["final_logit_softcapping"],
    }


def build_report(*, settings: dict, device: dict, readings: list[dict], parameters: dict) -> dict:
    """The JSON payload: what ran, on what, and every point's reading.

    Built from plain values only, so a caller can assemble it without a device (the CPU test round-trips it).
    """
    worst = None
    paired = {}
    for reading in readings:
        paired.setdefault(_row_key(reading), {})[reading["arm"]] = reading
    for pair in paired.values():
        if len(pair) == 2 and "loss" in pair["fused"] and "loss" in pair["unfused"]:
            delta = abs(pair["fused"]["loss"] - pair["unfused"]["loss"])
            worst = delta if worst is None else max(worst, delta)
    loss_delta = None
    if worst is not None:
        loss_delta = {
            "worst": _round_loss(worst),
            "tolerance": LOSS_TOLERANCE,
            "verdict": "OK" if worst <= LOSS_TOLERANCE else "MISMATCH",
        }

    return {
        "schema": SCHEMA_VERSION,
        "settings": settings,
        "device": device,
        "model": model_info() | parameters,
        "points": readings,
        "loss_delta": loss_delta,
    }


def write_json(path: str, report: dict) -> None:
    """Write the report with sorted keys and fixed decimals, so two runs diff line by line."""
    Path(path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def plan_lines(args: argparse.Namespace) -> list[str]:
    """The point list a sweep would measure, printable without a device."""
    if args.sweep_all:
        points = sweep_points(args.long_context)
        budget = f"{args.memory_fraction:.2f} x the device's total memory"
        return [
            f"# plan: --sweep-all, {len(points)} points per arm, {len(points) * len(args.arms)} shapes in total",
            f"#   memory budget for a batch: {budget}, at most {args.max_batches} batches",
        ] + [f"#   seq {seq_len:>6d}  {kind}" for seq_len, kind in points]
    lengths = doubling_lengths(args.max_length)
    return [
        f"# plan: each arm at batch {args.batch_size}, {len(lengths)} sequence lengths",
    ] + [f"#   seq {seq_len:>6d}  batch {args.batch_size}" for seq_len in lengths]


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _fraction(raw: str) -> float:
    value = float(raw)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {value}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="opt-meta Muse Glimmer benchmark")
    parser.add_argument("--fused", action="store_true", help="measure only the fused path")
    parser.add_argument("--unfused", action="store_true", help="measure only the unfused path")
    parser.add_argument("--max-length", type=int, default=None, help="last sequence length of a single-point run")
    parser.add_argument("--batch-size", type=int, default=1, help="batch size of a single-point run")
    parser.add_argument(
        "--sweep-all",
        action="store_true",
        help="measure every required point: each sequence length at batch 1 and at the largest batch that fits",
    )
    parser.add_argument("--long-context", action="store_true", help="add the 64k and 128k points to the sweep")
    parser.add_argument(
        "--max-batches",
        type=_positive_int,
        default=DEFAULT_MAX_BATCHES,
        help="largest batch the search may try",
    )
    parser.add_argument(
        "--memory-fraction",
        type=_fraction,
        default=DEFAULT_MEMORY_FRACTION,
        help="share of the device's total memory a batch may peak at",
    )
    parser.add_argument("--json-out", default=None, help="write the readings to this path as JSON")
    parser.add_argument("--plan", "--dry-run", dest="plan", action="store_true", help="print the points and exit")
    args = parser.parse_args(argv)

    if args.fused and args.unfused:
        parser.error("--fused and --unfused measure one arm each; give neither to measure both")
    if args.sweep_all and (args.max_length is not None or args.batch_size != 1):
        parser.error("--sweep-all sets its own lengths and batches; drop --max-length and --batch-size")
    if args.long_context and not args.sweep_all:
        parser.error("--long-context belongs to --sweep-all; a single-point run reaches 64k with --max-length=131072")
    args.arms = ["fused"] if args.fused else ["unfused"] if args.unfused else ["unfused", "fused"]
    if not args.sweep_all:
        args.max_length = args.max_length or SINGLE_POINT_DEFAULT_MAX_LENGTH
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Before any device call: --plan is the way to check a point list on a host with no GPU, so it answers first.
    if args.plan:
        print("\n".join(plan_lines(args)))
        return 0

    if not torch.cuda.is_available():
        print(
            "opt-meta benchmark: no CUDA device on this host, so nothing can be measured.\n"
            "  The peaks come from torch.cuda's allocator statistics and the step time from a synchronised step, both "
            "of which need a GPU: a CPU run would report numbers that mean something else.\n"
            "  Run this on the measured GPU (B200), or use --plan to print the point list without a device.",
            file=sys.stderr,
        )
        return 2

    device = device_info()
    print(f"# opt-meta benchmark on {device['name']} ({device['total_gib']:.1f} GiB)")
    print(f"# warmup={WARMUP_STEPS}  measured={MEASURE_STEPS}")
    print(
        f"# model: tiny Muse Glimmer  h={TEXT_CONFIG['hidden_size']}  "
        f"layers={TEXT_CONFIG['num_hidden_layers']}  vocab={TEXT_CONFIG['vocab_size']}  "
        f"final_logit_softcapping={TEXT_CONFIG['final_logit_softcapping']}"
    )

    readings, parameters = [], {}
    for arm in args.arms:
        fused = arm == "fused"
        model = build_model(fused)
        parameters = parameters or {"parameters": sum(p.numel() for p in model.parameters())}
        print(f"# arm {arm}: {parameters['parameters'] / 1e9:.2f}B parameters")
        if args.sweep_all:
            readings += sweep_arm(model, fused, sweep_points(args.long_context), args)
        else:
            readings += [
                measure_shape(model, fused, args.batch_size, seq_len)
                | {"arm": arm, "kind": f"batch {args.batch_size}", "search": None, "fits": True}
                for seq_len in doubling_lengths(args.max_length)
            ]
        del model
        torch.cuda.empty_cache()

    settings = {
        "mode": "sweep_all" if args.sweep_all else "single_point",
        "arms": args.arms,
        "warmup_steps": WARMUP_STEPS,
        "measure_steps": MEASURE_STEPS,
        "max_batches": args.max_batches if args.sweep_all else None,
        "memory_fraction": args.memory_fraction if args.sweep_all else None,
        "long_context": args.long_context,
        # The one thing the two arms differ in, recorded so a reader of the JSON does not have to read this file.
        "arm_loss": {
            "unfused": "liger_cross_entropy over the plane the composite's head materialises (base_commit's routing)",
            "fused": "LigerForCausalLMLoss with final_logit_softcapping passed into the kernel",
        },
    }
    print(render_table(readings))

    # The change must not move the loss: scoring it in the kernel recomputes the same values.
    report = build_report(settings=settings, device=device_info(), readings=readings, parameters=parameters)
    if report["loss_delta"] is not None:
        worst = report["loss_delta"]["worst"]
        print(f"# worst loss delta over every point: {worst:.2e} ({report['loss_delta']['verdict']})")
    if args.json_out:
        write_json(args.json_out, report)
        print(f"# wrote {args.json_out}")
    print("# Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
