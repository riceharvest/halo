#!/usr/bin/env python
"""Reproducible weight-loading benchmark for opt-mistral:
Baseline offline FP8 -> BF16 conversion + BF16 safetensors load vs.
streaming on-the-fly FP8 -> BF16 load via Halo's ``SafetensorsWeightLoader``.

Verifies exact SHA-256 bit-identity of every loaded parameter between both paths, and reports the wire bytes each
path pulls for the same weights: streaming moves an FP8 weight at its stored width, one byte per parameter, where the
BF16 baseline moves two, plus the FP8 scale sidecars at theirs. Every figure is one load's, so under ``--ep_ranks N``
it is rank 0's expert slice and the BF16 baseline is twice the parameters that rank loads.

Usage:
    # Synthetic Mistral-Small-4-shaped FP8 benchmark (CPU or CUDA, fast & self-contained):
    python scripts/benchmarks/opt_mistral_weight_load_bench.py --repeats 3

    # Block-scaled FP8 mode:
    python scripts/benchmarks/opt_mistral_weight_load_bench.py --mode block --repeats 3

    # One rank of an 8-way expert-parallel job: the bytes a single GPU moves, its share of the expert banks only:
    python scripts/benchmarks/opt_mistral_weight_load_bench.py --repeats 3 --ep_ranks 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
# `python scripts/benchmarks/opt_mistral_weight_load_bench.py` puts only this folder on the import path.
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from halo.checkpoint.reading import FP8_HEADER_DTYPE, header_nbytes, resolve_checkpoint_weights  # noqa: E402
from halo.checkpoint.tools.fp8_dequant import (  # noqa: E402
    block_fp8_rules,
    run_dequant_conversion,
    static_fp8_rules,
)
from halo.distributed.expert_parallel.config import EPConfig  # noqa: E402
from halo.model_loading.lazy_safetensors.fp8_streaming import (  # noqa: E402
    FP8_SCALE_SUFFIX,
    FP8_SIDECAR_IGNORE_PATTERNS,
    slice_scale_for_expert_shard,
)
from halo.model_loading.lazy_safetensors.materialization import (  # noqa: E402
    SafetensorsWeightLoader,
    WeightAction,
    WeightPlan,
)
from halo.model_loading.parallel.lazy_plan import WeightPlanner  # noqa: E402


def _tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _model_digest(model: nn.Module) -> dict[str, str]:
    return {k: _tensor_sha256(v) for k, v in sorted(model.state_dict().items())}


def _dir_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


def _quantize_static_fp8(tensor: torch.Tensor, *, per_expert: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    max_fp8 = torch.finfo(torch.float8_e4m3fn).max
    if per_expert:
        amax = tensor.float().abs().amax(dim=(1, 2)).clamp(min=1e-12)
        scale_inv = (amax / max_fp8).to(torch.float32)
        q = (tensor.float() / scale_inv.view(-1, 1, 1)).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
        return q, scale_inv
    amax = tensor.float().abs().amax().clamp(min=1e-12)
    scale_inv = (amax / max_fp8).to(torch.float32)
    q = (tensor.float() / scale_inv).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
    return q, scale_inv


def _quantize_block_fp8(tensor: torch.Tensor, block_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = tensor.shape
    br, bc = block_size
    max_fp8 = torch.finfo(torch.float8_e4m3fn).max
    gr, gc = rows // br, cols // bc
    blocks = tensor.float().view(gr, br, gc, bc)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale_inv = (amax / max_fp8).to(torch.float32)
    q = (blocks / scale_inv[:, None, :, None]).clamp(-max_fp8, max_fp8).reshape(rows, cols).to(torch.float8_e4m3fn)
    return q, scale_inv


class _SyntheticMistralLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, *, block_mode: bool):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.norm = nn.Parameter(torch.ones(hidden))
        if block_mode:
            self.gate_up_proj = nn.Linear(hidden, 2 * inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)
        else:
            self.experts = nn.Module()
            self.experts.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * inter, hidden))
            self.experts.down_proj = nn.Parameter(torch.empty(num_experts, hidden, inter))


class _SyntheticMistralModel(nn.Module):
    def __init__(self, num_layers: int, hidden: int, inter: int, num_experts: int, *, block_mode: bool):
        super().__init__()
        self.layers = nn.ModuleList(
            [_SyntheticMistralLayer(hidden, inter, num_experts, block_mode=block_mode) for _ in range(num_layers)]
        )


def _build_synthetic_fp8_checkpoint(
    dest_dir: str,
    *,
    num_layers: int,
    hidden: int,
    inter: int,
    num_experts: int,
    block_mode: bool,
    block_size: tuple[int, int],
    seed: int,
) -> int:
    torch.manual_seed(seed)
    os.makedirs(dest_dir, exist_ok=True)
    index_weight_map: dict[str, str] = {}
    total_params = 0

    for layer_idx in range(num_layers):
        shard_name = f"model-{layer_idx + 1:05d}-of-{num_layers:05d}.safetensors"
        shard_tensors: dict[str, torch.Tensor] = {}
        prefix = f"layers.{layer_idx}"

        for proj_name, shape in (("q_proj.weight", (hidden, hidden)), ("o_proj.weight", (hidden, hidden))):
            raw = torch.randn(shape)
            if block_mode:
                q, s = _quantize_block_fp8(raw, block_size)
            else:
                q, s = _quantize_static_fp8(raw)
            key = f"{prefix}.{proj_name}"
            shard_tensors[key] = q
            shard_tensors[f"{key}_scale_inv"] = s
            total_params += q.numel()

        norm_key = f"{prefix}.norm"
        shard_tensors[norm_key] = torch.randn(hidden, dtype=torch.bfloat16)
        total_params += hidden

        if block_mode:
            for proj_name, shape in (
                ("gate_up_proj.weight", (2 * inter, hidden)),
                ("down_proj.weight", (hidden, inter)),
            ):
                q, s = _quantize_block_fp8(torch.randn(shape), block_size)
                key = f"{prefix}.{proj_name}"
                shard_tensors[key] = q
                shard_tensors[f"{key}_scale_inv"] = s
                total_params += q.numel()
        else:
            gu_q, gu_s = _quantize_static_fp8(torch.randn(num_experts, 2 * inter, hidden), per_expert=True)
            dn_q, dn_s = _quantize_static_fp8(torch.randn(num_experts, hidden, inter), per_expert=True)
            shard_tensors[f"{prefix}.experts.gate_up_proj"] = gu_q
            shard_tensors[f"{prefix}.experts.gate_up_proj_scale_inv"] = gu_s
            shard_tensors[f"{prefix}.experts.down_proj"] = dn_q
            shard_tensors[f"{prefix}.experts.down_proj_scale_inv"] = dn_s
            shard_tensors[f"{prefix}.experts.down_proj_activation_scale"] = torch.tensor(1.0, dtype=torch.float32)
            total_params += gu_q.numel() + dn_q.numel()

        save_file(shard_tensors, os.path.join(dest_dir, shard_name))
        for k in shard_tensors:
            index_weight_map[k] = shard_name

    with open(os.path.join(dest_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_params}, "weight_map": index_weight_map}, f)

    quant_cfg: dict = {"quant_method": "fp8", "fmt": "e4m3"}
    if block_mode:
        quant_cfg["weight_block_size"] = list(block_size)
    with open(os.path.join(dest_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"model_type": "mistral4", "quantization_config": quant_cfg}, f)
    return total_params


def _sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _dequant_device(device: str) -> str:
    """Where the streaming load dequantizes: the CUDA device when the box has one and the load targets it, else the
    CPU, which a host without a GPU reports."""
    return "cuda" if torch.cuda.is_available() and str(device).startswith("cuda") else "cpu"


def _ep_config(ep_ranks: int, num_experts: int) -> EPConfig | None:
    """Rank 0's plan under ``ep_ranks`` expert-parallel ranks, or ``None`` for the whole-checkpoint plan. The split is
    the planner's own: a rank count that does not divide the expert count is refused there."""
    if ep_ranks == 1:
        return None
    config = EPConfig(
        ep_size=ep_ranks,
        stage_world_size=ep_ranks,
        nvlink_domain_size=ep_ranks,
        experts_fsdp_managed=True,
    )
    config.finalize_expert_assignment(num_experts)
    return config


def _build_plans(
    weight_map: dict[str, str],
    model_keys: set[str],
    *,
    ep_config: EPConfig | None,
    ignore_unexpected: tuple[str, ...] = (),
) -> list[WeightPlan]:
    """The plans ``weight_map`` loads into ``model_keys``: the whole checkpoint at ``ep_config=None``, else one rank's
    expert slice, with the FP8 sidecars the loader consumes itself passed over."""
    return WeightPlanner(ep_config).build(
        weight_map, {key: key for key in weight_map}, model_keys, ignore_unexpected=ignore_unexpected
    )


def _ranged_nbytes(header, plan: WeightPlan) -> int:
    """``header``'s tensor in bytes at the width this plan reads it: whole, or its expert range on the shard dim, at
    the item size the shard stores, off the header alone."""
    shape = list(header.get_shape())
    whole = header_nbytes(header)
    if plan.action != WeightAction.EXPERT_SHARD:
        return whole
    shape[plan.shard_dim] = plan.shard_end - plan.shard_start
    return math.prod(shape) * (whole // math.prod(header.get_shape()))


def _plan_wire_bytes(model_path: str, weight_map: dict[str, str], plans: Sequence[WeightPlan]) -> int:
    """Bytes a load of ``plans`` pulls off disk at the width the checkpoint stores them: each plan's own key over its
    expert range, every fan-in sibling, and the ``_scale_inv`` of an FP8 weight, sliced the way the loader slices it."""
    total = 0
    with ExitStack() as stack:
        handles: dict[str, object] = {}

        def handle(shard_file: str):
            reader = handles.get(shard_file)
            if reader is None:
                reader = handles[shard_file] = stack.enter_context(
                    safe_open(os.path.join(model_path, shard_file), framework="pt")
                )
            return reader

        for plan in plans:
            for disk_key in plan.disk_keys:
                header = handle(weight_map[disk_key]).get_slice(disk_key)
                total += _ranged_nbytes(header, plan)
                scale_key = f"{disk_key}{FP8_SCALE_SUFFIX}"
                scale_file = weight_map.get(scale_key)
                if scale_file is None or header.get_dtype() != FP8_HEADER_DTYPE:
                    continue
                scale_slice = handle(scale_file).get_slice(scale_key)
                if plan.action != WeightAction.EXPERT_SHARD:
                    total += scale_slice[...].nbytes
                    continue
                total += slice_scale_for_expert_shard(
                    scale_slice,
                    scale_key,
                    shard_dim=plan.shard_dim,
                    shard_start=plan.shard_start,
                    shard_end=plan.shard_end,
                    shard_total=plan.shard_total,
                ).nbytes
    return total


def _run_baseline(
    fp8_dir: str,
    build_shell,
    *,
    device: str,
    block_mode: bool,
    scratch_dir: str,
    ep_config: EPConfig | None,
) -> tuple[float, float, float, int, dict[str, str], dict[str, int], int]:
    bf16_dir = os.path.join(scratch_dir, "converted_bf16")
    if os.path.exists(bf16_dir):
        shutil.rmtree(bf16_dir)
    rules = block_fp8_rules if block_mode else static_fp8_rules

    t0 = time.perf_counter()
    run_dequant_conversion(fp8_dir, bf16_dir, tool="bench_baseline_fp8", rules=rules)
    t_convert = time.perf_counter() - t0
    disk_written = _dir_bytes(bf16_dir)

    bf16_wmap = resolve_checkpoint_weights(bf16_dir).weight_map
    with torch.device("meta"):
        model = build_shell()
    model_keys = set(model.state_dict().keys())
    plans = _build_plans(bf16_wmap, model_keys, ep_config=ep_config)
    wire_bytes = _plan_wire_bytes(bf16_dir, bf16_wmap, plans)

    _sync_device(device)
    t1 = time.perf_counter()
    loader = SafetensorsWeightLoader(bf16_dir, bf16_wmap, device=device, streaming_fp8=False)
    loader.load_into_model(model, plans, dtype=torch.bfloat16)
    _sync_device(device)
    t_load = time.perf_counter() - t1

    digests = _model_digest(model)
    stats = loader.stats.to_dict()
    shutil.rmtree(bf16_dir)
    return t_convert + t_load, t_convert, t_load, disk_written, digests, stats, wire_bytes


def _run_streaming(
    fp8_dir: str,
    build_shell,
    *,
    device: str,
    block_size: tuple[int, int] | None,
    ep_config: EPConfig | None,
) -> tuple[float, dict[str, str], dict[str, int], int]:
    fp8_wmap = resolve_checkpoint_weights(fp8_dir).weight_map
    with torch.device("meta"):
        model = build_shell()
    model_keys = set(model.state_dict().keys())
    plans = _build_plans(fp8_wmap, model_keys, ep_config=ep_config, ignore_unexpected=FP8_SIDECAR_IGNORE_PATTERNS)
    wire_bytes = _plan_wire_bytes(fp8_dir, fp8_wmap, plans)

    loader = SafetensorsWeightLoader(fp8_dir, fp8_wmap, device=device, fp8_block_size=block_size, streaming_fp8=True)
    _sync_device(device)
    t0 = time.perf_counter()
    loader.load_into_model(model, plans, dtype=torch.bfloat16)
    _sync_device(device)
    elapsed = time.perf_counter() - t0
    return elapsed, _model_digest(model), loader.stats.to_dict(), wire_bytes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["static", "block"], default="static", help="FP8 scale layout to benchmark")
    p.add_argument("--layers", type=int, default=4, help="Synthetic transformer layers")
    p.add_argument("--hidden", type=int, default=1024, help="Synthetic hidden size")
    p.add_argument("--inter", type=int, default=512, help="Synthetic MoE/MLP intermediate size")
    p.add_argument("--experts", type=int, default=16, help="Synthetic routed experts per layer (static mode)")
    p.add_argument("--block_size", type=int, default=128, help="Square FP8 block size (block mode)")
    p.add_argument("--repeats", type=int, default=3, help="Measured repeats per side")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--ep_ranks",
        type=int,
        default=1,
        help="Plan as this many expert-parallel ranks and load rank 0, so the figures are what one GPU moves",
    )
    p.add_argument("--json_out", default=None, help="Optional path to write JSON benchmark summary")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    block_mode = args.mode == "block"
    block_size = (args.block_size, args.block_size) if block_mode else None
    if args.ep_ranks < 1:
        raise SystemExit(f"--ep_ranks must be at least 1, got {args.ep_ranks}.")
    if block_mode and args.ep_ranks > 1:
        raise SystemExit(
            f"--ep_ranks {args.ep_ranks} shards the fused 3-D expert banks, and --mode block's synthetic layer holds "
            f"none: its MLP weights are dense. Run --mode static, or --ep_ranks 1."
        )
    ep_config = _ep_config(args.ep_ranks, args.experts)
    experts_per_rank = args.experts // args.ep_ranks
    dequant_device = _dequant_device(args.device)

    with tempfile.TemporaryDirectory(prefix="opt_mistral_bench_") as tmpdir:
        fp8_dir = os.path.join(tmpdir, "fp8_checkpoint")
        total_params = _build_synthetic_fp8_checkpoint(
            fp8_dir,
            num_layers=args.layers,
            hidden=args.hidden,
            inter=args.inter,
            num_experts=args.experts,
            block_mode=block_mode,
            block_size=(args.block_size, args.block_size),
            seed=args.seed,
        )
        bf16_gib = (total_params * 2) / (1024**3)
        fp8_disk_bytes = _dir_bytes(fp8_dir)

        def build_shell():
            return _SyntheticMistralModel(
                args.layers, args.hidden, args.inter, experts_per_rank, block_mode=block_mode
            )

        baseline_totals, baseline_converts, baseline_loads = [], [], []
        streaming_totals = []
        baseline_disk_written = 0
        baseline_digests = None
        streaming_digests = None
        baseline_stats = None
        streaming_stats = None
        wire_bytes_streaming = 0
        wire_bytes_baseline = 0

        for rep in range(args.repeats):
            b_tot, b_conv, b_load, b_disk, b_dig, b_stats, b_wire = _run_baseline(
                fp8_dir,
                build_shell,
                device=args.device,
                block_mode=block_mode,
                scratch_dir=tmpdir,
                ep_config=ep_config,
            )
            s_tot, s_dig, s_stats, s_wire = _run_streaming(
                fp8_dir, build_shell, device=args.device, block_size=block_size, ep_config=ep_config
            )

            if baseline_digests is None:
                baseline_digests = b_dig
            if streaming_digests is None:
                streaming_digests = s_dig
            if baseline_stats is None:
                baseline_stats = b_stats
                wire_bytes_baseline = b_wire
            if streaming_stats is None:
                streaming_stats = s_stats
                wire_bytes_streaming = s_wire
            assert b_dig == s_dig, f"SHA-256 bit-identity check FAILED on repeat {rep}"
            assert b_dig == baseline_digests, "the baseline's digests drifted between repeats"
            assert s_dig == streaming_digests, "the streaming side's digests drifted between repeats"
            assert b_stats == baseline_stats, "the baseline's accounting drifted between repeats"
            assert s_stats == streaming_stats, "the streaming side's accounting drifted between repeats"

            baseline_totals.append(b_tot)
            baseline_converts.append(b_conv)
            baseline_loads.append(b_load)
            streaming_totals.append(s_tot)
            baseline_disk_written = b_disk

        if args.ep_ranks == 1:
            assert wire_bytes_baseline == 2 * total_params, (
                f"the BF16 baseline reads {wire_bytes_baseline} bytes but 2 * total_params is {2 * total_params}"
            )
        assert wire_bytes_streaming > 0, "a streaming load of FP8 weights moves no bytes"
        measured_h2d = streaming_stats["h2d_bytes"]
        if measured_h2d:
            assert measured_h2d == wire_bytes_streaming, (
                f"the loader counted {measured_h2d} host-to-device bytes where the plan set reads "
                f"{wire_bytes_streaming}: the wire accounting and the checkpoint disagree"
            )
        wire_bytes_source = "loader_stats" if measured_h2d else "plan_arithmetic"

        base_med = statistics.median(baseline_totals)
        stream_med = statistics.median(streaming_totals)
        speedup = base_med / stream_med
        base_gib_s = bf16_gib / base_med
        stream_gib_s = bf16_gib / stream_med
        all_digests_sha = hashlib.sha256(json.dumps(streaming_digests, sort_keys=True).encode("utf-8")).hexdigest()

        summary = {
            "mode": args.mode,
            "device": args.device,
            "repeats": args.repeats,
            "seed": args.seed,
            "ep_ranks": args.ep_ranks,
            "dequant_device": dequant_device,
            "total_params": total_params,
            "bf16_gib": round(bf16_gib, 4),
            "fp8_checkpoint_mib": round(fp8_disk_bytes / (1024**2), 2),
            "baseline_extra_disk_mib": round(baseline_disk_written / (1024**2), 2),
            "streaming_extra_disk_mib": 0.0,
            "baseline_median_s": round(base_med, 4),
            "baseline_convert_median_s": round(statistics.median(baseline_converts), 4),
            "baseline_load_median_s": round(statistics.median(baseline_loads), 4),
            "streaming_median_s": round(stream_med, 4),
            "streaming_rep_s": [round(elapsed, 4) for elapsed in streaming_totals],
            "speedup": round(speedup, 3),
            "baseline_gib_per_s": round(base_gib_s, 3),
            "streaming_gib_per_s": round(stream_gib_s, 3),
            "h2d_wire_bytes_streaming": wire_bytes_streaming,
            "h2d_wire_bytes_baseline_bf16": wire_bytes_baseline,
            "wire_bytes_source": wire_bytes_source,
            "wire_saving_pct": round(100.0 * (1.0 - wire_bytes_streaming / wire_bytes_baseline), 2),
            "staging_bytes": streaming_stats["staging_bytes"],
            "dequant_bytes": streaming_stats["dequant_bytes"],
            "fp8_streamed": streaming_stats["fp8_streamed"],
            "tensors_verified": len(streaming_digests or {}),
            "sha256_bit_identical": True,
            "combined_sha256": all_digests_sha,
        }

        print(json.dumps(summary, indent=2))
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
