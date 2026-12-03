#!/usr/bin/env python3
"""Local measurement for opt-gpt-oss: what each chunking policy buys on the weight-sync row's own model.

The packed-wire signature is ``(dtype, shape, nbytes)`` per member **in wire order**, and the engine re-derives it at
``/init_weight_transfer_engine``, so the streamed push may only cut contiguous chunks. This script measures the three
policies :func:`halo.weight_sync.chunking.plan_chunks` implements on gpt-oss-20b's parameter list:

* ``greedy`` — what the push does today (next-fit in wire order);
* ``contiguous-optimal`` — the fewest contiguous chunks, by dynamic programming: the ceiling for any policy that may
  not reorder, so ``greedy`` beating it would be a bug and ``greedy`` matching it means chunk *count* is already
  maxed out in wire order;
* ``sorted-desc`` — largest first, which reorders, and is therefore not a plan the streamed push can send.

It also reports a bandwidth-model makespan: every chunk must cross the fabric, so a partition's makespan is the
largest chunk's bytes over the busiest owner's share. That is the number the Hall of Fame's 40-chunk / 65.02 ms layout
beats, and it moves with *balance*, not only with count.

This is a local measurement of a partition, not a competition receipt: nothing here transfers a weight.

Usage:
    python scripts/benchmarks/opt_gptoss_chunk_policy.py
    python scripts/benchmarks/opt_gptoss_chunk_policy.py --budget-mib 1536 --owners 2 --json-out /tmp/chunks.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.weight_sync.chunking import (  # noqa: E402
    CHUNK_POLICIES,
    chunk_fill_ratios,
    plan_chunks,
)

MIB = 2**20


#: gpt-oss-20b's geometry. ``GptOssConfig()``'s defaults are the 120b release, so the row's model is named here
#: rather than taken from them: 24 layers of 32 experts, hidden 2880, untied embeddings, bf16 on the wire.
GPT_OSS_20B = {
    "num_hidden_layers": 24,
    "hidden_size": 2880,
    "intermediate_size": 2880,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "num_local_experts": 32,
    "vocab_size": 201088,
}


def gpt_oss_members(geometry: dict, *, bytes_per_param: int = 2) -> list[tuple[str, int]]:
    """gpt-oss's parameters in the order a push walks them, as ``(name, nbytes)``.

    The shapes come from the config alone, so no weights are needed: this is the member list the chunker sees. A
    tied embedding is one member, and a quantized release would add one ``_scale_inv`` member per FP8 block weight —
    both would change the count, never the shape of the argument.
    """
    hidden = geometry["hidden_size"]
    head_dim = geometry["head_dim"]
    kv_heads = geometry["num_key_value_heads"]
    experts = geometry["num_local_experts"]
    moe_inter = geometry["intermediate_size"]
    vocab = geometry["vocab_size"]
    members: list[tuple[str, int]] = [("model.embed_tokens.weight", vocab * hidden * bytes_per_param)]
    for layer in range(geometry["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        members += [
            (f"{prefix}.self_attn.q_proj.weight", hidden * hidden * bytes_per_param),
            (f"{prefix}.self_attn.k_proj.weight", kv_heads * head_dim * hidden * bytes_per_param),
            (f"{prefix}.self_attn.v_proj.weight", kv_heads * head_dim * hidden * bytes_per_param),
            (f"{prefix}.self_attn.o_proj.weight", hidden * hidden * bytes_per_param),
            (f"{prefix}.mlp.router.weight", experts * hidden * bytes_per_param),
            (f"{prefix}.input_layernorm.weight", hidden * bytes_per_param),
            (f"{prefix}.post_attention_layernorm.weight", hidden * bytes_per_param),
        ]
        members += [
            (f"{prefix}.mlp.experts.gate_up_proj", experts * 2 * moe_inter * hidden * bytes_per_param),
            (f"{prefix}.mlp.experts.down_proj", experts * moe_inter * hidden * bytes_per_param),
            (f"{prefix}.mlp.experts.gate_up_proj_bias", experts * 2 * moe_inter * bytes_per_param),
            (f"{prefix}.mlp.experts.down_proj_bias", experts * moe_inter * bytes_per_param),
        ]
    members.append(("model.norm.weight", hidden * bytes_per_param))
    members.append(("lm_head.weight", vocab * hidden * bytes_per_param))
    return members


def busiest_owner_gib(chunks: list[list[int]], members: list[tuple[str, int]], *, owners: int) -> float:
    """Bytes the busiest owner sends, in GiB. Every chunk must cross once, and pipelined owners split its bytes.

    Reported as a *relative* index rather than milliseconds: the fabric rate is the row's own 3-GPU node, which this
    box does not have, so an absolute time here would be invented. The index says which partition is better, which is
    the whole question.
    """
    per_owner = [0.0] * owners
    for index, chunk in enumerate(chunks):
        size = sum(members[member][1] for member in chunk)
        per_owner[index % owners] += size / 2 if owners > 1 else size
    return max(per_owner) / 2**30


def main(args: argparse.Namespace) -> int:
    members = gpt_oss_members(GPT_OSS_20B)
    total = sum(nbytes for _, nbytes in members)
    budget = args.budget_mib * MIB
    print(  # noqa: T201
        f"gpt-oss-20b: {len(members)} members, {total / 2**30:.2f} GiB, budget {args.budget_mib} MiB, "
        f"{args.owners} owners"
    )
    report = {"members": len(members), "total_bytes": total, "budget_mib": args.budget_mib, "owners": args.owners}
    baseline_owner = None
    for policy in CHUNK_POLICIES:
        chunks = plan_chunks(members, budget=budget, policy=policy)
        fills = chunk_fill_ratios(members, chunks, budget)
        out_of_order = policy == "sorted-desc"
        busiest = busiest_owner_gib(chunks, members, owners=args.owners)
        baseline_owner = baseline_owner if baseline_owner is not None else busiest
        report[policy] = {
            "chunks": len(chunks),
            "mean_fill": round(sum(fills) / len(fills), 4),
            "min_fill": round(min(fills), 4),
            "busiest_owner_gib": round(busiest, 3),
            "makespan_index": round(busiest / baseline_owner, 4) if baseline_owner else 1.0,
            "sends_in_wire_order": not out_of_order,
        }
        print(  # noqa: T201
            f"{policy:20s} {len(chunks):3d} chunks · mean fill {sum(fills) / len(fills):.3f} · "
            f"min fill {min(fills):.3f} · busiest owner {busiest:.2f} GiB"
            f"{'' if not out_of_order else '  (reorders: not a plan the streamed push can send)'}"
        )
    greedy = report["greedy"]["chunks"]
    optimal = report["contiguous-optimal"]["chunks"]
    report["greedy_is_contiguous_optimal"] = greedy == optimal
    print(  # noqa: T201
        f"greedy == contiguous-optimal: {report['greedy_is_contiguous_optimal']} "
        f"({greedy} vs {optimal} chunks), so chunk count in wire order is already at its ceiling"
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json_out}")  # noqa: T201
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--budget-mib", type=int, default=1024, help="packed buffer size; the Hall of Fame's layout used 1 GiB"
    )
    parser.add_argument("--owners", type=int, default=2, help="how many owners split each chunk's broadcast")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
