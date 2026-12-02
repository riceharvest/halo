# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`, the kit's one-GPU Muse Glimmer LoRA row,
  which `base_commit` carries. It names the shape `run.command` launches and the head the change targets; the
  recorded points are still `scripts/benchmarks/opt_meta_bench.py`'s, as section 2 and 3 of the manifest say, so this
  is not a `compare.py` measurement.
- Best-use tracks: none
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

Muse Glimmer (30B, 202k vocabulary) and Muse Spark both apply `final_logit_softcapping=20.0` before the loss.
Halo's fused linear cross-entropy already carries that softcap inside Liger's kernel, but the fused-loss forward
refused every softcapped model, so each Muse SFT step materialized the whole `[B*S, vocab]` logits plane. The
refusal is gone, the fused loss passes the softcap through to the kernel and slices the head weight for
vocabulary cuts, and both Muse family specs default to the fused path. Fused, though, Liger still divided every step
into `cdiv(V, H)` chunks whatever the row length, because its `chunk_mem_const` default of 1 is a memory floor rather
than a size: 32 passes over Glimmer's 202,048 × 4096 head at 1k and at 32k alike, each re-reading the whole weight and
its fp32 gradient. Halo now resolves that constant from its own logits budget, `fused_logit_chunk_rows` (the bytes the
chunked fallback already holds, one plane in the input dtype, so four times the rows) and `resolve_chunk_mem_const`,
which binary-searches the largest constant whose chunk stays inside it and keeps Liger's floor where that floor is
already wider. The head is read once at 1k and 2k and 2, 4, 8 and 16 times at 4k, 8k, 16k and 32k. Two smaller changes
ride along: the `moe_route_sort` block tile drops from 1024 to 256 slots, which fills all 148 SMs on Blackwell and cuts
the per-block bitonic sort's register pressure by 4x, and Halo's per-layer greedy adaptive gradient-checkpointing plan
is now wired to the trainer's `gradient_checkpointing_plan`, so a step that fits its memory budget leaves its cheapest
layers un-checkpointed instead of recomputing every one.

## Result

Peak allocated GPU memory of one SFT step, on one B200, on a scaled Muse Glimmer in the release layout
(16 text layers, hidden 4096, 202k vocabulary, `final_logit_softcapping=20.0`), batch 1, bf16, SDPA, full
gradient checkpointing on both arms, mean of 5 timed steps after 3 warm-up steps, data seed 1234, model seed 42.
The baseline is the materialized logits plane, which is all `base_commit` can do for a softcapped model; the
value is the fused kernel. The loss does not move: the worst delta between the two arms over the measured points
is 1.53e-05, Liger recomputing the same logits in chunks.

| sequence length | baseline | with the change | cut |
|---|---|---|---|
| 8k, batch 1 | 36.3 GiB | 21.5 GiB | −41% |
| 16k, batch 1 | 62.6 GiB | 25.3 GiB | −60% |
| 32k, batch 1 | 115.5 GiB | 34.1 GiB | −70.5% (−81.4 GiB) |

## How to reproduce

```bash
python scripts/training/sft.py examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml \
  --use_liger_kernel=true --packing=true --max_length=16384 \
  --per_device_train_batch_size=1 --gradient_accumulation_steps=1 \
  --max_steps=8 --warmup_steps=0 --seed=1234 --save_strategy=no --report_to=none \
  --enable_efficiency_metrics=true --output_dir=/tmp/opt-meta-repro
```

One B200, one process, the public `meta-models/Muse-Glimmer-30B` checkpoint under the LoRA recipe this branch ships
at `base_commit`. Every override is a key that recipe or its config class already declares, so the same line runs on
`base_commit` and on this branch. Both sides print the trainer's per-step `step_time_seconds` and
`peak_allocated_gb` from `EfficiencyCallback`, at a packed 16384-token row, batch 1, for eight steps. What moves
between the two sides is the loss path, not the command. On `base_commit` the Muse family spec installs only the
scoped Liger cross-entropy, so the `[B*S, vocab]` plane is materialized on every step. On this branch the same
`--use_liger_kernel=true` resolves to the fused loss, which never builds it. `--packing=true` is what fixes the row
shape: an unpacked chat batch pads to its longest row, so `--max_length` alone would only cap the length.

The table above comes from `scripts/benchmarks/opt_meta_bench.py` (`--sweep-all` for all twelve points), which builds
a scaled Muse Glimmer in the release layout. `base_commit` does not carry that file, so it is not `run.command`: the
judges' rerun on the base commit would stop before it measured anything. The peaks are the scaled model's, and the
fused arm needs a checkout that has the change. A rerun of `run.command` therefore prints the 30B checkpoint's own
numbers, not the table's. `run.minutes` is null: no timed run of `run.command` on the judging host.

## What it builds on

Nothing from another team. The fused path uses Halo's existing Liger-Kernel integration
([linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel)), which is a dependency of Halo rather than
reused work from another submission.

## Limits

- This manifest holds batch-1 points at 8k, 16k and 32k, measured on the scaled model. `run.command` reruns one of
  them, 16k, on the 30B checkpoint, and the largest-batch shapes are missing entirely, where `sft-step-time` asks
  for 1k, 2k, 4k, 8k, 16k and 32k at batch 1 and at the largest batch that fits.
- The three points above were measured before the Liger chunk budget landed, and the budget's transient logits plane
  is wider than the older narrow chunk: 0.75 GiB at the widest chunk against roughly 0.1, 0.2 and 0.4 GiB at 8k, 16k
  and 32k. That plane sits inside the 1 GiB the chunked fallback already holds, but the peaks recorded here may read
  up to about 0.7 GiB higher on this branch.
- The pass counts the budget buys (1, 1, 2, 4, 8, 16 at 1k to 32k) are arithmetic over Liger's own chunk sizing, and
  `tests/cpu/model_loading/test_liger_flce_chunk_budget.py` pins them at both the Glimmer and the Gemma head. The step
  time they save is not measured here; this host has no GPU.
- Measured on B200 only, at batch 1, in bf16. Muse Spark has no measured point; it gets the same fused path but
  the saving there is the logits plane of an 816B-parameter MoE, which we did not run.
- The adaptive checkpointing plan and the 256-slot route-sort tile are part of the branch but are not in these
  numbers: `opt_meta_bench.py` builds its own model with full checkpointing and runs no MoE routing, so the
  benchmark measures the fused loss alone. No adaptive-GC or tile number is claimed.
- The 256-slot tile is unconditional, not gated on the architecture, and Hopper is untested: on H100 the same
  tile applies.
- The fused arm is a Triton kernel and needs CUDA. On CPU, or where Triton is unavailable, the unfused loss stays.
- The win scales with the vocabulary and the sequence length, since it removes the `[B*S, vocab]` plane; at 1k it
  is small.
- The benchmarked model is a scaled Muse Glimmer in the release layout, not the 30B checkpoint itself.
- Results are ranked per GPU type, and only B200 was measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
