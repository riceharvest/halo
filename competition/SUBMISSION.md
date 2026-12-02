# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep2
- Best-use tracks: none
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

Two bit-exact bodies of work for gpt-oss-20b on one node: neither changes the rows a step trains, the losses it
reaches, or the weights a server ends up serving.

**Weight sync** (`halo/weight_sync/`, `halo/trainers/grpo/rollout/weight_push.py`), which the
`gpt-oss-20b-weight-sync-ep2` row measures in seconds per push. The EP/FSDP2 push forwards a tensor it already owns
— a gather's fresh destination, a materialized DTensor, a folded LoRA bank — with `owned=True`, so the client stops
snapshotting it: one redundant full-model HBM copy per push is gone, about 42 GB of bf16 weights split over the two EP
ranks. Chunk staging packs into a reusable double-buffered arena on a dedicated pack stream, so chunk k packs while
chunk k-1 broadcasts; the packed wire alternates its NCCL streams from chunk to chunk and waits on that stream's own
event instead of syncing an idle one; the snapshot sync between chunks is skipped while an update is open; and
`wait_for_calls` wakes on a condition variable instead of polling.

**SFT step time** (`halo/kernels/moe_route_sort.py`, `halo/kernels/grouped_mm.py`,
`halo/models/gradient_checkpointing_plan.py` and its callback), measured by the `gpt-oss-20b-sft-ep2` row in
tokens/s/GPU. 256-slot tiles cut the bitonic sort's register pressure 4x and keep every SM100 SM fed. `grouped_mm`
saves `mat_a` or `mat_b` only when the other operand's gradient needs it, freeing expert-MLP activation memory at the
`batch: max` points of the sweep. The checkpointing plan gains an `adaptive` mode, on by default, that un-checkpoints
the cheapest measured layer calls per rank instead of every k-th layer, and prices a layer that runs more than once
per forward by its passes.

## Result

tokens/s/GPU, seed 42, on `gpt-oss-20b-sft-ep2`: gpt-oss-20b full SFT, `expert_parallel_size` 2 on 2 GPUs, UltraChat
packed causal rows, batch 1 and `batch: max` at each of 1k, 2k, 4k, 8k, 16k and 32k, 25 steps, throughput over steps
6 to the end. Nothing is measured yet on a Hopper or Blackwell node, so `result.baseline`, `result.value`,
`result.repeats`, `result.points`, `run.hardware` and `run.minutes` are empty in the manifest rather than estimated.
The weight-sync numbers would come from `gpt-oss-20b-weight-sync-ep2`, category `weight-sync`: described here, not
handed in, because one submission is judged in one category.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 1024x1
```

Two GPUs on one node, run in a checkout of `base_commit` and in this branch, each with its own `--root`: the last line
of both starts with `REFERENCE_RESULT` and must hold the same `batch_digests_sha256`. The full sweep is
`compare.py run gpt-oss-20b-sft-ep2 --base 3a2f14ed`, then `compare.py report`; the weight-sync path is reproduced
with `gpt-oss-20b-weight-sync-ep2`, whose notes start the vLLM server and score the pushes by adding `--sync` to
`rl_metrics.py`.

## What it builds on

Nothing beyond Halo itself: both changes are new code here, and the packed broadcast they extend was already in Halo's
base commit, vendored from vLLM v0.18.0 (Apache-2.0).

## Limits

The judged row pins `gradient_checkpointing: false`, so the adaptive plan is refused there and does not move it; it
pays off in recipes that enable checkpointing on packed rows. Double buffering keeps up to two 1 GiB pack arenas per
rank resident where one chunk buffer came and went, so a rank already at its memory ceiling gains nothing from it. The
weight-sync changes only shorten the push of a GRPO online run; SFT does not push weights.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
