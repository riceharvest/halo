# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: none
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

A bit-exact weight push for gpt-oss-20b on one node: a step trains the same rows and reaches the same loss, and the
server ends up serving the weights the trainer holds.

**Weight sync** (`halo/weight_sync/`, `halo/trainers/grpo/rollout/weight_push.py`), which the
`gpt-oss-20b-weight-sync-ep2` row scores. A tensor the EP/FSDP2 push already owns — a collective gather's fresh
destination, a materialized DTensor, a folded LoRA bank — now goes out with `owned=True`, so the client stops
snapshotting it and one redundant full-model HBM copy per push is gone, about 42 GB of bf16 weights. Chunk staging
packs into a reusable double-buffered arena on a dedicated pack stream, so chunk k packs while chunk k-1 broadcasts;
the packed wire alternates its NCCL streams from chunk to chunk and waits on that stream's own event instead of
syncing an idle one; the snapshot sync between chunks is skipped while an update is open; a chunk's layout is planned
once per chunk signature and reused, so a repeated chunk costs a dict lookup and concatenates in its members' dtype
rather than byte by byte; and `wait_for_calls` wakes on a condition variable instead of polling.

The branch also carries SFT step-time work (`halo/kernels/moe_route_sort.py`, `halo/kernels/grouped_mm.py`,
`halo/models/gradient_checkpointing_plan.py` and its callback), measured by the `gpt-oss-20b-sft-ep2` row. It is
described in the manifest and is not what `result` reports.

## Result

Seconds per weight push, on `gpt-oss-20b-weight-sync-ep2`: online GRPO on gpt-oss-20b, `expert_parallel_size` 2 on
the trainer GPUs with the vLLM server beside them on GPU 0, 3 GPUs in one node, 20 steps, the median of Halo's push
span over steps 3 to 20 with step 1's push and the model-load line reported apart. Nothing is measured yet on a
Hopper or Blackwell node, so `result.baseline`, `result.value`, `result.repeats`, `result.points`, `run.hardware` and
`run.minutes` are empty in the manifest rather than estimated.

## How to reproduce

Start the row's vLLM server on GPU 0, in either form `compare.py run gpt-oss-20b-online-grpo-ep2` prints, and wait
for its `/health` to answer. Then, on GPUs 1 and 2:

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=<empty dir>
```

`<empty dir>` is new or empty and sits outside the checkout. Score the pushes with `rl_metrics.py`, whose `--sync`
makes every step's push required:

```bash
python scripts/benchmarks/reference/rl_metrics.py grpo-online <empty dir> --config scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --gpus 3 --sync --log <empty dir>/log/run.log --out <empty dir>/result.json --tree <measured tree>
```

Run both in a checkout of `base_commit` and in this branch, each with its own `--root`, and compare them with
`compare.py rl`.

## What it builds on

Nothing beyond Halo itself: both changes are new code here, and the packed broadcast they extend was already in Halo's
base commit, vendored from vLLM v0.18.0 (Apache-2.0).

## Limits

The payload does not shrink: a step still sends the whole model, so a step whose sampling dominates its push shows no
change. Double buffering keeps up to two 1 GiB pack arenas per rank resident where one chunk buffer came and went, so
a rank already at its memory ceiling gains nothing from it. Only the push of an online GRPO step is shortened; SFT
does not push weights.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
