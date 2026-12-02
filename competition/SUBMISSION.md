# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference rows (optimization tracks): `nemotron-3.5-lightning-sft-ep8`, the row `run.command` names, and
  `nemotron-3.5-lightning-sft-lora-ep8`. Both run the same `_grouped_chunk_scan` over the same release weights and
  neither change moves the scan's numbers, so either row measures this work. Neither row is measured yet.
- Best-use tracks: none
- Team lead: <!-- @github-handle, to be filled by the participant -->
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

Four changes under `halo/`, each of them in a code path the base commit already runs.

1. **Head-first batched-GEMM Mamba-2 chunk scan** (`halo/models/families/nemotron_h.py`, `_grouped_chunk_scan`).
   Head and group axes now come before the chunk position, so every state contraction is a direct batched matmul.
   Upstream's `G.repeat_interleave(heads_per_group, dim=-1)`, its `L.permute` and einsum's internal transposes are
   gone. Each of those two intermediates is `heads * state * 4` bytes a position, 256 MiB per Mamba layer at 8k tokens
   and 512 MiB at 16k, and the base holds both live while it builds their product. Geometry read from the release's
   own `config.json`: 64 `mamba_num_heads`, `mamba_head_dim` 64, `n_groups` 8, `ssm_state_size` 128, `chunk_size` 128,
   across 23 Mamba-2 layers of 52.
2. **Copy-free document batches** (`_scan_documents`, `_unpadded_batch`, `_padded_stack`). A packed row's documents
   are scanned where they sit: a batch of one document is `unsqueeze(0)` rather than a stack, and a row of equal-width
   documents is one batched pass over the row's own storage instead of a stack of every document plus an unscatter
   `cat` of their outputs.
3. **Greedy adaptive gradient checkpointing** (`halo/callbacks/gradient_checkpointing_plan.py`,
   `halo/models/gradient_checkpointing_plan.py`, `gradient_checkpointing_plan: adaptive`): one fully checkpointed step
   is measured, then the plan checkpoints the layers whose recompute buys the most, per layer and one plan per rank,
   while the predicted peak stays inside the device budget, instead of checkpointing every layer or none of them.
4. **SM100 256-slot `moe_route_sort`** (`halo/kernels/moe_route_sort.py`) and a **`grouped_mm` saved-tensor guard**
   (`halo/kernels/grouped_mm.py`). 256-slot tiles fill Blackwell's 148 SMs at a quarter of the bitonic sort's register
   pressure; the backward keeps only the operand whose gradient it is asked for.

Changes 1 and 2 move no bit: the same values, in the same order, through the same reductions. Change 3 changes which
layers recompute, not what they compute. Change 4's routing decision per token is unchanged; only where equal-key
tokens sit inside a tile changes, and the scatter back is exact.

## Result

The judged points are not measured yet. `run.command`, `result`, `run.hardware`, `run.minutes` and the sequence-length
sweep are empty in `submission.yaml`, and nothing below stands in for them.

What is measured, on CPU, against this branch's base commit `db5cca3f` in the same job, medians of three runs on the
model's own Mamba-2 layer (64 heads, head_dim 64, 8 groups, state 128, chunk 128):

- The head-first scan equals the base commit's scan bitwise (`torch.equal`, max absolute difference `0.000e+00`) at
  1k and at 4k tokens, forward and backward, and is 1.37x and 1.29x faster there.
- The copy-free document batches equal the stack-and-unscatter path bitwise on eight row layouts: one row of equal
  widths, two rows, one document per width, skewed, several rows, sixteen short documents, one long document, and
  one-token documents, forward and backward, gradients included (`0.000e+00`).

## How to reproduce

```bash
# run.command is empty until the GPU sweep below has run. It will be the reference row's own driver, inside the
# Halo image, from a clean checkout on one 8-GPU node:
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8
```

`compare.py run` measures `base_commit` and this branch in one job with the same seed and data, and `compare.py
report` prints the block that fills `result`. GPUs: 8, one node. Hardware and minutes: pending.

## What it builds on

`huggingface/transformers#48978`, whose Mamba-2 SSD chunk scan is the algebra the base commit's
`halo/kernels/mamba2_ssd.py` and this branch's head-first rewrite both compute. Nothing else: the base commit's own
`moe_route_sort` kernel and Halo's benchmark kit are Halo's, not anyone else's.

## Limits

- A run whose rows hold one document (no packing, no padding-free) sees only change 1; the document-batch change
  applies to multi-document rows.
- The 256-slot sort is tuned for Blackwell's 148 SMs; on Hopper it is a smaller win, not measured here.
- The adaptive plan reads its budget from the first step it measures, so a run whose memory shape differs from that
  step plans from that reading only.
- Everything here is CPU-measured. No GPU step-time point exists yet, so this submission is not yet judgeable on
  `result`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD: not recorded yet -->
