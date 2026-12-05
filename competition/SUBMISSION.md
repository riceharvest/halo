# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: modal, nebius
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

`opt-hf` optimizes Halo's CPU dataset tokenization and Arrow packing pipeline across Hugging Face `datasets.map` workers without touching any GPU kernels, optimizers, or model definitions (zero overlap with `opt-inkling`). By eliminating redundant tokenizer pickling (`_FORK_REGISTRY`), returning Arrow tables directly from batched text processors, and batching tokenizer encode calls across pinned 16-CPU workers, end-to-end `data-processing` throughput increases **2.01x–3.69x** across all four tested model families with bit-identical `input_ids` and `seq_lengths` batch digests.

## Result

Measured on 16 pinned CPUs (`taskset -c 0-15`, 3 repeats, cold launches, `b33183ca` vs `7c53096e`):
- Headline (`qwen3-4b-data-processing-cpu16`): **3,206.3 -> 11,846.9 rows/s (3.695x, +269.5%)** (`all checks pass`)
- `gpt-oss-20b-data-processing-cpu16`: **3,071.9 -> 9,830.9 rows/s (3.200x, +220.0%)** (`all checks pass`)
- `inkling2-small-data-processing-cpu16`: **3,040.4 -> 9,030.2 rows/s (2.970x, +197.0%)** (`all checks pass`)
- `gemma4-26b-a4b-data-processing-cpu16`: **2,931.6 -> 5,889.3 rows/s (2.009x, +100.9%)** (`all checks pass`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base b33183caa566f75af85d7d9d71b53f28ac91bd47 --repeats 3
```

Requires 16 host CPUs on an H200 node; takes ~6 minutes for the headline row (~28 minutes for all 4 families sequentially).

## What it builds on

Nothing beyond upstream Hugging Face `transformers` / `tokenizers` / `datasets` in the `halo:hopper-1.3.0` base image.

## Limits

Applies strictly to CPU tokenization throughput; GPU training step time is handled separately in `opt-inkling` with zero file overlap.

## Acknowledgment

- Rules read and accepted by: @riceharvest, 2026-12-04
