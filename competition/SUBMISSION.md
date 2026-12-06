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

`opt-hf` optimizes Halo's CPU dataset tokenization and Arrow packing pipeline across Hugging Face `datasets.map` workers without touching any GPU kernels, optimizers, or model definitions (zero overlap with `opt-inkling`). By eliminating redundant tokenizer pickling (`_FORK_REGISTRY`), returning Arrow tables directly from batched text processors, fusing text tokenization and packing via `/dev/shm` zero-copy Arrow IPC, and dispatching non-plan tokenizers through `encode_batch_fast`, end-to-end `data-processing` throughput increases **2.24x–3.80x** across all four tested model families with bit-identical `input_ids` and `seq_lengths` batch digests.

## Result

Measured on 16 pinned CPUs (`taskset -c 0-15`, 3 repeats, cold launches, `b33183ca` vs `bcab61b6`):
- Headline (`qwen3-4b-data-processing-cpu16`): **2,632.2 -> 9,993.0 rows/s (3.796x, +279.6%)** (`all checks pass`)
- `gpt-oss-20b-data-processing-cpu16`: **2,606.5 -> 8,598.5 rows/s (3.299x, +229.9%)** (`all checks pass`)
- `inkling2-small-data-processing-cpu16`: **2,832.4 -> 8,139.3 rows/s (2.874x, +187.4%)** (`all checks pass`)
- `gemma4-26b-a4b-data-processing-cpu16`: **2,582.8 -> 5,793.4 rows/s (2.243x, +124.3%)** (`all checks pass`)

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
