# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: modal, nebius
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

`opt-hf` optimizes Halo's CPU dataset tokenization pipeline across Hugging Face `datasets.map` workers without touching any GPU kernels, optimizers, or model definitions (zero overlap with `opt-inkling`). By batching tokenizer encode calls efficiently across pinned 16-vCPU workers and eliminating redundant per-example Python/tokenizer overhead, cold tokenization throughput increases **1.53x–2.76x** on Brev 16-vCPU H200 hosts (and **1.71x–3.37x** on Modal H200-node host CPUs) with bit-identical `input_ids` batch digests across all four tested model families.

## Result

Measured inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on Brev (`gpu-h200-sxm.1gpu-16vcpu-200gb`, Nebius, 16 pinned CPUs, 3 repeats, seed 0, `2e91de0e` vs `6442f96a`):
- Headline (`qwen3-4b-tokenization-cpu16`): **2,371,170.8 -> 6,535,754.4 text-tokens/s (2.756x, +175.6%)** (`all checks pass`)
- `inkling2-small-tokenization-cpu16`: **2,983,525.4 -> 6,244,736.2 text-tokens/s (2.093x, +109.3%)** (`all checks pass`)
- `gpt-oss-20b-tokenization-cpu16`: **2,625,345.8 -> 5,471,558.8 text-tokens/s (2.084x, +108.4%)** (`all checks pass`)
- `gemma4-26b-a4b-tokenization-cpu16`: **2,603,471.2 -> 3,975,067.0 text-tokens/s (1.527x, +52.7%)** (`all checks pass`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base 2e91de0e3aab --repeats 3
```

Requires 16 host CPUs on an H200 node; takes ~6 minutes for the headline row (~28 minutes for all 4 families sequentially).

## What it builds on

Nothing beyond upstream Hugging Face `transformers` / `tokenizers` / `datasets` in the `halo:hopper-1.3.0` base image.

## Limits

Applies strictly to CPU tokenization throughput; GPU training step time is handled separately in `opt-inkling` with zero file overlap.

## Acknowledgment

- Rules read and accepted by: @riceharvest, 2026-12-04
