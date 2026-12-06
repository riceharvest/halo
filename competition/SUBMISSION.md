# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, nebius
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

`opt-inkling` accelerates Halo's SFT step time on Hopper (H200) across Inkling-2-Mini (and generalizes to Muse Glimmer and gpt-oss-20b) with 0% file overlap against `opt-hf`:
1. **FA3 `out_adj` backward bridge + `int64` pointer offsets (`inkling2_relative_flex.py`):** Eliminates flex-attention backward recompilations and prevents `int32` index overflow on long-context batches.
2. **Fused Triton short-convs & `softcapped_silu` (`inkling2_fused.py`, `fused_glu.py`):** Fuses causal dynamic/static short convolutions and Inkling-2's softcapped SwiGLU activation (`±500` FP64 saturation verified).
3. **VRAM-fraction selective recompute ledger (`gradient_checkpointing_plan.py`, `distributed_trainer.py`):** Dynamically retains high-FLOP/byte segments under a per-device VRAM budget while auto-capping layer count so long-context shapes (`32k×1`) fit cleanly where base OOMs.
4. **Fused sigmoid top-k router & zero-cat AttnRes (`inkling2_fused.py`, `inkling2.py`), Hopper `AdamWBF16` multi-tensor launch (`adamw_bf16.py`), and `muse_glimmer` centered RMSNorm (`muse_glimmer.py`):** Verified cross-model on `muse-glimmer-30b-sft-lora-1gpu` (`1.259x`) and `gpt-oss-20b-sft-ep2` (`1.020x`).

## Result

Measured inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on Brev H200 SXM (`e640a4c8` vs `2e91de0e`, 3 repeats, seed 0, all loss/digest checks passing):
- Headline (`inkling2-mini-sft-lora-1gpu`): **1.441x (+44.1%)** geomean over 9 fitting points + **32k×1 unlocked (`4,089.1 tok/s` @ `133.5 GiB` vs Base OOM)**
  - `seq 1k, batch 1`: `1,157.5 -> 1,381.6 tok/s/GPU` (**1.194x**, `53.6 -> 51.9 GiB`)
  - `seq 1k, batch 16` (`max_batch`): `2,702.6 -> 4,620.7 tok/s/GPU` (**1.710x**, `119.2 -> 91.4 GiB`)
  - `seq 2k, batch 1`: `2,206.7 -> 2,670.7 tok/s/GPU` (**1.210x**, `58.0 -> 54.5 GiB`)
  - `seq 2k, batch 8` (`max_batch`): `2,865.4 -> 4,384.4 tok/s/GPU` (**1.530x**, `119.2 -> 91.4 GiB`)
  - `seq 4k, batch 1`: `2,674.0 -> 3,724.1 tok/s/GPU` (**1.393x**, `66.7 -> 59.8 GiB`)
  - `seq 4k, batch 5` (`max_batch`): `2,898.8 -> 4,294.0 tok/s/GPU` (**1.481x**, `136.6 -> 101.9 GiB`)
  - `seq 8k, batch 1`: `2,736.7 -> 4,013.9 tok/s/GPU` (**1.467x**, `84.2 -> 70.3 GiB`)
  - `seq 8k, batch 2` (`max_batch`): `2,814.0 -> 4,174.7 tok/s/GPU` (**1.484x**, `119.2 -> 91.4 GiB`)
  - `seq 16k, batch 1` (`b=1` & base `max_batch=1`): `2,610.5 -> 4,123.7 tok/s/GPU` (**1.580x**, `119.2 -> 91.4 GiB`)
  - `seq 32k, batch 1` (`b=1` & `max_batch=1`): `OOM -> 4,089.1 tok/s/GPU` (**`133.5 GiB`**)
- Cross-model (`4096×1`, 3 repeats, Modal H200):
  - `muse-glimmer-30b-sft-lora-1gpu`: `2,351.2 -> 2,959.3 tok/s/GPU` (**1.259x**, all checks OK)
  - `gpt-oss-20b-sft-ep2`: `12,005.7 -> 12,244.1 tok/s/GPU` (**1.020x**, all checks OK)

## How to reproduce

```bash
# Single-point reproduction (run.command):
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1

# Full 12-point base-vs-head comparison:
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base b33183caa566f75af85d7d9d71b53f28ac91bd47 --repeats 3
```

Runs on 1× H200 (or sharded across GPUs 0–5 on 8× H200 in ~15 minutes).

## What it builds on

Nothing beyond upstream PyTorch / Triton / Liger Kernel in `halo:hopper-1.3.0`.

## Limits

Measured on H200 (`sm_90`); `4096×1` on Gemma 4 (`gemma4-26b-a4b-sft-ep2`) showed no gain and was intentionally left untouched.

## Acknowledgment

- Rules read and accepted by: @riceharvest, 2026-12-04
