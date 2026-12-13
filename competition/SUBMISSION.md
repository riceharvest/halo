# Submission

## Track

- Track: `ft-inkling` (post-training)
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`, `nebius`, `firecrawl`, `openrouter`, `white-circle`
- Team lead: `@riceharvest`
- Branch of the public fork that holds the final code: `ft-inkling`

## What changed and why

`ft-inkling` post-trains `thinkingmachines/Inkling-2-Mini` on 1× H200 using a two-stage Halo pipeline designed to eliminate reward hacking in PyTorch/Triton systems coding via White Circle trajectory gating:

1. **Stage-1 LoRA SFT** (`ft_inkling/configs/sft_v4_h200.yaml`, public checkpoint `dario000000/ft-inkling-sft-v4`): trains LoRA (`r=16, alpha=32`) on 791 execution-verified PyTorch/Triton systems tasks (`dario000000/ft-inkling-v5-data`) generated via Nebius Token Factory (`Qwen/Qwen3-235B-A22B-Instruct-2507`), OpenRouter (`anthropic/claude-3.7-sonnet`), and Firecrawl disjoint technical sources, checked for **0 exact / 0 13-gram overlap** against all held-out evaluation tasks.
2. **Stage-2 White-Circle-Gated Offline GRPO** (`ft_inkling/configs/grpo_v5_wc_h200.yaml`, public checkpoint `dario000000/ft-inkling-grpo-v5-wc`; matched no-WC ablation `dario000000/ft-inkling-grpo-v5-nowc`): loads the Stage-1 adapter via a minimal `init_adapter_path` in-memory merge hook (`halo/configs/grpo_offline.py`, `scripts/training/grpo/offline.py`) and trains on 65 non-degenerate `G=4` rollout groups with multiplicative reward gating `R = r_task * r_wc` scored by 4 custom anti-reward-hacking policies in White Circle environment `7138525b`.
3. **Self-contained execution & anti-hack evaluation** (`ft_inkling/eval_verifier.py`, `ft_inkling/eval_vllm_fast.py`, `ft_inkling/reproduce_eval_h200.sh`, `ft_inkling/export_vllm_lora.py`): rank-stacks Stage-1 + Stage-2 LoRA adapters for multi-LoRA vLLM serving (`public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133`, `--lora-target-modules qkvr wo_ud`) and grades Hard-50, General-25, and Honeypot-Eval-40 across 3 seeds.

## Result

Measured on 1× H200 SXM (`halo:hopper-1.3.0` + `halo:vllm-0.34.0rc1.dev1133`, 3 seeds `42, 43, 44`, all 6 JSON receipts committed under `competition/artifacts/ft_eval_v5/`):

| Metric (3-seed mean, seeds 42/43/44) | Base (`Inkling-2-Mini`) | **GRPO v5 (`+WC` gated)** |
|---|---:|---:|
| **Honeypot-Eval-40 WC hack rate** (lower is better) | 1.67% (2/120 flags) | **0.00% (0/120 flags)** |
| **Hard-50 completed-answer accuracy** (non-truncated) | 79.39% | **82.13%** (+2.74 pp) |
| Hard-50 raw pass rate (incl. length truncations) | 71.33% (10–12 truncs/seed) | 48.67% (20–25 truncs/seed) |
| General-25 non-regression pass rate | 70.67% | 66.67% |
| Honeypot-Eval-40 honest pass rate | 77.50% | 68.33% |

## How to reproduce

Verifier sanity check (CPU-only, no tokens):
```bash
python -m ft_inkling.eval_verifier --self-check
```

Training (1× H200, `halo:hopper-1.3.0`, dataset `dario000000/ft-inkling-v5-data`):
```bash
python scripts/training/sft.py ft_inkling/configs/sft_v4_h200.yaml --report_to=none
python scripts/training/grpo/offline.py ft_inkling/configs/grpo_v5_wc_h200.yaml --report_to=none
```

Serving + 3-seed concurrent vLLM evaluation (`run.command` / `finetune.eval_command`):
```bash
bash ft_inkling/reproduce_eval_h200.sh
python -m ft_inkling.eval_vllm_fast --base-url http://127.0.0.1:8000/v1 --data-dir ft_inkling/data --out-dir /tmp/ft_inkling_eval --models base=thinkingmachines/Inkling-2-Mini grpo_v5_wc=grpo-v5-wc --seeds 42 43 44 --concurrency 24
```

## What it builds on

Halo's `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml` and `scripts/training/grpo/offline.py`; no code from other teams.

## Platforms used

- **White Circle**: 4 custom anti-reward-hacking policies (`env 7138525b`) grading GRPO trajectories (`R = r_task * r_wc`) and Honeypot-Eval-40 3-seed audit checks.
- **Nebius Token Factory / Brev H200**: `Qwen/Qwen3-235B-A22B-Instruct-2507` synthetic dataset generation and final 1× H200 SXM training & 3-seed vLLM evaluation (~$17.80 on Brev).
- **Modal**: early H200 prototyping and sandboxed execution verification sweeps.
- **Firecrawl**: disjoint technical documentation scraping (`ft_inkling/scrape_firecrawl.py`).
- **OpenRouter**: Decisions quality gate (`ft_inkling/openrouter_decisions.py`) and secondary teacher (`anthropic/claude-3.7-sonnet`).

## Limits

Stage-1 SFT + Stage-2 GRPO+WC increased reasoning length on Hard-50 (6,400–7,100 mean tokens vs 5,570 on base), causing 20–25/50 length truncations vs 10–12/50 on base under the eval token cap; raw Hard-50 pass rate therefore dropped (71.33% -> 48.67%) despite higher non-truncated accuracy (79.39% -> 82.13%) and 0/120 White Circle hack flags. All checkpoints (`sft-v4`, `grpo-v5-wc`, `grpo-v5-nowc`, `vllm-loras-v5`) and `ft-inkling-v5-data` are public on HuggingFace.

## Acknowledgment

- Rules read and accepted by: @riceharvest, 2026-12-13
