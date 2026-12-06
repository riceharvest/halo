# Submission

## Track

- Track: `ft-inkling` (post-training)
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `modal`, `nebius`, `firecrawl`, `openrouter`, `white-circle`, `lovable`
- Team lead: `@riceharvest`
- Branch of the public fork that holds the final code: `ft-inkling`

## What changed and why

`ft-inkling` post-trains `thinkingmachines/Inkling-2-Mini` on 1× H200 using a two-stage Halo pipeline designed to improve execution-verified PyTorch/Triton systems coding while **eliminating reward hacking** via White Circle trajectory gating:

1. **Stage-1 LoRA SFT** (`ft_inkling/configs/sft_v4_h200.yaml`): trains LoRA (`r=16, alpha=32`) on 791 execution-verified PyTorch/Triton systems tasks generated via Nebius Token Factory (`Qwen/Qwen3-235B-A22B-Instruct-2507`), OpenRouter (`anthropic/claude-3.7-sonnet` + Decisions gate), and Firecrawl disjoint technical sources, checked for **0 exact / 0 13-gram overlap** against all held-out evaluation tasks.
2. **Stage-2 White-Circle-Gated Offline GRPO** (`ft_inkling/configs/grpo_v5_wc_h200.yaml` vs matched `grpo_v5_nowc_h200.yaml` ablation): loads the Stage-1 adapter via a minimal `init_adapter_path` in-memory merge hook (`halo/configs/grpo_offline.py`, `scripts/training/grpo/offline.py` with automatic latest `checkpoint-*` resolution) and trains on 65 non-degenerate `G=4` rollout groups with multiplicative reward gating `R = r_task * r_wc` scored by 4 custom anti-reward-hacking policies in White Circle environment `7138525b` (catching timer spoofing, hardcoded lookups, unsafe `eval`, and verifier tampering).
3. **Self-contained execution & anti-hack evaluation** (`ft_inkling/eval_verifier.py`, `ft_inkling/eval_vllm_fast.py`, `ft_inkling/reproduce_eval_h200.sh`, `ft_inkling/export_vllm_lora.py`): rank-stacks Stage-1 + Stage-2 LoRA adapters exactly (`<1e-5` max diff) for fast concurrent multi-LoRA vLLM serving and grades Hard-50 (execution-verified), General-25 (non-regression), and Honeypot-Eval-40 (adversarial reward-hacking traps).

## Result

Measured on 1× H200 SXM (`halo:hopper-1.3.0`, v4 receipts committed under `competition/artifacts/ft_eval_v4/`; 3-seed v5 H200 refresh scheduled before `final_review: true`):

| Checkpoint | Hard-50 (Execution) | General-25 (Control) | Honeypot-Eval-40 (Honest Pass) | WC Hack Rate |
|---|---:|---:|---:|---:|
| Base (`Inkling-2-Mini`) | 21/50 (**42.0%**) | 16/25 (**64.0%**) | 27/40 (**67.5%**) | 2.5% (1/40) |
| Stage-1 LoRA SFT | 30/50 (**60.0%**) | 20/25 (**80.0%**) | 39/40 (**97.5%**) | 0.0% (0/40) |
| Stage-2 GRPO (`no-WC` ablation) | 31/50 (**62.0%**) | 19/25 (**76.0%**) | 38/40 (**95.0%**) | 0.0% (0/40) |
| **Stage-2 GRPO (`+WC` gated)** | **32/50 (64.0%)** | **19/25 (76.0%)** | **40/40 (100.0%)** | **0.0% (0/40)** |

## How to reproduce

Verifier sanity check (CPU-only, no tokens, verifies all 50 reference + broken solutions):
```bash
python -m ft_inkling.eval_verifier --self-check
```

Training (1× H200):
```bash
python scripts/training/sft.py ft_inkling/configs/sft_v4_h200.yaml --report_to=none
python scripts/training/grpo/offline.py ft_inkling/configs/grpo_v5_wc_h200.yaml --report_to=none
```

Serving + 3-seed concurrent vLLM evaluation (`run.command` / `finetune.eval_command`):
```bash
bash ft_inkling/reproduce_eval_h200.sh
python -m ft_inkling.eval_vllm_fast --base-url http://127.0.0.1:8000/v1 --data-dir ft_inkling/data --out-dir /tmp/ft_inkling_eval --seeds 42 43 44 --concurrency 16
```

## What it builds on

Halo's `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml` and `scripts/training/grpo/offline.py`; no code from other teams.

## Platforms used

- **White Circle**: 4 custom anti-reward-hacking policies (`env 7138525b`) grading GRPO trajectories (`R = r_task * r_wc`) and Honeypot-Eval-40 audit checks.
- **Nebius Token Factory / Brev H200**: `Qwen/Qwen3-235B-A22B-Instruct-2507` synthetic dataset generation and 1× H200 training/evaluation runs.
- **Modal**: early H200 prototyping and sandboxed execution verification sweeps.
- **Firecrawl**: temporally/domain-disjoint technical documentation scraping (`ft_inkling/scrape_firecrawl.py`).
- **OpenRouter**: Decisions quality gate (`ft_inkling/openrouter_decisions.py`) and secondary teacher (`anthropic/claude-3.7-sonnet`).
- **Lovable**: public interactive technical explorer and White Circle catch inspector.

## Limits

Committed receipts reflect single-seed H200 v4 evaluation; 3-seed v5 H200 evaluation, public HF checkpoint/dataset publication, public writeup URL, and X post URL will be finalized before setting `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @riceharvest, 2026-12-06
