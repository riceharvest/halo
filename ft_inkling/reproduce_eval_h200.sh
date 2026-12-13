#!/usr/bin/env bash
# Deterministic H200 export + multi-adapter vLLM eval server launcher for Inkling-2-Mini.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133}"
BASE_MODEL="${BASE_MODEL:-thinkingmachines/Inkling-2-Mini}"
SFT_DIR="${SFT_DIR:-outputs/ft-inkling-sft-v4}"
GRPO_NOWC_DIR="${GRPO_NOWC_DIR:-outputs/ft-inkling-grpo-v5-nowc}"
GRPO_WC_DIR="${GRPO_WC_DIR:-outputs/ft-inkling-grpo-v5-wc}"
EXPORT_ROOT="${EXPORT_ROOT:-outputs/vllm_loras}"
PORT="${PORT:-8000}"

python -m ft_inkling.export_vllm_lora \
  --source "$SFT_DIR" \
  --output "$EXPORT_ROOT/sft-v4"

python -m ft_inkling.export_vllm_lora \
  --source "$GRPO_NOWC_DIR" \
  --sft-lora "$SFT_DIR" \
  --output "$EXPORT_ROOT/grpo-v5-nowc"

python -m ft_inkling.export_vllm_lora \
  --source "$GRPO_WC_DIR" \
  --sft-lora "$SFT_DIR" \
  --output "$EXPORT_ROOT/grpo-v5-wc"

exec docker run --rm --gpus all --ipc=host \
  -p "${PORT}:8000" \
  -v "${REPO_ROOT}/${EXPORT_ROOT}:/loras:ro" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  --entrypoint vllm \
  "$VLLM_IMAGE" \
  serve "$BASE_MODEL" \
  --host 0.0.0.0 --port 8000 \
  --enable-lora \
  --max-lora-rank 32 \
  --max-loras 3 \
  --lora-target-modules qkvr wo_ud \
  --tool-call-parser inkling \
  --enable-auto-tool-choice \
  --lora-modules \
    "sft-v4=/loras/sft-v4" \
    "grpo-v5-nowc=/loras/grpo-v5-nowc" \
    "grpo-v5-wc=/loras/grpo-v5-wc"
