#!/usr/bin/env bash
# Base vs Stage-1 on the ft-gpt-oss execution-verified bank, on one node, inside the pinned vLLM image.
#
# The image serves the engine (no Docker here: a job already is the container), and
# ft_gpt_oss.eval_generate drives it. Each model's graded result is uploaded the moment it
# finishes, so a later failure cannot cost the earlier number. A Stage-1 run is gated on a
# two-task smoke first: an adapter the engine cannot load stops the run there instead of after
# fifty tasks scored against the base weights.
#
# Usage, from the directory that holds the kit (the checkout, or the untarred kit in a job):
#   ADAPTER=/outputs/checkpoints/.../checkpoint-14 OUT_ROOT=/outputs/evals/ft-gpt-oss-day4 \
#     bash ft_gpt_oss/run_eval.sh
#   DRY_RUN=1 ADAPTER=/x/checkpoint-14 bash ft_gpt_oss/run_eval.sh   # print the three commands
set -euo pipefail

KIT_DIR="${KIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHONPATH="$KIT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
MODEL="${MODEL:-unsloth/gpt-oss-20b-BF16}"
OUT_ROOT="${OUT_ROOT:-/outputs/evals/ft-gpt-oss-day4}"
ADAPTER="${ADAPTER:-}"
ADAPTER_NAME="${ADAPTER_NAME:-stage1}"
EVAL_REPO="${EVAL_REPO:-dario000000/ft-gpt-oss-evals}"
# Where in the dataset repo a label lands. A second wave of the same track publishes beside the
# first (day4-w2/base) instead of overwriting the run it is meant to be compared with.
PUBLISH_PREFIX="${PUBLISH_PREFIX:-}"
TRAIN_ROWS="${TRAIN_ROWS:-$KIT_DIR/train_verified.jsonl}"
WORKERS="${WORKERS:-16}"
SEEDS="${SEEDS:-42}"
BASE_PORT="${BASE_PORT:-8000}"
ADAPTER_PORT="${ADAPTER_PORT:-8001}"
# Optional: a second Stage-1 pass under the template it was trained with (its own diagnostic).
STAGE1_TEMPLATE="${STAGE1_TEMPLATE:-}"
# Empty means the harness default: the checkpoint's own 131,072. Set it only to reproduce a
# narrower window on purpose, which the graded.json then records.
WINDOW="${WINDOW:-}"
# A subset file (ft_gpt_oss/eval_subset_day4.json) and the key that names the ids to run. The
# full bank is the default, and a subset run records both in graded.json.
SUBSET="${SUBSET:-}"
SUBSET_KEY="${SUBSET_KEY:-}"
# Completion-token budget for one model's run, so a reply with no cap cannot eat the reserve.
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-}"
SMOKE_LIMIT="${SMOKE_LIMIT:-2}"

run() {
  if [ -n "${DRY_RUN:-}" ]; then
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

publish() {  # publish <label>
  local label="$1"
  local folder="$OUT_ROOT/$label"
  local target="$PUBLISH_PREFIX$label"
  if [ -z "${DRY_RUN:-}" ] && [ ! -f "$folder/graded.json" ]; then
    echo "publish $label: no graded.json under $folder" >&2
    return 1
  fi
  if [ -z "${HF_TOKEN:-}" ]; then
    echo "publish $label: HF_TOKEN unset, the result stays on the bucket" >&2
    return 0
  fi
  run python3 -c "
import sys
from huggingface_hub import HfApi
HfApi().upload_folder(
    repo_id='$EVAL_REPO',
    repo_type='dataset',
    folder_path='$folder',
    path_in_repo='$target',
    commit_message='ft-gpt-oss eval: $label',
)
print('published $label to $EVAL_REPO')
"
}

window_flag=()
if [ -n "$WINDOW" ]; then
  window_flag=(--context-window "$WINDOW")
fi

subset_flag=()
if [ -n "$SUBSET" ]; then
  subset_flag=(--subset "$SUBSET")
  if [ -n "$SUBSET_KEY" ]; then
    subset_flag+=(--subset-key "$SUBSET_KEY")
  fi
fi

budget_flag=()
if [ -n "$MAX_TOTAL_TOKENS" ]; then
  budget_flag=(--max-total-tokens "$MAX_TOTAL_TOKENS")
fi

train_rows_flag=()
if [ -f "$TRAIN_ROWS" ]; then
  train_rows_flag=(--train-rows "$TRAIN_ROWS")
else
  echo "no training rows at $TRAIN_ROWS: the overlap gate is reported as not run" >&2
fi

echo "== base: $MODEL on ${SUBSET:-the full bank} =="
run python3 -m ft_gpt_oss.eval_generate \
  --serve --port "$BASE_PORT" --model "$MODEL" --workers "$WORKERS" --seeds "$SEEDS" \
  "${window_flag[@]}" "${subset_flag[@]}" "${budget_flag[@]}" \
  --out "$OUT_ROOT/base" --label base "${train_rows_flag[@]}"
publish base

if [ -n "$ADAPTER" ]; then
  echo "== stage 1 smoke: $ADAPTER_NAME loads, $SMOKE_LIMIT tasks =="
  run python3 -m ft_gpt_oss.eval_generate \
    --serve --port "$ADAPTER_PORT" --model "$MODEL" --workers 2 --seeds "$SEEDS" --limit "$SMOKE_LIMIT" \
    "${window_flag[@]}" "${subset_flag[@]}" "${budget_flag[@]}" \
    --lora-name "$ADAPTER_NAME" --lora-path "$ADAPTER" \
    --out "$OUT_ROOT/stage1-smoke" --label stage1-smoke

  echo "== stage 1: $ADAPTER_NAME on ${SUBSET:-the full bank} =="
  run python3 -m ft_gpt_oss.eval_generate \
    --serve --port "$ADAPTER_PORT" --model "$MODEL" --workers "$WORKERS" --seeds "$SEEDS" \
    "${window_flag[@]}" "${subset_flag[@]}" "${budget_flag[@]}" \
    --lora-name "$ADAPTER_NAME" --lora-path "$ADAPTER" \
    --out "$OUT_ROOT/stage1" --label stage1 "${train_rows_flag[@]}"
  publish stage1

  if [ -n "$STAGE1_TEMPLATE" ]; then
    echo "== stage 1 under its training template: $STAGE1_TEMPLATE =="
    run python3 -m ft_gpt_oss.eval_generate \
      --serve --port "$ADAPTER_PORT" --model "$MODEL" --workers "$WORKERS" --seeds "$SEEDS" "${window_flag[@]}" \
      --lora-name "$ADAPTER_NAME" --lora-path "$ADAPTER" --chat-template "$STAGE1_TEMPLATE" \
      --out "$OUT_ROOT/stage1-template" --label stage1-template "${train_rows_flag[@]}"
    publish stage1-template
  fi
else
  echo "ADAPTER unset: base only"
fi

echo "== done =="
