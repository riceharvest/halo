#!/usr/bin/env bash
# Both models on one engine, on one GPU: Base and the Stage-1 adapter share the vLLM process that
# serves them, so the two runs advance at the same time.
#
# Why this and not two sequential runs: an uncapped reply at 131,072 takes about twenty minutes,
# and it takes that long whether one sequence is decoding or twelve. Two engine starts and two
# sequential runs pay that wall clock twice; one engine serving both names pays it once, and both
# models are asked their tasks under the same batching conditions. The protocol is the harness's
# own -- no `max_tokens`, `reasoning_effort: high`, the window asserted against `/v1/models`,
# decode from `generation_config.json` -- because both runs are `ft_gpt_oss.eval_generate`, one
# with the adapter's served name and one without.
#
# The engine argv is not written here: it is the harness's own `--dry-run` output for the pinned
# recipe, so a change to `serve_command` reaches this too.
#
# Usage:
#   ADAPTER=/outputs/checkpoints/.../checkpoint-14 OUT_ROOT=/outputs/evals/.../run \
#     SUBSET=ft_gpt_oss/eval_subset_day4.json bash ft_gpt_oss/run_eval_shared.sh
#   DRY_RUN=1 ADAPTER=/x/ckpt bash ft_gpt_oss/run_eval_shared.sh   # print the three commands
set -euo pipefail

KIT_DIR="${KIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHONPATH="$KIT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
MODEL="${MODEL:-unsloth/gpt-oss-20b-BF16}"
OUT_ROOT="${OUT_ROOT:-/outputs/evals/ft-gpt-oss-day4/run-shared}"
ADAPTER="${ADAPTER:?the Stage-1 adapter directory is required}"
ADAPTER_NAME="${ADAPTER_NAME:-stage1}"
EVAL_REPO="${EVAL_REPO:-dario000000/ft-gpt-oss-evals}"
PUBLISH_PREFIX="${PUBLISH_PREFIX:-}"
TRAIN_ROWS="${TRAIN_ROWS:-$KIT_DIR/train_verified.jsonl}"
SUBSET="${SUBSET:-}"
SUBSET_KEY="${SUBSET_KEY:-}"
WINDOW="${WINDOW:-}"
WORKERS="${WORKERS:-12}"
SEEDS="${SEEDS:-42}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-}"
PORT="${PORT:-8000}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-1800}"
# Per-request HTTP timeout. A reply that runs to the window takes ~20 minutes of decode.
REQUEST_TIMEOUT_S="${REQUEST_TIMEOUT_S:-3600}"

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
from huggingface_hub import HfApi
HfApi().upload_folder(
    repo_id='$EVAL_REPO',
    repo_type='dataset',
    folder_path='$folder',
    path_in_repo='$target',
    commit_message='ft-gpt-oss eval: $label',
)
print('published $label to $EVAL_REPO at $target')
"
}

common_flags=()
if [ -n "$WINDOW" ]; then
  common_flags=(--context-window "$WINDOW")
fi
if [ -n "$SUBSET" ]; then
  common_flags+=(--subset "$SUBSET")
  if [ -n "$SUBSET_KEY" ]; then
    common_flags+=(--subset-key "$SUBSET_KEY")
  fi
fi
if [ -n "$MAX_TOTAL_TOKENS" ]; then
  common_flags+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
fi
train_rows_flag=()
if [ -f "$TRAIN_ROWS" ]; then
  train_rows_flag=(--train-rows "$TRAIN_ROWS")
else
  echo "no training rows at $TRAIN_ROWS: the overlap gate is reported as not run" >&2
fi

BASE_URL="http://127.0.0.1:$PORT/v1"
SERVE_ARGV=/tmp/serve_argv.json

# The engine argv comes from the harness, which is the only place the recipe is written down.
if [ -n "${DRY_RUN:-}" ]; then
  echo "+ python3 -m ft_gpt_oss.eval_generate --serve --port $PORT --model $MODEL \\"
  echo "+   --lora-name $ADAPTER_NAME --lora-path $ADAPTER --out /tmp/argv-unused --dry-run > /tmp/dryrun.txt"
  echo "+ python3 -c 'json.loads(first line)' /tmp/dryrun.txt > $SERVE_ARGV"
else
  mkdir -p "$OUT_ROOT"
  # Not `| head -1`: the harness prints the argv and the first body, and closing the pipe on the
  # first of them kills it with a BrokenPipe. The file is read back instead.
  python3 -m ft_gpt_oss.eval_generate \
    --serve --port "$PORT" --model "$MODEL" \
    --lora-name "$ADAPTER_NAME" --lora-path "$ADAPTER" \
    --out /tmp/argv-unused \
    --dry-run --no-generation-config > /tmp/dryrun.txt
  python3 -c 'import json, sys
lines = [line for line in open(sys.argv[1]).read().splitlines() if line.strip()]
json.dump(json.loads(lines[0]), open(sys.argv[2], "w"))' /tmp/dryrun.txt "$SERVE_ARGV"
  echo "engine argv: $(cat "$SERVE_ARGV")"
  python3 -c 'import json, os, sys
argv = json.load(open(sys.argv[1]))
os.execvp(argv[0], argv)' "$SERVE_ARGV" >> "$OUT_ROOT/server.log" 2>&1 &
  ENGINE=$!
  trap 'kill "$ENGINE" 2>/dev/null || true' EXIT

  # Both served names must be there before a task is asked: an adapter the engine dropped is a
  # named stop, not fifty tasks scored against the base weights.
  python3 - "$BASE_URL" "$ADAPTER_NAME" "$READY_TIMEOUT_S" <<'PY'
import json
import sys
import time
import urllib.error
import urllib.request

base_url, adapter, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
want = {"gpt-oss-20b", adapter}
started = time.time()
while time.time() - started < timeout_s:
    try:
        with urllib.request.urlopen(base_url + "/models", timeout=10) as response:  # noqa: S310
            listed = json.loads(response.read().decode()).get("data") or []
    except (urllib.error.URLError, TimeoutError):
        time.sleep(5)
        continue
    names = {item.get("id") for item in listed}
    if want <= names:
        entry = next(item for item in listed if item.get("id") == "gpt-oss-20b")
        print("serving", sorted(names), "window", entry.get("max_model_len"))
        raise SystemExit(0)
    time.sleep(5)
raise SystemExit(f"engine did not list {sorted(want)} within {timeout_s:.0f}s")
PY
fi

base_cmd=(python3 -u -m ft_gpt_oss.eval_generate
  --base-url "$BASE_URL" --model "$MODEL" --workers "$WORKERS" --seeds "$SEEDS"
  --server-timeout-s "$REQUEST_TIMEOUT_S" "${common_flags[@]}" "${train_rows_flag[@]}"
  --out "$OUT_ROOT/base" --label base)
stage_cmd=(python3 -u -m ft_gpt_oss.eval_generate
  --base-url "$BASE_URL" --model "$MODEL" --workers "$WORKERS" --seeds "$SEEDS"
  --server-timeout-s "$REQUEST_TIMEOUT_S" "${common_flags[@]}" "${train_rows_flag[@]}"
  --lora-name "$ADAPTER_NAME" --lora-path "$ADAPTER"
  --out "$OUT_ROOT/$ADAPTER_NAME" --label "$ADAPTER_NAME")

if [ -n "${DRY_RUN:-}" ]; then
  run "${base_cmd[@]}"
  run "${stage_cmd[@]}"
  publish base
  publish "$ADAPTER_NAME"
  exit 0
fi

echo "== base and $ADAPTER_NAME, both asked at once =="
"${base_cmd[@]}" 2>&1 | tee -a "$OUT_ROOT/base-run.log" &
BASE_PID=$!
"${stage_cmd[@]}" 2>&1 | tee -a "$OUT_ROOT/$ADAPTER_NAME-run.log" &
STAGE_PID=$!

# Each model publishes the moment it finishes, so a later failure cannot cost the earlier number,
# and a run the platform kills leaves whatever it wrote beside the rows it streamed.
status=0
wait "$BASE_PID" || status=1
publish base || status=1
wait "$STAGE_PID" || status=1
publish "$ADAPTER_NAME" || status=1

echo "== done (exit $status) =="
exit "$status"
