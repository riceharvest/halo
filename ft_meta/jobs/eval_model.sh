#!/usr/bin/env bash
# Score one model on the ft-meta eval bank: serve it on the pinned vLLM image, generate uncapped, grade
# by executing the answers, and publish that model's numbers the moment it finishes.
#
# One job per model, so a slow or killed second model cannot cost the first model's result. `MODEL_TAG`
# names the run (`base`, `stage1`, ...) and both the output prefix and the export folder.
#
# Two settings are not tunable here, because they are what the numbers mean:
#   * no `max_tokens` anywhere — the harness leaves it out and the engine decodes to the model's end of
#     turn or the 32,768-token context;
#   * the sampler is the model's own: temperature 1.0, top_p 0.95, top_k 64, read from its
#     `generation_config.json`, at reasoning effort `high`.
#
# Usage, from the root of the checkout on a machine with a GPU quota:
#   hf jobs run --flavor h200 -s HF_TOKEN --volume hf://buckets/dario000000/halo-runs:/outputs \
#     public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- bash -lc \
#     'git clone -q -b ft-meta /outputs/repos/halo_ft_meta_fenced.bundle /tmp/halo-work &&
#      MODEL_TAG=base bash /tmp/halo-work/ft_meta/jobs/eval_model.sh'

set -euo pipefail

BUNDLE=${BUNDLE:-/outputs/repos/halo_ft_meta_fenced.bundle}
BRANCH=${BRANCH:-ft-meta}
WORK=${WORK:-/tmp/halo-work}
MODEL_TAG=${MODEL_TAG:?set MODEL_TAG (base, stage1, ...)}
MODEL_ID=${MODEL_ID:-meta-models/Muse-Glimmer-30B}
MODEL_REVISION=${MODEL_REVISION:-1297fd7dfeac4598948a5d15886968435c81c2b7}
# vLLM refuses a LoRA whose name matches a served model, so the base model keeps one name and the
# adapter answers under its own: a request asks for `stage1`, never for the base name.
SERVED_NAME=${SERVED_NAME:-base}
LORA_NAME=${LORA_NAME:-stage1}
LORA_PATH=${LORA_PATH:-}
LORA_REPO=${LORA_REPO:-dario000000/ft-meta-stage1-lora-v2}
PREFIX=${PREFIX:-evals/ft-meta-day4}
EVAL_REPO=${EVAL_REPO:-dario000000/ft-meta-evals}
CONTEXT=${CONTEXT:-32768}
export MODEL_TAG MODEL_ID MODEL_REVISION

echo "== clone $BUNDLE ($BRANCH) =="
if [ -d "$WORK/.git" ]; then
    cd "$WORK"
else
    git clone --quiet -b "$BRANCH" "$BUNDLE" "$WORK"
    cd "$WORK"
fi
git log -n 2 --oneline
# The bucket's copy of the bundle failed to land twice, so a job would otherwise run yesterday's script.
if [ -n "${EXPECT_COMMIT:-}" ]; then
    head_sha=$(git rev-parse HEAD)
    if [ "$head_sha" != "$EXPECT_COMMIT" ]; then
        echo "FATAL: cloned $head_sha, expected $EXPECT_COMMIT (the bundle on the bucket is stale)" >&2
        exit 1
    fi
fi
export PYTHONPATH="$WORK"

if [ -n "$LORA_PATH" ] && [ ! -d "$LORA_PATH" ]; then
    echo "FATAL: LORA_PATH $LORA_PATH is not a directory" >&2
    exit 1
fi
if [ -z "$LORA_PATH" ] && [ "$MODEL_TAG" != "base" ]; then
    echo "== adapter: download $LORA_REPO =="
    LORA_PATH=/tmp/lora-$MODEL_TAG
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('$LORA_REPO', local_dir='$LORA_PATH')
print('downloaded', '$LORA_REPO')
"
fi
if [ -n "$LORA_PATH" ]; then
    REQUEST_MODEL=$LORA_NAME
    ls -l "$LORA_PATH" | head -12
    test -f "$LORA_PATH/adapter_model.safetensors" || { echo "FATAL: no adapter_model.safetensors"; exit 1; }
else
    REQUEST_MODEL=$SERVED_NAME
fi
echo "serving $SERVED_NAME, requesting $REQUEST_MODEL"

OUT=/tmp/out/eval-$MODEL_TAG
mkdir -p "$OUT"

# The engines read the template from the checkout on both sides, so base and adapter render alike.
python3 -m ft_meta.eval_generate --print-serve-command \
    --model-id "$MODEL_ID" --model-revision "$MODEL_REVISION" --model "$SERVED_NAME" \
    ${LORA_PATH:+--lora-path "$LORA_PATH"} > /tmp/serve.sh
cat /tmp/serve.sh

echo "== serve =="
bash -c "$(cat /tmp/serve.sh)" > "$OUT/vllm_server.log" 2>&1 &
VLLM_PID=$!

# Everything is published from here, so a timeout, a cancel or a failed grade still leaves every answer
# the run paid for: the harness appends each one to responses.jsonl as it lands (`--partial`).
publish_all() {
    status=$?
    kill -TERM "$VLLM_PID" 2>/dev/null || true
    if [ -s "$OUT/responses.jsonl" ]; then
        echo "== publish ($MODEL_TAG), $status =="
        python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('$EVAL_REPO', repo_type='dataset', private=True, exist_ok=True)
assert api.repo_info('$EVAL_REPO', repo_type='dataset').private, 'the eval repo is public'
" || true
        python3 "$WORK/ft_meta/jobs/publish_dir.py" "$OUT" "/outputs/$PREFIX/$MODEL_TAG" \
            "$EVAL_REPO" dataset "$MODEL_TAG" "$MODEL_TAG" || echo "publish failed" >&2
    else
        echo "nothing to publish: no answer landed" >&2
    fi
    exit "$status"
}
trap publish_all EXIT
ready=0
for _ in $(seq 1 240); do
    if curl -sf http://127.0.0.1:8000/health > /dev/null; then
        ready=1
        break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "FATAL: the server exited while starting" >&2
        tail -60 "$OUT/vllm_server.log" >&2
        exit 1
    fi
    sleep 5
done
if [ "$ready" != "1" ]; then
    echo "FATAL: the server did not report healthy in 20 minutes" >&2
    tail -60 "$OUT/vllm_server.log" >&2
    exit 1
fi
echo "server healthy"

echo "== generate and grade ($MODEL_TAG) =="
python3 -m ft_meta.eval_generate \
    --base-url http://127.0.0.1:8000/v1 \
    --model "$REQUEST_MODEL" \
    --tasks ft_meta/eval_tasks.jsonl \
    --out-dir "$OUT" \
    --label "$MODEL_TAG" \
    --progress \
    --partial \
    --deadline "${DEADLINE:-900}" \
    --model-id "$MODEL_ID" \
    --model-revision "$MODEL_REVISION" \
    --concurrency "${CONCURRENCY:-8}" \
    | tee "$OUT/eval_summary.json"

echo "DONE $MODEL_TAG"
