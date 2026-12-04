#!/usr/bin/env bash
# Stage-1 LoRA SFT for the ft-meta track, run inside Halo's GPU image as one Hugging Face Job.
#
# The job mounts the run bucket at /outputs, clones this branch from the bundle under
# /outputs/repos/, trains `ft_meta/configs/sft_lora_v1.yaml` on the fenced bank
# (`datasets/ft-meta-v2-fenced/train_verified_fenced.jsonl`, sha256 checked below), and publishes the
# adapter twice: each `checkpoint-*` to the bucket mount, and the newest one to the private Hub repo
# the moment its weights are on disk rather than when the job exits. A mount that loses its write-back
# is what cost this track three runs on night 3; the Hub copy does not depend on it.
#
# `--dataset_num_proc=1` is the CLI override, not the environment variable: the recipe sets
# `dataset_num_proc: 8`, and `halo.data.pipeline.coordinated_map` reads the environment only when the
# config leaves the field unset, so one worker has to be asked for on the command line. Overrides are
# `--key=value` only; Halo's parser raises on the space form.
#
# Usage, from the root of the checkout on a machine with a GPU quota:
#   hf jobs run --flavor h200 -s HF_TOKEN --volume hf://buckets/dario000000/halo-runs:/outputs \
#     public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash -lc 'bash ft_meta/jobs/stage1_sft.sh'

set -euo pipefail

BUNDLE=${BUNDLE:-/outputs/repos/halo_ft_meta_fenced.bundle}
BRANCH=${BRANCH:-ft-meta}
DATASET_DIR=${DATASET_DIR:-/outputs/datasets/ft-meta-v2-fenced}
DATASET_SHA256=${DATASET_SHA256:-d7adfac0d143de954b04ee01f0db855f922bca6bafb9c0b990e36ccf1fa21923}
WORK=${WORK:-/tmp/halo-work}
OUT=${OUT:-/tmp/out/ft-meta-sft-lora-v3}
PREFIX=${PREFIX:-checkpoints/ft-meta-sft-lora-v3}
MODEL_REPO=${MODEL_REPO:-dario000000/ft-meta-stage1-lora-v2}
MAX_STEPS_OVERRIDE=${MAX_STEPS_OVERRIDE:-}
export MODEL_REPO OUT PREFIX

echo "== clone $BUNDLE ($BRANCH) =="
# `-b`: a bundle made from one branch carries no HEAD to check out, so the branch is named here. A
# wrapper that already cloned the branch to $WORK (so this file could be run at all) is reused.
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

echo "== dataset =="
mkdir -p data/ft_meta
cp "$DATASET_DIR/train_verified_fenced.jsonl" data/ft_meta/train.jsonl
got=$(sha256sum data/ft_meta/train.jsonl | cut -d' ' -f1)
if [ "$got" != "$DATASET_SHA256" ]; then
    echo "FATAL: dataset sha256 $got, expected $DATASET_SHA256" >&2
    exit 1
fi
wc -l data/ft_meta/train.jsonl
python3 - <<'PY'
import json

rows = [json.loads(line) for line in open("data/ft_meta/train.jsonl")]
fenced = sum(1 for row in rows if row["messages"][-1]["content"].lstrip().startswith("```python"))
print(f"rows={len(rows)} fenced={fenced}", flush=True)
assert fenced == len(rows), "the bank is not the fenced one"
PY

mkdir -p "$OUT" /tmp/publish

# Every step up to the trainer, for a `cpu-basic` preflight: cloning, the dataset gate, the repo's
# visibility and the publish path all run here, so a typo costs $0.01 instead of a GPU hour.
if [ "${DRY_RUN:-0}" = "1" ]; then
    mkdir -p "$OUT/checkpoint-50"
    head -c 4096 /dev/urandom > "$OUT/checkpoint-50/adapter_model.safetensors"
    echo '{"global_step": 50}' > "$OUT/checkpoint-50/trainer_state.json"
fi

# A repo has to exist before anything is uploaded into it: an upload creates a missing repo public on
# the Hub, and making a competition artefact public is not this job's decision.
python3 - <<'PY'
import os

from huggingface_hub import HfApi

api = HfApi()
repo = os.environ["MODEL_REPO"]
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
info = api.repo_info(repo, repo_type="model")
print(f"repo {repo} exists, private={info.private}", flush=True)
assert info.private, "the model repo is public"
PY


echo "== train =="
if [ "${DRY_RUN:-0}" = "1" ]; then
    publish_checkpoints() {
        for dir in "$OUT"/checkpoint-*; do
            [ -d "$dir" ] || continue
            [ -f "$dir/adapter_model.safetensors" ] || continue
            name=$(basename "$dir")
            [ -f "/tmp/publish/$name.published" ] && continue
            python3 "$WORK/ft_meta/jobs/publish_dir.py" "$dir" - "$MODEL_REPO" model "" "$name"
            touch "/tmp/publish/$name.published"
        done
    }
    publish_checkpoints
    python3 "$WORK/ft_meta/jobs/publish_dir.py" "$OUT" - "$MODEL_REPO" model "" "run-dir"
    echo "DRY_RUN=1: preflight complete, the trainer was not started"
    exit 0
fi

set +e
python scripts/training/sft.py ft_meta/configs/sft_lora_v1.yaml \
    --dataset_num_proc=1 \
    --output_dir="$OUT" \
    --report_to=none \
    ${MAX_STEPS_OVERRIDE:+--max_steps="$MAX_STEPS_OVERRIDE"} \
    > /tmp/train.log 2>&1 &
TRAIN_PID=$!
set -e

publish_checkpoints() {
    for dir in "$OUT"/checkpoint-*; do
        [ -d "$dir" ] || continue
        [ -f "$dir/adapter_model.safetensors" ] || continue
        name=$(basename "$dir")
        [ -f "/tmp/publish/$name.published" ] && continue
        echo "-- $name has its weights on disk: publishing now --"
        python3 "$WORK/ft_meta/jobs/publish_dir.py" "$dir" "/outputs/$PREFIX/$name" "$MODEL_REPO" model "" "$name"
        touch "/tmp/publish/$name.published"
    done
}

while kill -0 "$TRAIN_PID" 2>/dev/null; do
    publish_checkpoints
    sleep 10
done
if ! wait "$TRAIN_PID"; then
    echo "FATAL: training exited non-zero" >&2
    tail -80 /tmp/train.log >&2
    exit 1
fi
publish_checkpoints

echo "== publish the run directory (adapter config, tokenizer, template, trainer state, log) =="
python3 "$WORK/ft_meta/jobs/publish_dir.py" "$OUT" "/outputs/$PREFIX" "$MODEL_REPO" model "" "run-dir" \
    --ignore 'checkpoint-*' --ignore 'checkpoint-*/*'
cp /tmp/train.log "/outputs/$PREFIX/train.log"

python3 - <<'PY'
import json
import os
from pathlib import Path

state = Path(os.environ["OUT"]) / "trainer_state.json"
summary = {"out": os.environ["OUT"], "prefix": os.environ["PREFIX"]}
if state.exists():
    data = json.loads(state.read_text())
    summary["global_step"] = data.get("global_step")
    summary["log_history_tail"] = data.get("log_history", [])[-2:]
print(json.dumps(summary, indent=2), flush=True)
print("== log tail ==", flush=True)
print("\n".join(Path("/tmp/train.log").read_text().splitlines()[-18:]), flush=True)
PY
