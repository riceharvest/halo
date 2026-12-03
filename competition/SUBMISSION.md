# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16 (the same weights as openai/gpt-oss-20b, its MXFP4 experts
  pre-decoded to bf16, at revision cc89b3e7fd423253264883a80a4fa5abc619649f)
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: baseten, nebius, openrouter, firecrawl, white-circle, modal
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: ft-gpt-oss

## What changed and why

GPT-OSS-20B gets post-trained for the systems work a distributed RL stack keeps handing you:
bucketed weight sync under a byte budget, ring all-gather ordering, structured tool-call JSON
repair and schema validation, expert-choice routing with capacity, micro-batch memory
budgets, retry backoff, checkpoint sharding, ragged reward aggregation and API-error repair.
Two Halo stages on one GPU. Stage 1 is a light LoRA SFT
(`ft_gpt_oss/configs/sft_lora_v1.yaml`, r=16, alpha=32 on the attention projections, base
frozen, 4,096 packed tokens, LR 1e-4, warmup 3, two epochs) over 380 execution-verified rows.
Stage 2 (`ft_gpt_oss/configs/grpo_rlvr_v1.yaml`) resumes that adapter into offline GRPO/RLVR
whose reward is sandboxed execution: `ft_gpt_oss/rlvr_reward.py` scores the `G=8` completions
per prompt at 1.0 (every hidden check passes), 0.1 (ran and failed) or 0.0 (never ran), with
`kl_beta=0.1` against the adapters-disabled base.

The reason this is worth a judge's time is the harness, not the schedule. The bench and the
reward are one program (`ft_gpt_oss/eval_verifier.py`), so the number the trainer optimises
and the number the competition reads cannot drift apart. Each answer is extracted, refused or
accepted by a static gate (network, process and eval machinery), then run in a child
interpreter with a scrubbed environment, one thread, a hard per-answer budget and a
process-group kill — a `sys.exit(0)` stub cannot look like a pass, and a `while True` cannot
outlive its budget. The bank's own self-test is 50/50: for every task the reference passes and
a one-defect variant is rejected, through the same path a model's answer takes.

## Result

No number is claimed. Nothing in this branch has run on a GPU yet, so `result.baseline`,
`result.value`, `result.repeats`, `result.seed`, `run.hardware` and `run.minutes` are empty in
the manifest. What is measured, and reproducible on CPU today, is the harness:

| check | how | result |
|---|---|---|
| eval bank discrimination | `python -m ft_gpt_oss.eval_verifier --self-test` | 50/50, pass@1 = 1.0 |
| general suite self-check | `python -m ft_gpt_oss.general_regression_eval --self-test` | 25/25 references pass, 25/25 wrong replies rejected |
| train/eval overlap | `ft_gpt_oss/decontam.py` over the 380 rows vs the 50 tasks | 0 exact, 0 URL, 0 8-gram, max containment 0.0 |
| general suite vs bank | same gate, 25 items vs 50 tasks | 0 exact, 0 URL, 0 8-gram |
| reward contract | fixture groups through `score_group` | rewards exactly 1.0 / 0.1 / 0.0 / 0.0, no leaked children |
| SFT -> GRPO handoff | 1-step tiny SFT, adapter save, offline-GRPO resume | finite losses both stages, non-zero LoRA gradients |

## How to reproduce

```bash
# The scoring command (`run.command`); the endpoint is a served copy of the model.
python -m ft_gpt_oss.eval_verifier --base-url http://localhost:8000/v1 --model ft-gpt-oss-lora --seeds 42,43,44

# What runs today, on CPU, with no GPU and no network:
python -m ft_gpt_oss.eval_verifier --self-test
python -m ft_gpt_oss.general_regression_eval --self-test --overlap
python -m ft_gpt_oss.run_modal_sft_then_grpo --dry-run --e2e --out /tmp/ft_gpt_oss_dryrun

# The GPU stages, in order, on one B200 (not yet run):
python -m ft_gpt_oss.run_modal_sft_then_grpo --print-modal
```

One GPU. The dry run takes a couple of minutes on CPU; the GPU stages are unmeasured, so no
duration is claimed.

## What it builds on

Nothing of anyone else's beyond Halo itself (this branch's `base_commit`) and the open-source
libraries the tasks exercise: NumPy and the Python standard library. `builds_on` is empty.

## Limits

- Every score is missing, not estimated. A dry run proves plumbing; it does not prove a model
  got better.
- The 50-task bank is five variants of ten authored systems families, so a passing score says
  the model fixed those ten failure modes, not that it is a general systems engineer.
- The general suite is a trip-wire: 25 deterministic items, one per behaviour, graded by
  program. It detects a regression; it does not measure capability.
- The reward runs untrusted code in a scrubbed child interpreter with a process-group kill,
  not a container. Kernel-level escapes are out of scope.
- The dataset is a private staged draft (`finetune.dataset`). A private repository is judged
  as missing, so it has to be published with its card before the final submission — one of the
  reasons `final_review` is false.

## Acknowledgment

- Rules read and accepted by: @riceharvest, 2026-12-03
