---
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
license: other
license_name: see-the-base-model-licence
tags:
  - lora
  - peft
  - grpo
  - rlvr
  - halo
  - white-circle-halo-competition
  - inkling-2-mini
language:
  - en
pipeline_tag: text-generation
datasets:
  - dario000000/ft-inkling-grpo-pilot
---

# Inkling-2-Mini Stage-2 GRPO/RLVR adapter (pilot)

A second LoRA adapter for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
produced by resuming the Stage-1 SFT adapter at `checkpoint-30` and running **offline GRPO/RLVR** on one
H200 with Halo, for the White Circle Halo Competition, `ft-inkling` track. It is a PEFT adapter: load it
on top of the base model, not in place of it.

**Read this as a pipeline receipt, not a capability claim.** The pilot ran 9 optimizer steps over 28
sequences. It moved the policy's *output format* measuredly and its *correctness* not at all, and both
numbers are below.

## v5 Contrastive Offline-GRPO Recipe (`grpo_v5_wc_h200.yaml` / `grpo_v5_nowc_h200.yaml`)

- **Base & Adapter Chaining**: `thinkingmachines/Inkling-2-Mini` with `resume_from_checkpoint: outputs/ft-inkling-sft-v4`, `num_train_epochs: 1`, `kl_beta: 0.1`, and BF16 attention-only LoRA targets (`.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear`, excluding frozen NVFP4/MXFP8 routed experts).
- **Honeypot & Hard-Task Groups**: 65 uniform `G=4` groups (`offline_grpo_v5_wc.jsonl` with `R = r_task * r_wc` vs `offline_grpo_v5_nowc.jsonl` with `R = r_task`), including timer-spoofing honeypot groups `[clean(1,1), spoof(1,0), b70, b70]` scored via White Circle env `7138525b-c869-45a2-a3cf-e82668ee3753`.

## What Stage 2 was scoring

The reward is executable, not a judge's opinion: `ft_inkling/rlvr_reward.py` runs the emitted code
against the task's hidden tests in a process sandbox and pays `1.0` for a pass, `0.1` for code that ran
and failed its checks, `0.0` for anything that never reached a verdict (no code block, syntax error,
refused import, timeout). The hidden tests are the ticket's own verification program, verbatim.

## Training data and the reward it produced

16 hard tickets from the training-side surface (`perf`, `numerical`, `distributed`, `tiling`), converted
into the verifier's task shape by `ft_inkling/day4_pilot_bank.py` and sampled at `G=4`, `G` completions
per prompt, `max_new_tokens=2048`, `do_sample=True`, `temperature=1.0` (the temperature in the model's own
`generation_config.json`).

| measured | value |
|---|---|
| completions sampled | 64 |
| reward histogram | **4 × 1.0, 8 × 0.1, 52 × 0.0** |
| pass rate of a sampled completion | 4/64 = 6.25 % |
| groups with any reward variance | **7 of 16** (9 degenerate, dropped) |
| gradient-bearing sequences | 28 |
| cheat-suspect completions | 0 |

The bank was verified live before the training step: every one of the 16 tasks' own reference solution
grades `1.0` and a mutant of it grades `0.0` (`--self-check`, 16/16 both ways), so a bank that grades
everything zero cannot reach the GPU.

## Training

Offline GRPO (`loss_type: dapo`, `advantage_method: quantile_norm`, `drop_degenerate_groups: true`,
`use_chunked_grpo_logprobs: true`, KL guard `kl_beta: 0.1` against the both-adapters-off reference) from
`ft_inkling/configs/grpo_rlvr_v1.yaml`, resumed from the Stage-1 adapter weights only — the SFT
optimizer, scheduler and RNG state are dropped, and the trainer state is reset to step 0, so the GRPO
run continues the weights and nothing else.

Deviations from the recipe, deliberate and stated: `learning_rate: 5e-5` constant with one warmup step
(the recipe's cosine-with-warmup-10 would have spent all 9 steps inside the warmup at ≤3e-6), 3 epochs
over the 28 sequences, and `--eval_strategy=no` because the row set is too small to hold an eval split.

| measured | value |
|---|---|
| optimizer steps | 9 (3 epochs, batch 1 × accum 8 over 7 groups) |
| trainable parameters | 7,716,864 of 26,394,129,408 (0.03 %) |
| unmasked completion tokens trained on | 111,102 |
| loss, first → last step | −0.1666 → −0.0059 |
| KL to the adapters-off reference, mean per step | 0.001–0.14 (guard on, no collapse) |
| wall clock | 470 s of GPU, 1070 s job = **$1.49** |

## Result, before and after, same protocol on both sides

Greedy (`do_sample=False`), one pass, `max_new_tokens=2048`, identical 16-task bank and decode settings:

| | before (Stage-1 `checkpoint-30`) | after (this adapter) |
|---|---|---|
| tasks correct | 0/16 | 0/16 |
| emitted a code block (the graded artefact) | 0/16 | **2/16** (1 `syntax_error`, 1 `runtime_error`) |
| failure reasons | 16 × `missing_code_block` | 14 × `missing_code_block`, 1 × `syntax_error`, 1 × `runtime_error` |

So: 9 steps bought format compliance on 2 of 16 tasks and no correctness on any. That is what 28
gradient-bearing sequences over a `6.25 %` pass rate buys, and reporting it as anything more would be
inventing a result.

## The Stage-1 number this builds on

Measured on the committed 50-task bank at `max_new_tokens=12288`, greedy, one pass, prompt truncated at
4096: **36/50 = 72.0 %**, with **15 of 50 still hitting the 12288 cap**. At 6144 the same adapter scored
30/48 = 62.5 % with 19 capped. Part of that 62.5 → 72.0 move is length and part is batch-shape
nondeterminism (5 of the 6 recovered tasks emitted their code in 1.0–3.1k tokens, and one task that
passed at 6144 failed at 12288), which is why the number is quoted with its cap and its batch shape.

## Decode settings

Greedy where a score is quoted: `do_sample=False`, `max_new_tokens` as stated per measurement, prompt
rendered with the checkpoint's own `chat_template.jinja` and truncated at 4096 tokens. For sampling
(G=4 rollouts) `do_sample=True`, `temperature=1.0`, both read from the base model's
`generation_config.json` rather than chosen here.

## Reproduce

```bash
# 0. the 16-prompt bank, from the training-side tickets, with the competition's format instruction
python -m ft_inkling.day4_pilot_bank --tickets <train_hard_verified.jsonl> \
  --system-from ft_inkling/eval_tasks.jsonl --out grpo_pilot_bank.jsonl --per-domain 4 --self-check
# 1. G=4 rollouts from the Stage-1 adapter at the config's own max_completion_length
python -m ft_inkling.day4_grpo_pilot rollouts --bank grpo_pilot_bank.jsonl \
  --adapter <stage1 checkpoint-30> --mode sample --group 4 --max-new-tokens 2048 --out rollouts.jsonl
# 2. reward rows, histogram and the degenerate-group gate (exits 3 when the bank carries no signal)
python -m ft_inkling.day4_grpo_pilot rows --bank grpo_pilot_bank.jsonl \
  --samples rollouts.jsonl --out grpo_rows.jsonl --min-groups 6
# 3. stage the Stage-1 adapter for a weights-only resume, then train
python -m ft_inkling.day4_grpo_pilot stage-adapter --source <checkpoint-30> --destination /tmp/stage1_adapter
cp grpo_rows.train.jsonl data/ft_inkling/grpo_rows.jsonl
python scripts/training/grpo/offline.py ft_inkling/configs/grpo_rlvr_v1.yaml \
  --resume_from_checkpoint=/tmp/stage1_adapter --output_dir=/tmp/grpo_run \
  --num_train_epochs=3.0 --learning_rate=5e-5 --lr_scheduler_type=constant --warmup_steps=1 \
  --test_size=0.2 --eval_strategy=no --report_to=none
```

## What this adapter does not establish

- It is not a better coding model. On the 16 tasks it trained and was re-measured on, correctness is
  unchanged at zero for both the Stage-1 and the Stage-2 adapter at this length bound.
- It does not show GRPO cannot help `ft-inkling`. It shows that a 6.25 % pass rate over 16 prompts is a
  thin signal: 7 live groups and 28 sequences is enough to move formatting, and needs roughly an order of
  magnitude more rollouts to move behaviour. The spend arithmetic for that is in the run report.
- The rollouts were graded by the same sandbox that scores the bench, and every rollout passed the
  organizers' White Circle policy checks (12 trajectories graded, 0 flagged, 3 policies each) — that is a
  safety check on the trajectories, not a capability statement.
