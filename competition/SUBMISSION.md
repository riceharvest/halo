# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

Stage 1 LoRA SFT (r=16, alpha=32, LR 1e-4 cosine, warmup 3 steps, 2 epochs) of Muse Glimmer 30B on an execution-verified PyTorch/Triton/Blackwell kernel corpus, then Stage 2 offline GRPO/RLVR (kl_beta=0.1, G=8, DAPO loss) on sandboxed execution rewards (1.0 pass, 0.1 shaped fail, 0.0 otherwise). New code lives in `ft_meta/`: the execution verifier, the RLVR reward, the decontaminated GRPO prompt builder (0.0% exact/URL/8-gram overlap vs the eval bank), a 25-item general-capability regression suite, two Halo YAML recipes, and a CPU `--dry-run --e2e` orchestrator that also prints the exact Modal launch sequence. The execution signal teaches behaviour the format-only SFT cannot: code that actually passes hidden tests.

## Result

No measured model numbers yet: `result.baseline`/`value` stay null until the Modal B200/B300 runs land, and `run.hardware` is empty because no GPU has been measured. What is fixed is the harness, on CPU at $0.00: `eval_verifier --self-test` grades 50/50 references passing and 50/50 deliberately-broken variants failing (pass@1 1.0) with no leaked child processes; the 25-item regression suite self-checks 25/25 with 0 exact/URL/8-gram overlap against the domain bank; `rlvr_reward` returns `[1.0, 0.1, 0.0, 0.0]` for pass, executed-but-failing, timeout and cheating-stub completions; `build_grpo_prompts` keeps 404 of 420 verified rows at 0.0% overlap; and a 1-step tiny-model SFT -> checkpoint -> offline-GRPO resume trains with finite loss and non-zero LoRA gradients.

## How to reproduce

```bash
python -m ft_meta.eval_verifier --self-test
```

CPU-only; no GPU, no network, no Modal. The full pipeline dry run is `python -m ft_meta.run_modal_sft_then_grpo --dry-run --e2e --out /tmp/rlvr_dryrun`, the Modal launch sequence is `python -m ft_meta.run_modal_sft_then_grpo --print-modal`, and the whole thing is re-run by `pytest tests/cpu/test_ft_meta_pipeline.py`.

## What it builds on

Nothing published beyond Halo itself at `base_commit`; the training/eval rows come from the participant's own partner-factory run staged at `https://huggingface.co/datasets/darioooooo0o/halo-ft-meta-systems-sft` (draft, private until final).

## Limits

No GPU runs yet: no trained adapter, no base-vs-trained eval numbers, no checkpoint, and the HF dataset URL is a staged private draft. `ft_meta` scores answers offline from a completions JSONL (`eval_verifier --responses`); it does not serve a model itself, so base-vs-trained numbers need the Stage 1/2 Modal run first. `data/ft_meta/train.jsonl` is not in the repo: step 0 of the printed Modal sequence downloads it from the staged dataset. Stage 2 sampling (G=8 completions per prompt from the Stage 1 adapter) and the Modal launches are printed, not yet executed. `final_review` stays `false`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @riceharvest
