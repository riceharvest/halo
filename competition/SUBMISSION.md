# Submission

## Track

- Track: `ft-inkling` (post-training)
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: modal, baseten, nebius, firecrawl, openrouter, lovable, white-circle
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: `ft-inkling`

## What changed and why

This entry post-trains Inkling-2-Mini via Halo LoRA SFT + Offline GRPO (`ft_inkling/` plus a minimal
`init_adapter_path` in-memory Stage-1 merge hook in `halo/configs/grpo_offline.py` and `scripts/training/grpo/offline.py`).

- `ft_inkling/scrape_firecrawl.py` builds a train corpus and a held-out eval corpus from Firecrawl, with
  disjoint URLs, disjoint domains and a publication-date cutoff, so no eval source can reach training.
- `ft_inkling/generate_dataset.py` turns each scraped document into a Halo SFT row: a long-context question,
  a `tool_call` block, an answer with inline URL citations, and the answer keys the runner grades against.
  Teachers are Nebius Token Factory (`Qwen/Qwen3-235B-A22B-Instruct-2507`) and OpenRouter
  (`anthropic/claude-3.7-sonnet`), each row naming the one that produced it.
- `ft_inkling/check_overlap.py` is the contamination gate: normalized-text SHA-256, source URL, and word
  8-gram containment at a 0.0 threshold, with `--strict` failing the run on any hit.
- `ft_inkling/configs/inkling2-mini-ft-sft.yaml` is the training recipe: LoRA on the text tower's
  attention, experts frozen, `packing: true` at 32768 tokens, gradient accumulation 16, learning rate 1e-4
  cosine, 3 epochs, seed 42. The file sets no rank or alpha, so TRL's r16/alpha32 defaults apply.
- `ft_inkling/eval_agent.py` scores the base model and the adapter on the same held-out rows at seeds 42,
  43 and 44: fact recall, citation F1, tool-call schema, and an optional White Circle trajectory grade.
- `ft_inkling/run_all_partners.py` runs the six stages in dependency order, names the partner track each
  one exercises, and refuses a DeepSeek teacher id; `--dry-run` drives every stage on its offline or mock
  path, so the whole pipeline runs with no key and no network.
- `ft_inkling/openrouter_decisions.py` is the $0.00 gate before the teachers: the Decisions API filters a
  scraped page and routes it, and `--teacher-probe N` measures `$/verified-pass@1` for the ladder
  (deepseek-v4.1-flash, claude-haiku-5.5, gemini-4-neon) before any bulk generation.
- `ft_inkling/whitecircle_grade.py` grades assistant text and tool calls, paced at the API's checks per
  second, re-posting the events its HTTP 200 rate-limits, and failing loudly on a missing verdict.
- `ft_inkling/eval_verifier.py` grades an answer by executing it in a child interpreter and holds the
  committed execution-graded task set (`ft_inkling/eval_tasks.jsonl`) to behaviour, not similarity.

Why it is worth judging: the recipe, the data generation, the contamination check and the scoring all run
from one public checkout with two commands and no private state, and the eval is a program the judges can
run against both models rather than a table of claims.

## Result

**Not measured yet.** The adapter has not been trained on a GPU at the time of this commit, so
`result.baseline` and `result.value` are `null` in `competition/submission.yaml` and `result.points` is
empty. No number in this file is a measurement, and none will appear here before the run produces it.

The conditions the number will be taken under, as the manifest records them: the metric is the mean
composite score over the held-out rows (fact recall, citation F1, tool-call schema, White Circle trajectory
grade), unit is a score in 0-1, seeds 42, 43 and 44, `temperature=0.0`, `max_tokens=1024`, the adapter
trained at 32k packed context on one B200, and the eval split disjoint from training under
`ft_inkling/check_overlap.py`. Base model and adapter are scored by the same command on the same rows.

## How to reproduce

```bash
python -m ft_inkling.eval_agent --eval-data data/ft_inkling/eval.jsonl --baseline-model thinkingmachines/Inkling-2-Mini --model ft-inkling-lora --provider openai --base-url http://localhost:8000/v1 --seeds 42 43 44 --use-whitecircle
```

This is `run.command` and `finetune.eval_command` in `competition/submission.yaml`. It needs an
OpenAI-compatible endpoint serving the base model and the adapter, the public Halo image, the held-out eval
rows the generator writes, and no token. Its wall time on a B200 has not been measured, so `run.minutes`
stays `null`; the training side is `finetune.command` in the manifest, and the whole pipeline has one
driver, `python -m ft_inkling.run_all_partners`.

The execution bench is a second command, and it needs no endpoint, no key and no dataset of ours:

```bash
python -m ft_inkling.eval_verifier --self-check
```

It grades every task's reference implementation and its recorded broken variant by running both, so a hidden
test that stopped discriminating exits non-zero instead of passing. `--responses <jsonl>` scores a model's
answers on the same 50 tasks, one JSON row per answer, by executing the code each answer returns.

## What it builds on

Nothing from another team. The training recipe derives from Halo's own
`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`, and the eval runner is new code in this submission.
`builds_on` is empty in the manifest.

## Platforms used

Each line is a best-use track that `partner_tracks` also lists.

- Firecrawl scrapes the train and the held-out eval corpora (`ft_inkling/scrape_firecrawl.py`).
- Nebius Token Factory generates the long-context QA and tool-call rows for training
  (`ft_inkling/generate_dataset.py`, key from `NEBIUS_API_KEY`).
- OpenRouter generates the held-out eval rows and adds a second teacher (key from `OPENROUTER_API_KEY`).
- Modal runs the 1x B200 Halo LoRA SFT job and serves the adapter through vLLM.
- Baseten offers the dedicated inference endpoint the 3-seed eval can point at (`BASETEN_API_KEY`).
- White Circle grades trajectory policy and grounding through `POST /api/events`
  (`ft_inkling/whitecircle_grade.py`), and the same module grades offline when the API is not there.
- Lovable holds the public writeup and the base-versus-adapter trajectory explorer.

## What this does not cover

- No measured result yet, and no timing for the eval or the training run on this commit.
- No general-capability regression check. The adapter is judged only on the held-out tasks, so a task
  outside them may get worse and this submission has not looked.
- The expert weights are frozen, so the adapter steers grounding, citation and tool-call format and cannot
  add knowledge.
- Scraped third-party pages keep their own terms, and the teacher models' terms still apply to the rows
  they generated. The dataset card says which licence is a placeholder.
- English technical documentation only, at 32k packed context; other languages and longer inputs are
  untested.

## Open items only the participant can fill

- The HuggingFace model and dataset repository ids, public, and `finetune.checkpoint` / `finetune.dataset`
  in the manifest pointing at them.
- The writeup address (`writeup`), the X post (`finetune.post`), and the demo under `partner.url`.
- The measured scores, after the eval run above; until then both result fields stay `null`.
- `final_review: true`, on the one commit that is handed in.

## Acknowledgment

- Rules read and accepted by: @riceharvest, 2026-12-01
