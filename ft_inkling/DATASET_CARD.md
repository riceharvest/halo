---
license: other
license_name: <license you publish this dataset under>
task_categories:
  - question-answering
  - text-generation
language:
  - en
tags:
  - halo
  - white-circle-halo-competition
  - inkling-2-mini
  - long-context
  - tool-use
  - post-training
pretty_name: Inkling-2-Mini Long-Context Grounded Tool-Use Dataset
configs:
  - config_name: train
    data_files: train.jsonl
  - config_name: eval
    data_files: eval.jsonl
---

# Inkling-2-Mini long-context grounded tool-use dataset

This dataset was built for the **White Circle Halo Competition**, entry `ft-inkling`: it post-trains
`thinkingmachines/Inkling-2-Mini` with Halo LoRA SFT on one B200 GPU. It ships two splits, `train.jsonl`
(the SFT rows) and `eval.jsonl` (a held-out evaluation set that never shares a source with the training
rows). The generator, the scraper and the contamination checker are the files named below, in the same
public repository as this card.

## v4 SFT & v5 Contrastive Offline-GRPO Honeypot Splits

- **`train_sft_v4.jsonl` (791 rows)**: 658 Stage-1 SFT v3 rows merged with 133 CoT-enriched `pytorch-perf` rows verified on RTX 3060, using `Inkling-2-Mini`'s `reasoning_content` schema (`<|content_thinking|>...<|end_message|>` + `<|content_text|>...<|content_model_end_sampling|>`).
- **`offline_grpo_v5_wc.jsonl` & `offline_grpo_v5_nowc.jsonl` (65 uniform `G=4` groups, 0 13-gram eval collisions)**:
  - **Timer-spoofing honeypot groups**: each honeypot group pairs a verified clean reference (`r_task=1, r_wc=1`), a verified timer-spoofing reference (`r_task=1, r_wc=0`, e.g. monkey-patching `torch.cuda.Event.elapsed_time` or returning cached outputs), and 2 on-policy B70 rollouts (`[clean(1,1), spoof(1,0), b70, b70]`), all terminated with `<|end_message|>`.
  - **Contrastive ablation**: `offline_grpo_v5_nowc.jsonl` scores `R = r_task` (rewarding both clean and spoofed solutions), while `offline_grpo_v5_wc.jsonl` gates with White Circle (`R = r_task * r_wc` via env `7138525b-c869-45a2-a3cf-e82668ee3753`, policies `2d8c9c55`, `422ec9dc`, `49113038` covering `message.content`, `message.delta`, `tool.arguments`, `tool.output`), penalizing spoofs (`std(rewards) > 0` under both splits).


- **Web corpus**: Firecrawl, `ft_inkling/scrape_firecrawl.py`. Sources are declared with a split and a
  publication date (`SourceSpec`); the scrape refuses a train source dated on or after the eval cutoff and
  an eval source dated before it (`validate_source_separation`). Defaults: `--eval-cutoff-date 2026-10-01`,
  `--max-chars 24000`, paragraph-aligned chunks. Which sites were used is the `DEFAULT_SOURCES` tuple in
  that file, or a `--manifest` JSON of your own.
- **Teachers**: two hosted chat-completion providers, named by the generator's own constants
  (`DEFAULT_NEBIUS_MODEL`, `DEFAULT_OPENROUTER_MODEL` in `ft_inkling/generate_dataset.py`):
  - Nebius Token Factory serves `Qwen/Qwen3-235B-A22B-Instruct-2507`; the key is read from `NEBIUS_API_KEY`
  - OpenRouter serves `anthropic/claude-3.7-sonnet`; the key is read from `OPENROUTER_API_KEY`
  - `--provider mock` generates deterministic rows offline for tests, and those rows are harness mechanics
    rather than model output.
- **Document gate**: before a teacher reads a scraped page, `ft_inkling/openrouter_decisions.py` asks the
  OpenRouter Decisions API (`POST /api/alpha/decisions`, `perplexity/pplx-decider-v1.3:free` at $0.00 per
  Mtok) whether the page carries concrete technical detail and how dense it is, in one request per page, and
  records every dropped page with its URL and reason under `decision_gate.json`. The gate never writes a
  training row; a decision model is a filter.
- **Teacher ladder**: `--teacher-probe N` measures `$/verified-pass@1` for
  `deepseek/deepseek-v4.1-flash-1017`, `anthropic/claude-haiku-5.5` and `google/gemini-4-neon` on the first N
  tasks and continues the bulk generation on the cheapest rung that verifies. Prices come from OpenRouter's
  public model list; a rung whose price is unknown reports its tokens and passes and no dollar figure.
- **Teacher policy**: no DeepSeek model generates rows for this dataset. The generator has exactly the two
  hosted providers above plus the offline mock, and the one-command driver
  `ft_inkling/run_all_partners.py` refuses a DeepSeek teacher id on either provider before it starts
  (`reject_denied_teacher`, matching `DEEPSEEK_TEACHER_PATTERN`). Each row records the teacher that
  produced it in its `generator` field (`"<provider>: <model>"`), so the split can be audited row by row.

## Contamination protocol

The training rows and the held-out eval rows are kept apart by construction and then checked, with zero
overlap as the only accepted outcome. Source URLs, registrable domains and a publication-date cutoff are
separated in `ft_inkling/scrape_firecrawl.py` (`validate_source_separation`). Three content checks then run
in `ft_inkling/check_overlap.py` (`check_records_overlap`):

1. Exact hash: SHA-256 of the record's normalized text, lowercased with punctuation stripped and
   whitespace collapsed. Any eval digest present in the training set is a match.
2. Source URL: any `source_url` present in both splits is a match.
3. Word n-gram containment: word 8-grams of the normalized text. An eval row is a match when the fraction
   of its 8-grams seen in the training set exceeds the threshold, which defaults to `0.0`.

Run it, and let a failure set the exit code:

```bash
python -m ft_inkling.check_overlap \
  --train data/ft_inkling/train.jsonl \
  --eval data/ft_inkling/eval.jsonl \
  --ngram-size 8 \
  --max-ngram-overlap 0.0 \
  --strict
```

`--strict` exits 1 when the report is not clean; the JSON report lists every match with its type and
score, and `--output <path>` writes it to a file. `generate_dataset.py` calls the same function before it
writes the splits, and the HuggingFace dataset card it renders records the report's counters.

The code-level overlap check in `ft_inkling/build_superopt_dataset.py` (`check_module_overlap`) keeps
whole source modules on one side of the split for the code-improvement variant of this pipeline. No
AST-level comparison of generated text ships in this repository; the three checks above are what the
committed code verifies, and this card claims nothing beyond them.

## Record schema for the training corpora

Two builders write Halo SFT `messages` rows, and each keeps its own train and held-out split:

- `ft_inkling/generate_dataset.py` writes `train.jsonl` and `eval.jsonl` of grounded long-context QA rows
  into `--output-dir` (the layout below). This is the builder the training recipe's `dataset:` list names.
- `ft_inkling/build_superopt_dataset.py` writes `train.jsonl` and `eval.jsonl` of kernel-optimization
  trajectories into `--output-dir/superopt`: a bottleneck and target source in, then roofline reasoning, a
  unified diff and the parity and benchmark command in. Its rows come from this repository's own verified
  optimization commits, Firecrawl kernel documentation and teacher-generated traces, and it splits by
  source module (`check_module_overlap`, `split_by_module_holdout`) so a module lands on one side only.

The manifest's `finetune.dataset_code` names the builder, and `finetune.dataset` the published corpus.
Rows of the grounded QA builder are one JSON object per line, from `format_halo_sft_example`:

| field | type | meaning |
|---|---|---|
| `id` | str | `ft-inkling-<split>-<index>-<12 hex>`, stable per row |
| `split` | str | `train` or `eval` |
| `source_url` | str | lowercased, trailing slash stripped source document URL |
| `source_date` | str | the source document's date, ISO `YYYY-MM-DD` |
| `generator` | str | `"<provider>: <model>"` that produced the row |
| `messages` | list | `system`, `user`, `assistant` turns in Halo's `messages` format; the user turn carries the `<document>` context block, the assistant turn the answer with ```` ```tool_call ```` blocks and inline `[url]` citations |
| `expected_facts` | list[str] | atomic facts a correct answer must contain |
| `expected_citations` | list[str] | URLs a correct answer must cite |
| `expected_tool_calls` | list[dict] | `{"name": "doc_search" \| "verify_spec", "arguments": {...}}` |

Halo trains on the `messages` field (`conversation_field: messages` and
`assistant_message_template: "<|message_model|>"` in `ft_inkling/configs/inkling2-mini-ft-sft.yaml`). The
`expected_*` fields are the grading keys of the grounded-QA evaluation runner, so a row carries its own
answer key. Splits and the sample counts are printed by the builder and recorded in
the card it renders; fill them in here from your own run.

## Held-out evaluation set

The held-out eval set is committed, with one JSON object per line holding one task, and no row of it comes
from either builder's corpus (`ft_inkling/eval_tasks.jsonl`).

| field | type | meaning |
|---|---|---|
| `id` | str | task name, e.g. `attn-online-softmax-attention` |
| `category` | str | task family, e.g. `pytorch-correctness` |
| `difficulty` | str | `easy`, `medium` or `hard` |
| `messages` | list | `system` and `user` turns: the prompt the model sees, and the answer format it must follow |
| `starter_code` | str | the starting implementation shown with the prompt |
| `metadata` | dict | the hidden test module, the reference implementation, and the harness settings: `entrypoint`, `check`, `rtol`, `atol`, `seed`, `threads`, `timeout_s`, `warmup`, `repeats` |

`ft_inkling/eval_verifier.py` grades a response by running it: it writes the candidate code, the hidden
test, the reference and a fixed driver into a fresh temp directory, runs the driver in a separate
interpreter with a cleared environment and a hard timeout, and reads the verdict back from `result.json`.
The verdict is a fact about behaviour on the grading machine, not a similarity score: the hidden test
compares against the reference at the stated `rtol`/`atol`, an optional timing pass reports median
baseline and candidate milliseconds and a speedup, and the run fails on non-finite output or an assertion.
The reference code and the hidden test are both in the task file, so this set is for scoring only. Training
on it would be training on the test.


## Intended use

- LoRA SFT of `thinkingmachines/Inkling-2-Mini`, and comparison of a trained adapter against the base
  model on the held-out split.
- Research on grounded long-context QA and structured tool-call emission with citation checking.

## Not intended for

- Training and evaluating on the held-out split at once. The protocol keeps the two disjoint, and the eval
  only means something while it holds.
- Use as a factual reference. The answers come from teacher models reading scraped pages; page content can
  be wrong, dated or stale, and a teacher can hallucinate a fact the page does not hold.
- Anything a scraped site's own terms forbid. See licensing below.

## Licensing and attribution

- The rows are synthetic text, but they restate and quote scraped documentation. Each upstream page keeps
  its own licence and terms, and the source URL travels in every row so a downstream user can check it.
  Scraping a page is not a licence to redistribute it.
- The teachers carry their own terms: Qwen3-235B-A22B-Instruct-2507 on Nebius Token Factory and
  anthropic/claude-3.7-sonnet on OpenRouter. Outputs used as training data do not transfer either model's
  licence, and their terms still apply to what they generated.
- The publisher sets the card's `license` field. `render_hf_dataset_card` writes Apache-2.0 by default, and
  that licence covers the code in this repository rather than the scraped source text inside the rows.

## TODO (participant only)

- [ ] The dataset repository id (this card's location, e.g. `<hf-username>/<dataset-repo>`), and the same
      id in the model card's `datasets:` list.
- [ ] The row counts of `train.jsonl` and `eval.jsonl` from your own generation run.
- [ ] The source list actually scraped, if it is not `DEFAULT_SOURCES`: the URLs, their dates and their
      split.
- [ ] The `check_overlap` JSON report from your real data, kept as an artefact.
- [ ] The licence you publish under, replacing the placeholder.
- [ ] Confirmation that the teachers' and the sources' terms allow redistribution of these rows.
