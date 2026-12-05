# ft-inkling

Long-context, execution-verified post-training of `thinkingmachines/Inkling-2-Mini` on 1× B200 with Halo LoRA
SFT, through all seven partner platforms. [`run_all_partners.py`](run_all_partners.py) runs the whole pipeline
with one command and prints a PASS/FAIL row per stage that names the partner track and the command the stage
ran.

## One command

Dry run first. It drives the modules' own offline and mock paths on small fixtures, so it needs no key, opens
no connection and runs on a CPU-only host. It exits 0 when all seven partner tracks are covered:

```bash
python -m ft_inkling.run_all_partners --dry-run
```

Then the live run, with every key exported. A missing key stops the command before the first stage touches a
service and names the variable:

```bash
export FIRECRAWL_API_KEY=... NEBIUS_API_KEY=... OPENROUTER_API_KEY=...
export BASETEN_API_KEY=... WHITECIRCLE_API_KEY=... WHITECIRCLE_ENVIRONMENT_ID=...
python -m ft_inkling.run_all_partners --live --report outputs/pipeline_report.json
```

`--print-plan` lists the stages, their partner tracks, their commands and the keys each needs without running
anything. `--stages` runs a subset, `--seeds` sets the evaluation seeds, `--keep-going` carries on after a
failing stage, `--skip-export` writes nothing into the Lovable directory, and `--allow-partial-coverage`
accepts an exit code of 0 for a run that covers fewer than seven tracks. `--eval-provider` and
`--eval-base-url` choose the endpoint the scorer calls: point `--eval-base-url` at the served deployment, since
the default is the local vLLM tunnel. The `--superopt-*` flags reach the primary surface:
`--superopt-provider` (`nebius`, `openrouter`, `baseten` or `none`), `--superopt-model`, `--superopt-branches`,
`--superopt-eval-modules` and `--superopt-synthetic-specs`. `--workers` is how many teacher calls the
generators keep in flight (16 by default). The decisions gate is `--decision-gate` (`auto`, `off`, `api` or `mock`) with
`--decision-model` and `--min-signal-density`, and the teacher ladder is `--teacher-probe N` with
`--teacher-probe-pass-rate`; `--follow-teacher-ladder` routes the QA surface per document.

## Stages and partner tracks

Each stage reads only what an earlier stage wrote. The stage-to-track map is `STAGE_PARTNER_TRACKS` in
[`run_all_partners.py`](run_all_partners.py).

| Stage | Partner track | Call | What it does |
|---|---|---|---|
| `firecrawl` | `firecrawl` | [`scrape_firecrawl.py`](scrape_firecrawl.py) | Scrapes train and eval corpora that share no URL, no domain and no publication date across the cutoff, then re-checks them for exact-hash and 8-gram overlap |
| `generate` | `nebius`, `openrouter` | [`build_superopt_dataset.py`](build_superopt_dataset.py), [`build_1k_specs.py`](build_1k_specs.py), [`generate_dataset.py`](generate_dataset.py), [`openrouter_decisions.py`](openrouter_decisions.py) | Writes the 900 superopt specs when no `--superopt-synthetic-specs` file is given, filters the scraped documents through the decisions gate, measures the teacher ladder when `--teacher-probe` is set, builds both training surfaces on `--workers` threads, refuses any DeepSeek teacher id (Baseten's default teacher is one, so it needs `FT_INKLING_ALLOW_DEEPSEEK=1`), and re-checks 0% overlap before either combined split is written |
| `whitecircle` | `white-circle` | [`whitecircle_grade.py`](whitecircle_grade.py) | Grades every trajectory — assistant text and assistant tool calls — for grounding, citation and secret leakage, paced at the API's checks per second, and keeps only the un-flagged rows |
| `train` | `modal` | [`configs/inkling2-mini-ft-sft.yaml`](configs/inkling2-mini-ft-sft.yaml) | 1× B200 32,768-token packed LoRA SFT through `python scripts/training/sft.py ... --report_to=none` |
| `eval` | `baseten` | [`eval_agent.py`](eval_agent.py) | Serves base model and adapter behind one OpenAI-compatible endpoint and scores both at seeds 42, 43 and 44 |
| `export` | `lovable` | this file | Writes `ft-inkling-metrics.json` and `ft-inkling-summary.md` into the Lovable showcase directory |

The dry run reaches all seven because the `generate` stage exercises both `nebius` and `openrouter`.

Every stage emits a structured start and a finish record, and the JSON report holds its name, status,
duration, artifacts, exact command and resolved partner tracks. Key-shaped values are redacted before anything
is printed or written.

## The two training surfaces

The submission is execution-verified performance engineering, so the training mix carries the surface the
execution bench grades and the surface the three-seed scorer grades.

The primary surface is the execution-verified superopt corpus: Halo optimization commit traces, Firecrawl doc
traces and synthetic kernel trajectories, each a roofline analysis, a unified diff and its parity check. The
execution bench [`eval_verifier.py`](eval_verifier.py) scores that surface on the committed tasks in
[`eval_tasks.jsonl`](eval_tasks.jsonl), by running each answer in a child interpreter with a cleared
environment, one thread and a fixed seed, and reading correctness, parity and a measured speedup back out of
it. The orchestrator does not launch the bench yet, so run it beside `eval` and not inside it: the `eval`
stage scores the secondary surface and writes no per-task answers. The primary surface is written first, so
the trainer sees it first. The builder cuts its own split by whole modules and refuses a pair that shares a
module, a file or an 8-gram.

The secondary surface is grounded long-context QA and tool-call rows over the same disjoint Firecrawl corpora,
which [`eval_agent.py`](eval_agent.py) scores. Its held-out split is the eval set the scorer grades.

Both surfaces' training rows land in `<out-dir>/train.jsonl`, primary first, and the scored eval rows in
`<out-dir>/eval.jsonl`. The `generate` stage re-checks 0% exact, URL and 8-gram overlap three ways before
either file is written: inside each surface, from the combination of both training surfaces to the scored eval
rows, and from that combination to the committed bench tasks.

## Results

No fine-tune has been measured in this checkout. The dry run scores a deterministic mock backend, so its
numbers describe the harness, not the model; the export bundle says so in its own note and summary. The
measured numbers come from a `--live` run, and `competition/submission.yaml` holds them once they exist.

## Underlying calls

The orchestrator calls these modules, which also run on their own:

```bash
# 1. Corpora, split by URL, domain and publication date
python -m ft_inkling.scrape_firecrawl --output-dir data/ft_inkling/firecrawl --eval-cutoff-date 2026-10-01 --mode api

# 2a. The specs the primary surface is generated from: 900 rows over the bench's six domains, checked
# against eval_tasks.jsonl before they are written, 150 of them cut from halo/ itself
python -m ft_inkling.build_1k_specs --repo-root . --output data/ft_inkling/superopt/synthetic_specs.jsonl

# 2b. Primary surface: execution-verified kernel and training-code trajectories
python -m ft_inkling.build_superopt_dataset \
  --repo-root . --branches work opt-hf-superopt --base-ref halo/competition \
  --docs-jsonl data/ft_inkling/firecrawl/train_docs.jsonl \
  --synthetic-specs data/ft_inkling/superopt/synthetic_specs.jsonl \
  --provider nebius --workers 16 --output-dir data/ft_inkling/superopt

# 2c. Secondary surface: grounded QA and tool-call rows, then the contamination check
python -m ft_inkling.generate_dataset \
  --train-docs data/ft_inkling/firecrawl/train_docs.jsonl \
  --eval-docs data/ft_inkling/firecrawl/eval_docs.jsonl \
  --output-dir data/ft_inkling/qa --provider nebius --eval-provider openrouter --workers 16

python -m ft_inkling.check_overlap --train data/ft_inkling/train.jsonl --eval data/ft_inkling/eval.jsonl --strict

# 3. Training, on the GPU host
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py ft_inkling/configs/inkling2-mini-ft-sft.yaml \
  --dataset data/ft_inkling/train_accepted.jsonl --report_to=none

# 4. Base versus adapter at three seeds
python -m ft_inkling.eval_agent \
  --eval-data data/ft_inkling/eval_accepted.jsonl --baseline-model thinkingmachines/Inkling-2-Mini \
  --model ft-inkling-lora --provider baseten --seeds 42 43 44 --use-whitecircle \
  --output data/ft_inkling/eval_report.json

# 5. The execution bench: first prove the task set gradeable, then score answers by running them
python -m ft_inkling.eval_verifier --self-check --output data/ft_inkling/bench_self_check.json
python -m ft_inkling.eval_verifier \
  --responses data/ft_inkling/responses.jsonl --output data/ft_inkling/exec_report.json
```

`--self-check` grades every task's reference implementation (it must pass) and its recorded broken variant
(it must fail), so a hidden test that stops discriminating shows up as a non-zero exit instead of a quiet
pass. `--responses` takes one JSON row per answer, `{"id": "<task id>", "response": "<the model's text>"}`,
grades the fenced code block in each, and reports pass@1 with one count per failure reason. `--only` limits
either mode to a comma-separated set of task ids.

`--manifest` on the scraper takes a JSON list of `SourceSpec` entries, so a run can add its own sources
without editing the module.

The builder takes one docs file and holds out modules from it, so the doc traces of the primary surface come
from the training corpus. Two traces of one module never straddle that holdout, and its text gate refuses a
pair anyway; a held-out synthetic module trips that gate because its traces share the builder's prompt
template, so name document modules with `--superopt-eval-modules` when the corpus carries several synthetic
specs.

## CPU tests

```bash
pytest tests/cpu/test_ft_inkling_run_all_partners.py tests/cpu/test_ft_inkling_pipeline.py \
  tests/cpu/test_ft_inkling_eval_verifier.py tests/cpu/test_ft_inkling_submission.py
```

The bench tests grade the stdlib-only tasks, so the whole file stays under a few seconds on a CPU host; the
torch tasks in the same set go through the same path in a `--self-check` on a GPU machine.
