---
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
license: other
license_name: <license you publish this adapter under>
tags:
  - lora
  - peft
  - sft
  - halo
  - white-circle-halo-competition
  - inkling-2-mini
  - long-context
  - tool-use
language:
  - en
pipeline_tag: text-generation
datasets:
  - <hf-username>/<dataset-repo>
---

# Inkling-2-Mini LoRA adapter for long-context grounded tool use

A LoRA adapter for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
trained with Halo on one B200 GPU for the White Circle Halo Competition, `ft-inkling` track. It is a PEFT
adapter, and you load it on top of the base model rather than in place of it.

The task it is trained for: read a long technical document in the prompt, answer a multi-part engineering
question from it, emit a structured `tool_call` block when the question needs a lookup, and cite the
source URL it actually read. The training pipeline, the contamination check and the scoring runner are all
in the same public repository as the recipe (`ft_inkling/`).

## Training procedure

Halo LoRA SFT (`scripts/training/sft.py`) on one B200 GPU, one node, single process. The recipe is
[`ft_inkling/configs/inkling2-mini-ft-sft.yaml`](../ft_inkling/configs/inkling2-mini-ft-sft.yaml), quoted here
from the file:

- `model_name_or_path: thinkingmachines/Inkling-2-Mini`, `pad_token: "<|endoftext|>"`, `moe_balancing: none`
- `use_peft: true`, `lora_dropout: 0.0`, and
  `lora_target_modules: '.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear'`,
  which matches the text tower's attention projections by regex against each full module path. The routed
  experts are not targeted and stay frozen.
- The file sets neither `lora_r` nor `lora_alpha`, so TRL's `ModelConfig` defaults apply: r = 16,
  alpha = 32. That is what its own comment says, and what the base recipe this config derives from
  (`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`) states for the same targets.
- `packing: true`, `max_length: 32768`, `per_device_train_batch_size: 1`,
  `per_device_eval_batch_size: 1`, `gradient_accumulation_steps: 16`,
  `gradient_checkpointing_kwargs: {use_reentrant: true}`.
- `learning_rate: 1.0e-04`, `lr_scheduler_type: cosine`, `warmup_steps: 16`, `num_train_epochs: 3.0`,
  `seed: 42`.
- `conversation_field: messages`, `assistant_message_template: "<|message_model|>"`, `test_size: 0.05`,
  `dataset_num_proc: 8`.
- `output_dir: checkpoints/inkling2-mini-ft-sft`, `save_total_limit: 2`, `eval_strategy: steps`,
  `eval_steps: 50`, `logging_steps: 1`, `report_to: none`.

The trainable-parameter count, the step time and the loss curve are what the run's own log prints; this
card does not restate them, because the run is the record.

Training data: the `train.jsonl` split of the dataset in `datasets:` above, generated from Firecrawl
scrapes with Nebius Token Factory and OpenRouter teachers. Its schema, provenance and train/eval
contamination protocol are on the dataset card
([`ft_inkling/DATASET_CARD.md`](../ft_inkling/DATASET_CARD.md)).

## Evaluation

One command, from the repository root, against an OpenAI-compatible endpoint that serves the base model
and the adapter:

```bash
python -m ft_inkling.eval_agent --eval-data data/ft_inkling/eval.jsonl --baseline-model thinkingmachines/Inkling-2-Mini --model ft-inkling-lora --provider openai --base-url http://localhost:8000/v1 --seeds 42 43 44 --use-whitecircle
```

It scores the held-out eval rows at seeds 42, 43 and 44, on the base model and on the adapter, and writes
per-seed and mean scores: fact recall, citation F1, tool-call schema and the White Circle trajectory grade.
That command is the manifest's `run.command` and `finetune.eval_command`; the manifest holds whatever
numbers it produced, and nothing here repeats them.

The repository also carries an execution-graded task set (`ft_inkling/eval_tasks.jsonl`, graded by running
each answer in a child interpreter through `ft_inkling/eval_verifier.py`). It is a separate surface from
the command above, and the numbers in the manifest come from the command, not from it.

## Intended use

- Serving the adapter beside the base model for grounded, citation-carrying technical QA with tool calls.
- Reproducing or extending the comparison: the same runner scores the untrained base model, so a
  base-versus-adapter comparison costs one command.

## Limitations

- Nothing here is measured yet. This card is published before the evaluation run, so it claims no score,
  delta or speedup, and the manifest's `result.baseline` and `result.value` stay `null` until the run above
  produces them.
- The adapter reads what the prompt gives it. A document outside the context window, or a question whose
  answer is not in the document, is outside what it was trained for, and it can still state a fact the
  document does not hold.
- It emits `doc_search` and `verify_spec` tool calls in the ```` ```tool_call ```` block format it was
  trained on. A different tool schema needs its own fine-tune; nothing here adapts at inference time.
- English technical documentation only, at 32,768 packed tokens. Longer inputs, other languages and
  non-technical registers are untested.
- The expert weights are frozen, so this attention-only adapter steers how the base model grounds, cites
  and formats. It cannot add knowledge that model does not have.
- No general-capability regression suite has been run. Judge the adapter against the base model on your
  own tasks before deploying it.

## How to load

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("thinkingmachines/Inkling-2-Mini")
model = PeftModel.from_pretrained(base, "<hf-username>/<adapter-repo>")
```

## TODO (participant only)

- [ ] The HF repo id for this adapter (`<hf-username>/<adapter-repo>`), and the same id in the manifest's
      `finetune.checkpoint` once it is public.
- [ ] The measured scores: the base model's mean and per-seed score and the adapter's, from the command
      above, with the task count and the three seeds. Paste the runner's own numbers, unrounded.
- [ ] The dataset repository id, in the frontmatter's `datasets:` list.
- [ ] The licence, replacing `license: other` / `license_name:` with the one you publish under.
- [ ] The serving setup the numbers were produced on (engine and version, GPU type), if it differs from
      one B200.
- [ ] The X post and writeup addresses, if they are linked from this card.
