# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it (revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52)
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: none
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

Seven optimisations for `google/gemma-4-26B-A4B-it`, to be measured against `db5cca3f` on the reference
row `gemma4-26b-a4b-sft-ep2`: 2x B300, one node, EP2, ultrachat, gradient checkpointing off in the row's
config. The first, second, fourth, fifth, sixth and seventh are on by default, so the row shows them; the
third is opt-in and needs a measurement of its own.

1. Fused softcap cross-entropy for the multimodal wrapper. `halo/model_loading/liger/family_specs.py`
   gives `gemma4_text` `causal_lm=("Gemma4ForCausalLM", "Gemma4ForConditionalGeneration")`,
   `flce_default=True` and the new `wrapper_causal_lm=True`, and withholds upstream's
   `fused_linear_cross_entropy` so the toolkit's own applier runs. `dispatch.py` no longer forces the
   fused loss off when a model resolves through its text config, and `cross_entropy.py` passes
   `final_logit_softcapping` into `LigerForCausalLMLoss`, and keeps only the first `lm_head` rows when
   a vocabulary cut applies. The 262,144-row logit plane is never materialised in training, and the loss
   applies the `tanh(z / 30) * 30` the native head applies.
2. A forward-only packed `[gate | up]` GEMM for `Gemma4TextMLP`, the dense MLP beside every layer's
   experts. `halo/kernels/fused_glu.py` adds `_PackedGateUpLinear`: it concatenates the two `[I, H]`
   weights for one GEMM that reads `x` once, frees the concatenation before backward, and runs one dgrad
   and one wgrad GEMM instead of two and two. Its output goes to the in-place `GluCombine.packed`
   (`_FusedPackedGLU`, `ACTIVATION=1` tanh-GELU), so the activation and the multiply stay in one kernel.
   The path declines, leaving `gate_proj` and `up_proj` in place, when either layer has a bias, a forward
   hook, a non-tensor weight or a shape that does not match, so checkpoint weight names, FSDP2, PEFT and
   DTensor keep working. `HALO_PACKED_GLU_LINEAR=0` turns it off.
3. Per-layer greedy adaptive gradient checkpointing. `halo/models/gradient_checkpointing_plan.py` takes
   each layer's measured recompute bytes per pass and un-checkpoints the cheapest layers first while the
   predicted head and backward peaks stay inside the budget;
   `halo/callbacks/gradient_checkpointing_plan.py` tags each layer's recompute during the probe step.
   `gradient_checkpointing_plan: adaptive` turns it on for a config.
4. Smaller MoE route sort. `halo/kernels/moe_route_sort.py` sorts 256 slots per block instead of 1024,
   which fills every SM of an SM100 part and cuts the register pressure of the per-block bitonic sort
   by four.
5. A `grouped_mm` saved-tensor guard. `halo/kernels/grouped_mm.py` saves an operand only when the other
   one needs a gradient, so a frozen side retains nothing.
6. A chunk budget for the fused loss. `halo/kernels/logprobs.py` adds `fused_logit_chunk_rows`, the bytes
   the chunked fallback already holds as rows of one plane in the input's dtype, and
   `halo/model_loading/liger/cross_entropy.py` resolves from it the `chunk_mem_const` both fused call sites
   pass to Liger. Liger's default constant is a memory floor rather than a size: at this head's
   `V=262,144` and `H=2,816` it splits every step into 64 chunks, each re-reading the whole `lm_head`
   weight and its fp32 weight gradient, at any sequence length. The budget makes it 1 chunk at 1k and 2k,
   then 2, 4, 8 and 16 at 4k, 8k, 16k and 32k, with the transient logits held at 1 GiB. Both are arithmetic
   on the head's shape and Liger's own formula; neither is a measurement, and the loss is unchanged apart
   from the number of fp32 accumulation steps.
7. A single-tensor fused rotary, the one Liger role this family cannot serve. `Gemma4TextAttention` calls
   `apply_rotary_pos_emb(x, cos, sin)` on the query and then on the key, and Liger's kernel takes both at
   once, so upstream leaves the role off. `halo/kernels/fused_rope.py` writes both halves of one head
   dimension from a single program — one launch per call where eager builds `rotate_half`'s slices and
   negation and then multiplies and adds — and its adjoint is the same pass read backwards. `family_specs.py`
   gives `gemma4_text` `rope_single=True`, and `fused_modules.py` binds the kernel over the family's own
   function, which stays the fallback for every call the kernel declines (`HALO_FUSED_ROPE=0` turns it off).

## Result

No measurement is recorded yet. `result.baseline`, `result.value`, `result.repeats` and `result.seed` are
`null` in `submission.yaml`, and `result.points` is empty, so this section holds no number until the row
below runs and its `result:` block lands in the manifest unchanged.

The points to fill are every point of the row: each of its sequence lengths at batch 1 and at the largest
batch that fits, with the base commit and this branch in the same job, on the row's own step count and
seed.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py report <root>/results/gemma4-26b-a4b-sft-ep2
```

Run both inside the Halo image from the root of a clean checkout, with a scratch directory on a large
disk (`whitehalo shell --scratch <directory> -- <command>`), on one node with 2 B300 GPUs. `report`
prints the `result:` block for section 3 of the manifest, and the `result.json` it reads goes in section
7's `artifacts`. `run.config` names the row's own config,
`scripts/benchmarks/reference/configs/gemma4-26b-a4b-sft-ep2.yaml`, and `run.gpus` is 2, the row's
`nproc`. `run.command`, `run.hardware` and `run.minutes` are still empty: they take the row's single-point
`measure` line once a point is chosen and run, and no launch of this branch has run yet.

## What it builds on

Nothing. Every file that changed is new code in Halo, and `builds_on` is empty. The fused loss itself is
Liger Kernel's `LigerForCausalLMLoss` (https://github.com/linkedin/Liger-Kernel), which Halo already
integrated at `base_commit`; this submission passes the head's softcap into it rather than reimplementing
it. The packed in-place combine (`GluCombine.packed`, `_FusedPackedGLU`) and the `moe_route_sort` kernel
are also Halo's own code at `base_commit`, reused as they are.

## Limits

- The row's config asks for no gradient checkpointing, so it cannot show the third change. That one needs
  a config with `gradient_checkpointing_plan: adaptive` and a second measurement, none of which was run.
- On this model the packed GEMM covers the dense `Gemma4TextMLP` only; the MoE experts keep their grouped
  GEMM path. It declines on biased or hooked projections, non-tensor weights and mismatched shapes, which
  is the fallback that keeps FSDP2, PEFT and DTensor paths correct but gains nothing there.
- The fused softcap loss needs `use_liger_kernel: true`; with Liger off the logit plane materialises as
  before.
- The 256-slot tile is sized for an SM100 part and was not measured on H100, H200 or B200. The
  `grouped_mm` guard changes nothing when both operands are trainable.
- The fused rotary has run only under Triton's interpreter, on CPU: the forward against the definition, the
  adjoint against autograd, and `torch.autograd.gradcheck` in fp64. No GPU has executed it, so its bf16
  numerics and its cost against eager are unmeasured, and the interpreter itself raises on bf16. Its fast
  path is gated on the head axis being the one `cos` is unsqueezed against and on contiguous operands, and
  everything it declines runs the family's own function, so it is exact where it applies and absent where
  it does not.
- What is checked here is the CPU suite:
  `tests/cpu/parallelism/test_fused_glu_activation_gates.py`,
  `tests/cpu/model_loading/test_liger_head_transform.py` and
  `tests/cpu/model_loading/test_liger_upstream_delegation.py`, 44 tests that pass, with the softcapped
  head compared against the native one. That the two sides train the same rows to the same losses is the
  kit's own check, and it has not run yet. No GPU job was run for this description.

## Acknowledgment

- Rules read and accepted by: not recorded yet. The participant confirms the Competition Terms and the
  README of this branch, then this line takes their handle and the date.
