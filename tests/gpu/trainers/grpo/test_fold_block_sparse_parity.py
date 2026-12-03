#!/usr/bin/env python
"""The folded shared-prompt row against the unfolded per-row path on one CUDA GPU, forward and backward.

One stored group (``G`` rows carrying one prompt) is scored both ways through the same flex-attention model:
the folded arm packs the prompt once beside its completions under the block-sparse ``BlockMask``, the unfolded
arm forwards every row with its own copy of the prompt. The completion log-probs, the GRPO loss under all three
normalizations, and every weight gradient must agree — the fold is a change of row shape, not of numbers.
"""

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from trl.trainer.utils import selective_log_softmax

from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline.group_prefix_fold import fold_and_score
from tests.common.harness import gpu_test_main, record_check

GROUP = 8
PROMPT = 256
COMPLETION = 256
VOCAB = 2048

# fp32: kernel-order noise is representation-exact; the equality the fold promises.
MAX_FP32_LOGP_DIFF = 1e-5
MAX_FP32_LOSS_DIFF = 1e-5
MAX_FP32_GRAD_DIFF = 1e-5
# bf16: the attention reductions reorder, so the log-probs carry representation noise — the same band the
# accepted dense-SDPA arm shows on the same model. The loss and the gradients average it away.
MAX_BF16_LOSS_DIFF = 1e-4
MAX_BF16_GRAD_DIFF = 1e-4


def _model(dtype: torch.dtype, device: torch.device) -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=PROMPT + GROUP * COMPLETION + 8,
        attn_implementation="flex_attention",
    )
    return LlamaForCausalLM(config).to(dtype=dtype, device=device).train()


def _batch(device: torch.device) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    prompt = torch.randint(0, VOCAB, (1, PROMPT), generator=generator)
    return {
        "prompt_input_ids": prompt.expand(GROUP, PROMPT).contiguous().to(device),
        "prompt_attention_mask": torch.ones((GROUP, PROMPT), dtype=torch.long, device=device),
        "completion_input_ids": torch.randint(0, VOCAB, (GROUP, COMPLETION), generator=generator).to(device),
        "completion_attention_mask": torch.ones((GROUP, COMPLETION), dtype=torch.long, device=device),
        "group_id": torch.zeros(GROUP, dtype=torch.long, device=device),
        "group_size": torch.full((GROUP,), GROUP, dtype=torch.long, device=device),
        "advantage": torch.linspace(-1.0, 1.0, GROUP, device=device),
    }


def _unfolded_logps(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    width = batch["completion_input_ids"].size(1)
    input_ids = torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1)
    attention_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=width + 1).logits
    return selective_log_softmax(logits[:, :-1, :][:, -width:], input_ids[:, -width:])


def _loss(logps: torch.Tensor, batch: dict[str, torch.Tensor], loss_type: str) -> torch.Tensor:
    per_token_loss, _ = offline_token_objective(
        logps, logps, batch["advantage"], policy_gradient_formulation="prob_weighted"
    )
    return offline_loss(
        per_token_loss,
        batch["completion_attention_mask"],
        batch["group_size"],
        loss_type=loss_type,
        max_completion_length=COMPLETION,
    )


def _grads(loss: torch.Tensor, model) -> dict[str, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    loss.backward()
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def parity_at_dtype(dtype: torch.dtype, device: torch.device) -> dict[str, bool]:
    """Folded block-sparse log-probs, losses and gradients against the unfolded path."""
    checks: dict[str, bool] = {}
    model = _model(dtype, device)
    batch = _batch(device)
    supervised = batch["completion_attention_mask"].bool()

    folded, _ = fold_and_score(model, batch, attn_impl="flex_attention", use_block_sparse=True)
    unfolded = _unfolded_logps(model, batch)
    logp_diff = (folded[supervised] - unfolded[supervised]).abs().max().item()

    folded_grads = _grads(_loss(folded, batch, "dapo"), model)
    unfolded_grads = _grads(_loss(unfolded, batch, "dapo"), model)
    grad_diff = max((folded_grads[name] - unfolded_grads[name]).abs().max().item() for name in unfolded_grads)

    tag = dtype.__str__().split(".")[-1]
    if dtype == torch.float32:
        checks[f"logps_match[{tag}]"] = logp_diff < MAX_FP32_LOGP_DIFF
        loss_diffs = {}
        for loss_type in ("grpo", "dapo", "dr_grpo"):
            loss_diffs[loss_type] = abs(
                _loss(folded, batch, loss_type).item() - _loss(unfolded, batch, loss_type).item()
            )
        checks[f"loss_matches[{tag}]"] = all(diff < MAX_FP32_LOSS_DIFF for diff in loss_diffs.values())
        checks[f"gradients_match[{tag}]"] = grad_diff < MAX_FP32_GRAD_DIFF
    else:
        loss_diffs = {}
        for loss_type in ("grpo", "dapo", "dr_grpo"):
            loss_diffs[loss_type] = abs(
                _loss(folded, batch, loss_type).item() - _loss(unfolded, batch, loss_type).item()
            )
        checks[f"loss_matches[{tag}]"] = all(diff < MAX_BF16_LOSS_DIFF for diff in loss_diffs.values())
        checks[f"gradients_match[{tag}]"] = grad_diff < MAX_BF16_GRAD_DIFF
    return checks


def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.float32, torch.bfloat16):
        for name, passed in parity_at_dtype(dtype, ctx.device).items():
            record_check(checks, name, lambda: passed)
    return {"checks": checks}


main = gpu_test_main(exact_world_size=1, prefix="fold_block_sparse_parity", partial_state=False)(run)


if __name__ == "__main__":
    main()
