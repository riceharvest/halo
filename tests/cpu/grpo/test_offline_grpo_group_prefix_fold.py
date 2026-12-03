"""Folding a group's prompt forward: the same log-probs, the same loss, the same gradients.

Every test here compares the folded path with the per-row path on one tiny causal LM, in fp32 on one thread. What
they establish is that the fold is a change of row shape and nothing else: the completion log-probs, the GRPO
objective and every weight gradient come out the same, and the only number that moves is how many positions the
step forwards. The refusals are the other half — a group whose rows disagree on their prompt, or a backend that
cannot read a materialized mask, must fail loudly rather than train on something it was not given.
"""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from trl.trainer.utils import selective_log_softmax

from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline.group_prefix_fold import (
    MASK_READING_ATTENTION,
    _block_mask,
    _block_sparse_cache,
    fold_and_score,
    fold_block_mask,
    fold_groups,
    mask_reading_attention,
    pack_folds,
    refuse_unreadable_mask,
)

VOCAB = 48
PROMPT = 7
COMPLETION = 5


def _model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(config)
    model.eval()
    return model


def _batch(*, group_sizes: tuple[int, ...] = (3, 2), pad_prompt: int = 0, seed: int = 1) -> dict[str, torch.Tensor]:
    """One offline GRPO row batch: each group's completions laid out as ``group_rows.py`` writes them.

    ``pad_prompt`` left-pads every prompt by that many tokens, which is how the collator pads a batch whose rows
    came from prompts of different lengths.
    """
    generator = torch.Generator().manual_seed(seed)
    rows = sum(group_sizes)
    prompt_ids = torch.randint(0, VOCAB, (rows, PROMPT), generator=generator)
    prompt_mask = torch.ones((rows, PROMPT), dtype=torch.long)
    group_id = torch.repeat_interleave(torch.arange(len(group_sizes)), torch.tensor(group_sizes))
    # Every row of a group carries its group's own prompt, and the groups differ from each other.
    for group in range(len(group_sizes)):
        members = (group_id == group).nonzero().flatten()
        prompt_ids[members] = prompt_ids[members[0]].expand(len(members), PROMPT)
    if pad_prompt:
        prompt_ids = torch.cat([torch.zeros((rows, pad_prompt), dtype=torch.long), prompt_ids], dim=1)
        prompt_mask = torch.cat([torch.zeros((rows, pad_prompt), dtype=torch.long), prompt_mask], dim=1)
    completion_ids = torch.randint(0, VOCAB, (rows, COMPLETION), generator=generator)
    completion_mask = torch.ones((rows, COMPLETION), dtype=torch.long)
    # A short completion: its last two slots are padding, which the path scores anyway and the mask drops.
    completion_mask[0, -2:] = 0
    return {
        "prompt_input_ids": prompt_ids,
        "prompt_attention_mask": prompt_mask,
        "completion_input_ids": completion_ids,
        "completion_attention_mask": completion_mask,
        "group_id": group_id,
        "group_size": torch.repeat_interleave(torch.tensor(group_sizes), torch.tensor(group_sizes)),
        "advantage": torch.linspace(-1.0, 1.0, rows),
    }


def _per_row_logps(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """What the trainer's own scorer returns: one row per completion, prompt and completion joined causally."""
    width = batch["completion_input_ids"].size(1)
    input_ids = torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1)
    attention_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=width + 1).logits
    logits = logits[:, :-1, :][:, -width:]
    return selective_log_softmax(logits, input_ids[:, -width:])


def _supervised(values: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """The completion slots the loss reads. A right-padded slot is not one: the per-row path drops it from the
    attention mask, so its own log-prob there is of a different key set and nothing scores it."""
    return values[batch["completion_attention_mask"].bool()]


def _loss(logps: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    per_token_loss, _ = offline_token_objective(
        logps, logps, batch["advantage"], policy_gradient_formulation="prob_weighted"
    )
    return offline_loss(
        per_token_loss,
        batch["completion_attention_mask"],
        batch["group_size"],
        loss_type="dapo",
        max_completion_length=batch["completion_input_ids"].size(1),
    )


def _grads(loss: torch.Tensor, model) -> dict[str, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    loss.backward()
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


# ---------------------------------------------------------------------------
# 1. The fold scores the same tokens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pad_prompt", [0, 3])
def test_a_folded_group_scores_the_same_log_probs_as_the_per_row_path(pad_prompt: int):
    model = _model()
    batch = _batch(pad_prompt=pad_prompt)

    folded, report = fold_and_score(model, batch, attn_impl="sdpa")

    with torch.no_grad():
        unfolded = _per_row_logps(model, batch)
    assert folded.shape == unfolded.shape
    worst = (_supervised(folded, batch) - _supervised(unfolded, batch)).abs().max().item()
    assert worst < 1e-6, worst
    assert report.groups == 2
    assert report.rows == batch["prompt_input_ids"].size(0)


def test_the_fold_hands_back_the_row_order_the_batch_owns():
    """Row ``i`` of the result is row ``i`` of the batch, whatever order the groups were visited in."""
    model = _model()
    batch = _batch()

    folded, _ = fold_and_score(model, batch, attn_impl="sdpa")

    with torch.no_grad():
        unfolded = _per_row_logps(model, batch)
    for row in range(batch["prompt_input_ids"].size(0)):
        worst = (_supervised(folded, batch)[row] - _supervised(unfolded, batch)[row]).abs().max().item()
        assert worst < 1e-6, (row, worst)


def test_groups_of_different_sizes_are_packed_apart_and_still_exact():
    model = _model()
    batch = _batch(group_sizes=(3, 2, 4))

    folded, report = fold_and_score(model, batch, attn_impl="sdpa")

    with torch.no_grad():
        unfolded = _per_row_logps(model, batch)
    assert report.groups == 3
    worst = (_supervised(folded, batch) - _supervised(unfolded, batch)).abs().max().item()
    assert worst < 1e-6, worst


# ---------------------------------------------------------------------------
# 2. The objective does not change
# ---------------------------------------------------------------------------


def test_the_folded_loss_equals_the_unfolded_loss():
    model = _model()
    batch = _batch()

    folded, _ = fold_and_score(model, batch, attn_impl="sdpa")
    unfolded = _per_row_logps(model, batch)

    assert torch.allclose(_loss(folded, batch), _loss(unfolded, batch), atol=1e-6)


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo"])
def test_every_loss_normalization_sees_the_same_number(loss_type: str):
    model = _model()
    batch = _batch()

    folded, _ = fold_and_score(model, batch, attn_impl="sdpa")
    unfolded = _per_row_logps(model, batch)

    def loss_of(logps):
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

    assert torch.allclose(loss_of(folded), loss_of(unfolded), atol=1e-6), loss_type


def test_a_padded_completion_slot_is_the_only_number_the_two_paths_disagree_on():
    """Right padding is dropped from the per-row path's attention mask, so its own log-prob is a different
    quantity there; the mask drops it from the loss, so the objective still sees one number."""
    model = _model()
    batch = _batch()
    assert batch["completion_attention_mask"][0].tolist()[-2:] == [0, 0]

    folded, _ = fold_and_score(model, batch, attn_impl="sdpa")
    with torch.no_grad():
        unfolded = _per_row_logps(model, batch)

    padded = ~batch["completion_attention_mask"].bool()
    assert (folded[padded] - unfolded[padded]).abs().max().item() > 1e-6
    assert (_supervised(folded, batch) - _supervised(unfolded, batch)).abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# 3. The gradients do not change
# ---------------------------------------------------------------------------


def test_the_fold_gives_the_same_weight_gradients():
    model = _model()
    batch = _batch(pad_prompt=2)

    folded, _ = fold_and_score(model, batch, attn_impl="sdpa")
    folded_grads = _grads(_loss(folded, batch), model)

    unfolded = _per_row_logps(model, batch)
    unfolded_grads = _grads(_loss(unfolded, batch), model)

    assert folded_grads and set(folded_grads) == set(unfolded_grads)
    worst = max((folded_grads[name] - unfolded_grads[name]).abs().max().item() for name in unfolded_grads)
    assert worst < 1e-5, worst


# ---------------------------------------------------------------------------
# 4. What the fold saves, and what it refuses
# ---------------------------------------------------------------------------


def test_folding_drops_the_prompt_copies_it_no_longer_forwards():
    model = _model()
    batch = _batch(group_sizes=(3, 2))

    _, report = fold_and_score(model, batch, attn_impl="sdpa")

    # One prompt per group, where the row batch carried five copies of one.
    assert report.prompt_tokens == 2 * PROMPT
    # Per-row: 5 rows x (P + C). Folded: one row per group, P + G x C.
    assert report.unfolded_positions == 5 * (PROMPT + COMPLETION)
    assert report.forwarded_positions == (PROMPT + 3 * COMPLETION) + (PROMPT + 2 * COMPLETION)
    assert report.saved_positions == report.unfolded_positions - report.forwarded_positions > 0


def test_a_group_whose_rows_carry_different_prompts_is_refused():
    batch = _batch()
    batch["prompt_input_ids"][1, -1] = (batch["prompt_input_ids"][1, -1] + 1) % VOCAB

    with pytest.raises(ValueError, match="different prompt"):
        fold_groups(
            batch["prompt_input_ids"],
            batch["prompt_attention_mask"],
            batch["completion_input_ids"],
            batch["completion_attention_mask"],
            batch["group_id"],
        )


def test_an_empty_prompt_is_refused():
    batch = _batch(group_sizes=(2,))
    batch["prompt_attention_mask"][:] = 0

    with pytest.raises(ValueError, match="empty prompt"):
        fold_groups(
            batch["prompt_input_ids"],
            batch["prompt_attention_mask"],
            batch["completion_input_ids"],
            batch["completion_attention_mask"],
            batch["group_id"],
        )


@pytest.mark.parametrize("attn_impl", ["flash_attention_2", "flash_attention_3", "flash_attention_4"])
def test_a_flash_backend_is_refused_because_it_cannot_read_the_block_mask(attn_impl: str):
    assert not mask_reading_attention(attn_impl)
    with pytest.raises(ValueError, match="materialized mask"):
        refuse_unreadable_mask(attn_impl)


@pytest.mark.parametrize("attn_impl", sorted(MASK_READING_ATTENTION))
def test_a_mask_reading_backend_is_accepted(attn_impl: str):
    assert mask_reading_attention(attn_impl)
    refuse_unreadable_mask(attn_impl)  # no raise


def test_pack_folds_refuses_groups_of_two_shapes():
    batch = _batch(group_sizes=(2, 3))
    folds = fold_groups(
        batch["prompt_input_ids"],
        batch["prompt_attention_mask"],
        batch["completion_input_ids"],
        batch["completion_attention_mask"],
        batch["group_id"],
    )
    with pytest.raises(ValueError, match="groups of one shape"):
        pack_folds(folds)


# ---------------------------------------------------------------------------
# 5. The block-sparse mask is the dense mask, and its refusals hold
# ---------------------------------------------------------------------------


def _packed_one_shape() -> tuple:
    """One ``PackedFold`` of equal-sized groups, the shape the sparse mask is built from."""
    batch = _batch(group_sizes=(2, 2))
    folds = fold_groups(
        batch["prompt_input_ids"],
        batch["prompt_attention_mask"],
        batch["completion_input_ids"],
        batch["completion_attention_mask"],
        batch["group_id"],
    )
    return pack_folds(folds), batch


def test_pack_folds_marks_each_position_with_its_completion_slice():
    packed, _ = _packed_one_shape()

    assert packed.completion_ids.shape == packed.input_ids.shape
    assert (packed.completion_ids[0, :PROMPT] == -1).all()
    assert (packed.completion_ids[0, PROMPT : PROMPT + COMPLETION] == 0).all()
    assert (packed.completion_ids[0, PROMPT + COMPLETION :] == 1).all()


def test_the_block_sparse_mask_matches_the_dense_mask_on_every_allowed_key():
    """The converted mask is the pattern the parity tests prove: prompt causal, each completion on the prompt
    and causally inside its own slice, nothing across completions or packed rows."""
    pytest.importorskip("torch.nn.attention.flex_attention")
    packed, _ = _packed_one_shape()
    mask = fold_block_mask(packed)

    length = PROMPT + 2 * COMPLETION
    expected = _block_mask(PROMPT, 2, COMPLETION, device=torch.device("cpu")).to(torch.bool)[0, 0]

    got = torch.zeros(length, length, dtype=torch.bool)
    for query in range(length):
        for key in range(length):
            allowed = mask.mask_mod(torch.tensor(0), torch.tensor(0), torch.tensor(query), torch.tensor(key))
            got[query, key] = bool(allowed)
    assert torch.equal(got, expected)


def test_the_block_sparse_mask_is_built_once_per_shape():
    pytest.importorskip("torch.nn.attention.flex_attention")
    packed, _ = _packed_one_shape()
    _block_sparse_cache.clear()

    first = fold_block_mask(packed)
    assert len(_block_sparse_cache) == 1
    assert fold_block_mask(packed) is first


def test_the_block_sparse_path_is_refused_off_flex():
    batch = _batch()
    with pytest.raises(ValueError, match="flex_attention"):
        fold_and_score(model=_model(), batch=batch, attn_impl="sdpa", use_block_sparse=True)


def test_the_block_sparse_path_is_refused_on_cpu():
    pytest.importorskip("torch.nn.attention.flex_attention")
    batch = _batch()
    with pytest.raises(ValueError, match="CPU"):
        fold_and_score(model=_model(), batch=batch, attn_impl="flex_attention", use_block_sparse=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
