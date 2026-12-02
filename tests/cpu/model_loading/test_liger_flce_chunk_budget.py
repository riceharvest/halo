#!/usr/bin/env python
"""The chunk budget Halo hands Liger's fused linear cross-entropy: the tokens one chunk holds at every scored sequence
length of a wide head, the transient plane that bound costs, Liger's own arithmetic the mirror is held to, and the two
call sites that pass it. The kernel is Triton-only, so nothing here runs it."""

import types

import pytest
import torch
import torch.nn.functional as F
import triton

from halo.kernels.logprobs import fused_logit_chunk_rows
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import liger_chunk_rows, resolve_chunk_mem_const
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM

# meta-models/Muse-Glimmer-30B: an untied 202,048-row head over hidden 4096, the head this budget is measured on
# (agent-docs/models/muse-glimmer.md).
MUSE_VOCAB = 202_048
MUSE_HIDDEN = 4096
# google/gemma-4-26B-A4B-it at revision 4d7ae49: a wider vocabulary at a narrower width, which Liger's default splits
# more ways at the same token count, so the budget is held to both.
GEMMA_VOCAB = 262_144
GEMMA_HIDDEN = 2816
HEADS = {MUSE_VOCAB: MUSE_HIDDEN, GEMMA_VOCAB: GEMMA_HIDDEN}
SCORED_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
# Every one of them before this budget: the default constant is a memory floor rather than a size, so the whole sweep
# paid the same pass count over the head weight and its fp32 gradient whatever the sequence length.
DEFAULT_PASSES = {MUSE_VOCAB: 32, GEMMA_VOCAB: 64}
BUDGETED_PASSES = {1024: 1, 2048: 1, 4096: 2, 8192: 4, 16384: 8, 32768: 16}
# Held fixed across the two plane lengths below, so the normaliser is not what moves with the chunk budget.
SUPERVISED_TOKENS = 512


def liger_chunk_size(rows: int, hidden_size: int, vocab_size: int, chunk_mem_const: int) -> int:
    """``fused_linear_cross_entropy.forward``'s own sizing, spelled with Liger's primitives rather than ours."""
    inc_factor = triton.cdiv(vocab_size, chunk_mem_const * hidden_size)
    return min(triton.next_power_of_2(triton.cdiv(rows, inc_factor)), rows)


def _passes(rows: int, chunk_rows: int) -> int:
    return -(-rows // chunk_rows)


def _budgeted_passes(rows: int, vocab_size: int, hidden_size: int = GEMMA_HIDDEN) -> int:
    return _passes(
        rows, liger_chunk_rows(rows, hidden_size, vocab_size, resolve_chunk_mem_const(rows, hidden_size, vocab_size))
    )


class WideHead:
    """A head whose weight is never allocated: the budget reads shapes, and the tensor stands in on the meta device."""

    def __init__(self, vocab_size: int, hidden_size: int):
        self.weight = torch.empty(vocab_size, hidden_size, device="meta", dtype=torch.bfloat16)
        self.bias = None


@pytest.mark.parametrize(
    ("rows", "hidden_size", "vocab_size", "chunk_mem_const"),
    [
        (rows, hidden, vocab, const)
        for rows in (1, 7, 1000, 2048, 32768)
        for hidden, vocab in ((MUSE_HIDDEN, MUSE_VOCAB), (GEMMA_HIDDEN, GEMMA_VOCAB), (4096, 32_000), (64, 64))
        for const in (1, 2, 3, 8, 16, 24, 94)
    ],
)
def test_the_mirror_is_ligers_own_arithmetic(rows, hidden_size, vocab_size, chunk_mem_const):
    assert liger_chunk_rows(rows, hidden_size, vocab_size, chunk_mem_const) == liger_chunk_size(
        rows, hidden_size, vocab_size, chunk_mem_const
    )


@pytest.mark.parametrize("vocab_size", list(HEADS), ids=["muse-glimmer-202k", "gemma-4-262k"])
def test_the_pass_count_at_every_scored_sequence_length(vocab_size):
    """One chunk up to 2k, then the widest chunk the transient budget allows and no wider."""
    for rows, passes in BUDGETED_PASSES.items():
        assert _budgeted_passes(rows, vocab_size, HEADS[vocab_size]) == passes


@pytest.mark.parametrize("vocab_size", list(HEADS), ids=["muse-glimmer-202k", "gemma-4-262k"])
def test_the_default_constant_chunks_a_wide_head_every_step(vocab_size):
    """The behaviour the budget replaces, pinned so a regression to Liger's default is visible."""
    for rows in SCORED_LENGTHS:
        chunk_rows = liger_chunk_rows(rows, HEADS[vocab_size], vocab_size, 1)
        assert _passes(rows, chunk_rows) == DEFAULT_PASSES[vocab_size]


@pytest.mark.parametrize(
    "vocab_size", [MUSE_VOCAB, GEMMA_VOCAB, 32_000], ids=["muse-glimmer-202k", "gemma-4-262k", "32k"]
)
@pytest.mark.parametrize("rows", SCORED_LENGTHS + (65_536, 262_144))
def test_no_chunk_outgrows_the_transient_plane_or_the_default(rows, vocab_size):
    """The transient logits stay inside the fused budget, and where Liger's own floor is already wider than the budget
    the resolver keeps that floor: no sequence length allocates a bigger plane than it did before."""
    hidden_size = HEADS.get(vocab_size, GEMMA_HIDDEN)
    budget_rows = fused_logit_chunk_rows(vocab_size)
    floor_rows = liger_chunk_rows(rows, hidden_size, vocab_size, 1)
    chunk_rows = liger_chunk_rows(
        rows, hidden_size, vocab_size, resolve_chunk_mem_const(rows, hidden_size, vocab_size)
    )
    assert chunk_rows <= max(budget_rows, floor_rows)
    assert _passes(rows, chunk_rows) <= _passes(rows, floor_rows)


@pytest.mark.parametrize("vocab_size", list(HEADS), ids=["muse-glimmer-202k", "gemma-4-262k"])
def test_the_budget_is_the_largest_constant_that_still_fits(vocab_size):
    """One constant wider overflows the plane, so the search sits at the edge of the budget, not merely inside it."""
    hidden_size = HEADS[vocab_size]
    budget_rows = fused_logit_chunk_rows(vocab_size)
    widest = -(-vocab_size // hidden_size)
    for rows in SCORED_LENGTHS:
        const = resolve_chunk_mem_const(rows, hidden_size, vocab_size)
        assert liger_chunk_rows(rows, hidden_size, vocab_size, const) <= budget_rows
        if const < widest:
            assert liger_chunk_rows(rows, hidden_size, vocab_size, const + 1) > budget_rows


@pytest.mark.parametrize("vocab_size", list(HEADS), ids=["muse-glimmer-202k", "gemma-4-262k"])
def test_a_plane_below_ligers_own_floor_keeps_the_default_constant(vocab_size):
    """At 256k tokens Liger's constant-1 chunk on a wide head is already wider than the budget allows."""
    hidden_size = HEADS[vocab_size]
    rows = 262_144
    assert liger_chunk_rows(rows, hidden_size, vocab_size, 1) > fused_logit_chunk_rows(vocab_size)
    assert resolve_chunk_mem_const(rows, hidden_size, vocab_size) == 1


def test_the_budget_reads_no_device_capability(monkeypatch):
    """A B300 is SM103, which an exact ``(10, 0)`` gate misses. This budget is a function of shapes alone, so a B300's
    head chunks exactly like a B200's."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("the chunk budget consulted the device")

    monkeypatch.setattr(torch.cuda, "get_device_capability", refuse)
    monkeypatch.setattr(torch.cuda, "is_available", refuse)
    for rows in SCORED_LENGTHS:
        for vocab_size, hidden_size in HEADS.items():
            assert _budgeted_passes(rows, vocab_size, hidden_size) == BUDGETED_PASSES[rows]


def _fused_loss_kwargs(monkeypatch, rows: int) -> dict:
    """The arguments ``_fused_causal_lm_loss`` hands Liger for a ``rows``-token plane on Muse Glimmer's head."""
    seen = {}

    def record(**kwargs):
        seen.update(kwargs)
        return torch.zeros(()), None, None, None

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", record)
    model = types.SimpleNamespace(lm_head=WideHead(MUSE_VOCAB, MUSE_HIDDEN))
    hidden = torch.empty(1, rows, MUSE_HIDDEN, device="meta", dtype=torch.bfloat16)
    labels = torch.zeros(1, rows, dtype=torch.long)
    cross_entropy._fused_causal_lm_loss(
        model, IDENTITY_HEAD_TRANSFORM, hidden, labels, None, {"num_items_in_batch": SUPERVISED_TOKENS}
    )
    return seen


@pytest.mark.parametrize("rows", [1024, 2048, 32768], ids=lambda rows: f"seq{rows}")
def test_the_fused_loss_passes_the_budget_for_the_head_it_scores(monkeypatch, rows):
    seen = _fused_loss_kwargs(monkeypatch, rows)
    const = seen["chunk_mem_const"]
    assert const > 1, "the fused loss kept Liger's default constant"
    assert const == resolve_chunk_mem_const(rows, MUSE_HIDDEN, MUSE_VOCAB)
    assert _passes(rows, liger_chunk_rows(rows, MUSE_HIDDEN, MUSE_VOCAB, const)) == BUDGETED_PASSES[rows]


def test_the_budget_replaces_no_other_arg_of_the_loss(monkeypatch):
    """Only the chunk moves between a short and a long plane, so the budget cannot change what the loss computes."""
    short = _fused_loss_kwargs(monkeypatch, 1024)
    long = _fused_loss_kwargs(monkeypatch, 32768)
    assert set(short) == set(long)
    assert short["chunk_mem_const"] != long["chunk_mem_const"]
    assert short["lm_head_weight"].shape == long["lm_head_weight"].shape
    varying = {"hidden_states", "labels", "lm_head_weight", "chunk_mem_const"}
    for name in set(short) - varying:
        assert short[name] == long[name], f"{name} moved with the chunk budget"


def test_the_head_token_ce_sum_passes_the_budget(monkeypatch):
    seen = {}

    def kernel(hidden, weight, targets, bias, **kwargs):
        seen.update(kwargs, rows=hidden.shape[0])
        return types.SimpleNamespace(loss=torch.zeros(()), predicted_tokens=targets)

    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", kernel)
    hidden = torch.empty(2048, MUSE_HIDDEN, device="meta", dtype=torch.bfloat16)
    targets = torch.zeros(2048, dtype=torch.long)
    cross_entropy.fused_head_ce_sum(WideHead(MUSE_VOCAB, MUSE_HIDDEN), IDENTITY_HEAD_TRANSFORM, hidden, targets)
    const = seen["chunk_mem_const"]
    assert const == resolve_chunk_mem_const(2048, MUSE_HIDDEN, MUSE_VOCAB)
    assert const > 1, "the fused head loss kept Liger's default constant"
    chunk_rows = liger_chunk_rows(seen["rows"], MUSE_HIDDEN, MUSE_VOCAB, const)
    assert _passes(seen["rows"], chunk_rows) == BUDGETED_PASSES[2048]


def _row_losses(hidden, weight, targets, chunk_rows):
    """Liger's loop in torch: each chunk's cross-entropy writes its own per-row loss, summed once over every row."""
    return torch.cat(
        [
            F.cross_entropy(
                hidden[start : start + chunk_rows] @ weight.T,
                targets[start : start + chunk_rows],
                ignore_index=-100,
                reduction="none",
            )
            for start in range(0, hidden.shape[0], chunk_rows)
        ]
    )


def _loss_and_grads(hidden, weight, targets, chunk_rows):
    start_hidden, start_weight = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss = _row_losses(start_hidden, start_weight, targets, chunk_rows).sum()
    loss.backward()
    return loss, start_hidden.grad, start_weight.grad


def test_a_coarser_chunk_keeps_the_row_losses_and_its_chunk_sum():
    """The per-row loss and the input gradient are row-wise, so only the weight accumulation reassociates; that is the
    parity a coarser chunk relies on."""
    torch.manual_seed(0)
    hidden = torch.randn(48, 5, dtype=torch.float64)
    weight = torch.randn(11, 5, dtype=torch.float64)
    targets = torch.randint(0, 11, (48,))
    targets[::4] = -100
    whole = _loss_and_grads(hidden, weight, targets, 48)
    chunked = _loss_and_grads(hidden, weight, targets, 12)
    for name, fine, coarse in zip(("loss", "hidden grad", "weight grad"), chunked, whole, strict=True):
        torch.testing.assert_close(coarse, fine, rtol=0, atol=1e-12, msg=lambda text: f"{name}: {text}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
