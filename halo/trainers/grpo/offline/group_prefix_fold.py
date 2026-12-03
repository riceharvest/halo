"""Shared-prompt prefix folding for offline GRPO: one packed row per group instead of one row per completion.

The fold is exact, never approximate: same prompt in every row of a group, absolute positions throughout, and a
backend that honours the block mask (dense for eager/SDPA, block-sparse for flex). Anything else is a refusal —
see :func:`fold_groups`, :func:`pack_folds`, :func:`folded_completion_logps` and :func:`refuse_unreadable_mask`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from trl.trainer.utils import selective_log_softmax

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask
except ImportError:  # CPU-only torch builds without the flex kernel
    BlockMask = None  # type: ignore[assignment, misc]
    create_block_mask = None  # type: ignore[assignment, misc]

from halo.models.attention.selection import is_flash_attn_implementation

#: Attention implementations that consume a materialized mask, so a packed row's block mask is honoured. Flex
#: attention instead takes the same pattern as a block-sparse ``BlockMask``; see :func:`fold_block_mask`.
MASK_READING_ATTENTION: frozenset[str] = frozenset({"eager", "sdpa", "flex_attention"})

#: Masks the shape every step reuses: a run forwards the same (P, G, C) every micro-batch, so building the block
#: mask once per shape is worth more than it costs. Lowercase because it is mutable, and bounded because a growing
#: set would hold one L x L grid each.
_mask_cache: dict[tuple[int, int, int, str], torch.Tensor] = {}
_MASK_CACHE_LIMIT = 4


class GroupFold(NamedTuple):
    """One group ready to pack: the prompt once, its completions, and the batch rows those completions own."""

    group_id: int
    prompt_ids: torch.Tensor  # [P] the prompt, left padding already dropped
    completion_ids: torch.Tensor  # [G, C] right padding kept, as the row batch holds it
    completion_mask: torch.Tensor  # [G, C] bool, 1 on a real completion token
    rows: tuple[int, ...]  # batch row index per completion, in group order


class PackedFold(NamedTuple):
    """Equal-sized groups packed into one forward: ``[N, P + G * C]``, plus where each completion lands."""

    input_ids: torch.Tensor  # [N, L]
    position_ids: torch.Tensor  # [N, L]
    attention_mask: torch.Tensor  # [N, 1, L, L] additive bias: 0 where a position may attend, -inf elsewhere
    rows: list[tuple[int, ...]]  # the batch rows of each packed group, aligned with dim 0
    prompt_length: int  # P
    completion_width: int  # C
    #: Per packed row, which group it holds and which completion slice each position belongs to: prompt
    #: positions carry ``-1``, completion ``i`` carries ``i``. :func:`fold_block_mask` reads these.
    completion_ids: torch.Tensor  # [N, L] long


@dataclass(frozen=True)
class FoldReport:
    """What a fold saved, for a log line: the positions the step no longer forwards."""

    groups: int
    rows: int
    prompt_tokens: int
    forwarded_positions: int
    unfolded_positions: int

    @property
    def saved_positions(self) -> int:
        return self.unfolded_positions - self.forwarded_positions


def mask_reading_attention(attn_impl: str | None) -> bool:
    """Whether ``attn_impl`` honours a materialized mask. A flash kernel isolates documents by ``position_ids``."""
    if attn_impl is None:
        return False
    return not is_flash_attn_implementation(attn_impl) and attn_impl in MASK_READING_ATTENTION


def refuse_unreadable_mask(attn_impl: str | None) -> None:
    """Refused loudly rather than folded into a kernel that would let one completion read the next."""
    if mask_reading_attention(attn_impl):
        return
    raise ValueError(
        f"shared-prompt folding needs an attention backend that reads a materialized mask "
        f"({', '.join(sorted(MASK_READING_ATTENTION))}); this run uses {attn_impl!r}. A flash kernel isolates "
        f"packed documents by position_ids alone, so a folded row would let completion i attend completion j and "
        f"silently change the loss. Turn shared_prompt_folding off, or run on a mask-reading backend."
    )


def folding_refusal_reason(*, attn_impl: str | None, use_chunked_logprobs: bool, cp: bool, pp: bool) -> str | None:
    """Why the fold cannot run here, or ``None`` when every safety condition holds.

    The same checks :func:`reject_unsupported_folding` enforces, as a value the trainer's default-on path logs
    when it leaves the fold off, instead of raising on a configuration the user never asked to fold.
    """
    if not mask_reading_attention(attn_impl):
        return (
            "shared-prompt folding needs an attention backend that reads a materialized mask "
            f"({', '.join(sorted(MASK_READING_ATTENTION))}); this run uses {attn_impl!r}. A flash kernel isolates "
            "packed documents by position_ids alone, so a folded row would let completion i attend completion j and "
            "silently change the loss."
        )
    if cp:
        return (
            "shared_prompt_folding and context parallelism do not compose: a CP shard owns token slices of the "
            "joined rows, and the fold repacks those rows, so the shard boundaries no longer describe what each "
            "rank scores."
        )
    if pp:
        return (
            "shared_prompt_folding does not run under pipeline parallelism: the last stage's loss reads the padded "
            "row grid the pipeline's transformer stages were split on, which the fold changes shape."
        )
    if use_chunked_logprobs:
        return (
            "shared_prompt_folding scores through selective_log_softmax, while use_chunked_grpo_logprobs scores "
            "through the chunked kernel in fp32; the two do not give the same numbers, so folding under the "
            "chunked sweep would compare a run with itself and disagree."
        )
    return None


def reject_unsupported_folding(*, attn_impl: str | None, use_chunked_logprobs: bool, cp: bool, pp: bool) -> None:
    """Refuse the fold on a configuration whose numbers it would not reproduce, each with its own reason."""
    reason = folding_refusal_reason(attn_impl=attn_impl, use_chunked_logprobs=use_chunked_logprobs, cp=cp, pp=pp)
    if reason is not None:
        raise ValueError(reason + " Turn shared_prompt_folding off, or run where the fold is exact.")


def fold_groups(
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    group_id: torch.Tensor,
) -> list[GroupFold]:
    """Group the batch's rows by ``group_id`` and drop each group's repeated prompt copies.

    ``prompt_ids``/``prompt_mask`` are ``[B, P]`` with the prompt left-padded, ``completion_ids``/``completion_mask``
    ``[B, C]`` with the completion right-padded, and ``group_id`` ``[B]``. A group whose rows disagree on the prompt
    token sequence, or whose rows are not contiguous in the way the batch ordered them, is a bug in the row builder:
    both raise, because folding either one would score completions against a prompt they never saw.
    """
    if prompt_ids.dim() != 2 or completion_ids.dim() != 2:
        raise ValueError(
            f"fold_groups takes [B, P] prompts and [B, C] completions, got {tuple(prompt_ids.shape)} and {tuple(completion_ids.shape)}"
        )
    if prompt_ids.size(0) != completion_ids.size(0) or group_id.shape != (prompt_ids.size(0),):
        raise ValueError("fold_groups needs one prompt row, one completion row and one group id per batch row")

    order: list[int] = []
    members: dict[int, list[int]] = {}
    for row, raw in enumerate(group_id.tolist()):
        key = int(raw)
        if key not in members:
            members[key] = []
            order.append(key)
        members[key].append(row)

    folds: list[GroupFold] = []
    for key in order:
        rows = members[key]
        prompts = []
        for row in rows:
            valid = prompt_mask[row].bool()
            prompts.append(prompt_ids[row][valid])
        first = prompts[0]
        for row, tokens in zip(rows, prompts, strict=True):
            if tokens.shape != first.shape or not torch.equal(tokens, first):
                raise ValueError(
                    f"group {key} row {row} carries a different prompt than row {rows[0]} "
                    f"({tokens.numel()} vs {first.numel()} tokens): a folded group scores every completion "
                    f"against one prompt, so rows that stored different ones cannot be folded."
                )
        if first.numel() == 0:
            raise ValueError(f"group {key} has an empty prompt: the completion would train against no context")
        folds.append(
            GroupFold(
                group_id=key,
                prompt_ids=first,
                completion_ids=completion_ids[list(rows)],
                completion_mask=completion_mask[list(rows)].bool(),
                rows=tuple(rows),
            )
        )
    return folds


def _block_mask(prompt_length: int, completions: int, width: int, *, device: torch.device) -> torch.Tensor:
    """``[1, 1, L, L]`` additive bias: ``0`` where a position may attend, ``-inf`` elsewhere.

    The prompt is causal, completion ``i`` reads the prompt and its own tokens only. A ``bool`` allow-mask would
    read ``True`` as ``1.0`` in an eager ``attn_weights + mask`` kernel, shifting every allowed logit by one; the
    additive bias is what every backend adds. Built once per shape and cached like the block-sparse masks.
    """
    key = (prompt_length, completions, width, str(device))
    cached = _mask_cache.get(key)
    if cached is not None:
        return cached
    length = prompt_length + completions * width
    allow = torch.zeros(length, length, dtype=torch.bool, device=device)
    allow[:prompt_length, :prompt_length] = torch.tril(
        torch.ones(prompt_length, prompt_length, dtype=torch.bool, device=device)
    )
    within = torch.tril(torch.ones(width, width, dtype=torch.bool, device=device))
    for index in range(completions):
        start = prompt_length + index * width
        allow[start : start + width, :prompt_length] = True
        allow[start : start + width, start : start + width] = within
    mask = torch.where(allow, torch.zeros(()), torch.tensor(float("-inf"), device=device))[None, None]
    if len(_mask_cache) >= _MASK_CACHE_LIMIT:
        _mask_cache.clear()
    _mask_cache[key] = mask
    return mask


def _completion_ids(prompt_length: int, completions: int, width: int, *, device: torch.device) -> torch.Tensor:
    """``[P + G * C]`` long: ``-1`` on prompt positions, the owning completion index past them."""
    ids = torch.full((prompt_length + completions * width,), -1, dtype=torch.long, device=device)
    for index in range(completions):
        ids[prompt_length + index * width : prompt_length + (index + 1) * width] = index
    return ids


#: Block-sparse masks the shape every step reuses, keyed ``(N, P, G, C, device)``: construction walks the
#: whole ``L x L`` grid once, so a cached mask makes every later forward of that shape free. Bounded like the
#: dense cache, for the same reason. A cached mask only describes positions, never tokens, so reusing it across
#: batches of one shape changes nothing the model reads.
_block_sparse_cache: dict[tuple[int, int, int, int, str], Any] = {}
_BLOCK_SPARSE_CACHE_LIMIT = 4


def fold_block_mask(packed: PackedFold):
    """The packed row's pattern as a block-sparse mask: no ``L x L`` grid is materialized.

    Prompt tokens attend causally within the prompt; completion ``i`` attends the prompt and causally within its
    own slice, never into another completion. Rows of a pack are independent groups, so no mask reads across rows
    either — ``group_id`` is the batch index and ``completion_ids`` marks each position's slice.

    The flex import is module-level but optional: a torch without the kernel leaves ``create_block_mask`` None,
    and the fold refuses instead of failing at import.
    """
    if create_block_mask is None:
        raise ValueError(
            "the block-sparse fold needs torch's flex_attention, which this build does not ship; fold dense, "
            "or run where torch ships the flex kernel."
        )

    rows = packed.input_ids.size(0)
    completions = (packed.input_ids.size(1) - packed.prompt_length) // packed.completion_width
    cache_key = (rows, packed.prompt_length, completions, packed.completion_width, str(packed.input_ids.device))
    cached = _block_sparse_cache.get(cache_key)
    if cached is not None:
        return cached

    groups = torch.arange(rows, device=packed.input_ids.device)[:, None].expand_as(packed.input_ids)
    is_prompt = packed.completion_ids == -1

    def mask_mod(batch: torch.Tensor, head: torch.Tensor, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        same_group = groups[batch, query] == groups[batch, key]
        causal = key <= query
        key_is_prompt = is_prompt[batch, key]
        query_is_prompt = is_prompt[batch, query]
        same_completion = packed.completion_ids[batch, query] == packed.completion_ids[batch, key]
        return same_group & causal & (key_is_prompt | (~query_is_prompt & same_completion))

    length = packed.input_ids.size(1)
    mask = create_block_mask(
        mask_mod,
        B=rows,
        H=None,
        Q_LEN=length,
        KV_LEN=length,
        device=packed.input_ids.device,
    )
    if len(_block_sparse_cache) >= _BLOCK_SPARSE_CACHE_LIMIT:
        _block_sparse_cache.clear()
    _block_sparse_cache[cache_key] = mask
    return mask


def pack_folds(folds: list[GroupFold]) -> PackedFold:
    """Pack equal-sized groups into one ``[N, L]`` forward, with the prompt once per row and the block mask."""
    if not folds:
        raise ValueError("pack_folds needs at least one group")
    first = folds[0]
    completions, width = first.completion_ids.shape
    prompt_length = first.prompt_ids.numel()
    for fold in folds[1:]:
        if fold.prompt_ids.numel() != prompt_length or tuple(fold.completion_ids.shape) != (completions, width):
            raise ValueError(
                "pack_folds takes groups of one shape; call it once per distinct (prompt length, group size, "
                "completion width) and pass the results to folded_completion_logps in turn"
            )
    device = first.prompt_ids.device
    length = prompt_length + completions * width
    input_ids = torch.empty((len(folds), length), dtype=torch.long, device=device)
    positions = torch.empty((len(folds), length), dtype=torch.long, device=device)
    positions[:, :prompt_length] = torch.arange(prompt_length, device=device)
    positions[:, prompt_length:] = torch.arange(prompt_length, prompt_length + width, device=device).repeat(
        completions
    )
    completion_ids = _completion_ids(prompt_length, completions, width, device=device).expand(len(folds), length)
    for index, fold in enumerate(folds):
        input_ids[index, :prompt_length] = fold.prompt_ids
        input_ids[index, prompt_length:] = fold.completion_ids.reshape(-1).to(device)
    return PackedFold(
        input_ids=input_ids,
        position_ids=positions,
        attention_mask=_block_mask(prompt_length, completions, width, device=device).expand(len(folds), -1, -1, -1),
        rows=[fold.rows for fold in folds],
        prompt_length=prompt_length,
        completion_width=width,
        completion_ids=completion_ids,
    )


def folded_completion_logps(
    model: Any,
    packed: PackedFold,
    *,
    row_count: int,
    selective: Any = selective_log_softmax,
    attn_impl: str | None = None,
    use_block_sparse: bool = False,
    **forward_kwargs: Any,
) -> torch.Tensor:
    """The ``[B, C]`` per-token log-probs the per-row path would return, from one forward of each packed group.

    ``model`` is called the way the per-row scorer calls it — ``logits_to_keep`` covering the scored tokens — so a
    flash-shaped model wrapper sees the same argument set it already handles. Padded completion slots are scored
    like any other, exactly as the per-row path scores them; the caller's supervision mask is what drops them.

    ``use_block_sparse`` sends the same pattern as a flex ``BlockMask`` instead of the materialized dense grid:
    the pattern is what the equality rests on, and a backend whose fast path refuses additive float masks keeps
    its speed. Anything but ``flex_attention`` refuses the flag — SDPA and eager never had the fast path to lose —
    so the dense grid stays the default everywhere the mask was already free.
    """
    if use_block_sparse and attn_impl != "flex_attention":
        raise ValueError(
            "the block-sparse fold needs the flex_attention backend: it hands the mask to flex_attention, "
            f"which this run would route to {attn_impl!r}. Fold under flex_attention, or drop use_block_sparse."
        )
    width = packed.completion_width
    prompt_length = packed.prompt_length
    region = packed.input_ids.size(1) - prompt_length  # G * C
    attention_mask = fold_block_mask(packed) if use_block_sparse else packed.attention_mask
    logits = model(
        input_ids=packed.input_ids,
        attention_mask=attention_mask,
        position_ids=packed.position_ids,
        logits_to_keep=region + 1,
        **forward_kwargs,
    ).logits
    # Positions ``P-1 .. L-1`` predict a completion token: ``m`` reads absolute position ``P-1+m``. The final
    # position's successor was never written, so it predicts nothing.
    logits = logits[:, :-1, :]
    completions = packed.input_ids[:, prompt_length:].reshape(len(packed.rows), -1, width)

    # Two predictors, not one shift: the last prompt token (``m = 0``) predicts *every* completion's first token —
    # the per-row path scores that token against the prompt, not against the completion before it — while a
    # completion's own earlier tokens predict the rest. ``m = i*C`` for ``i > 0`` is such a last token too, and no
    # target reads it.
    logps = logits.new_empty((len(packed.rows), completions.size(1), width))
    first = logits[:, :1, :]
    for index in range(completions.size(1)):
        logps[:, index, :1] = selective(first, completions[:, index, :1])
        logps[:, index, 1:] = selective(
            logits[:, index * width + 1 : (index + 1) * width, :], completions[:, index, 1:]
        )

    out = logps.new_zeros((row_count, width))
    for index, rows in enumerate(packed.rows):
        out[list(rows)] = logps[index]
    return out


def fold_and_score(
    model: Any,
    batch: dict[str, torch.Tensor],
    *,
    attn_impl: str | None,
    selective: Any = selective_log_softmax,
    use_block_sparse: bool = False,
    **forward_kwargs: Any,
) -> tuple[torch.Tensor, FoldReport]:
    """Fold a row batch and score it: the per-token log-probs in row order, plus what the fold saved.

    ``batch`` holds ``prompt_input_ids``/``prompt_attention_mask`` and
    ``completion_input_ids``/``completion_attention_mask`` as the offline collator builds them, plus ``group_id``.

    Under ``flex_attention``, ``use_block_sparse`` carries the block mask as a sparse ``BlockMask`` instead of a
    materialized dense grid — the equality this module proves holds under both, while the short-prompt fast path
    survives only the sparse one. The flag is refused on any other backend, and on CPU, where no SDPA fast path
    is at stake and the compiled mask construction would only slow the tests that pin the numbers down.
    """
    refuse_unreadable_mask(attn_impl)
    folds = fold_groups(
        batch["prompt_input_ids"],
        batch["prompt_attention_mask"],
        batch["completion_input_ids"],
        batch["completion_attention_mask"],
        batch["group_id"],
    )
    row_count = batch["prompt_input_ids"].size(0)
    width = batch["completion_input_ids"].size(1)
    if use_block_sparse:
        if attn_impl != "flex_attention":
            raise ValueError(
                "the block-sparse fold needs the flex_attention backend: it hands the mask to flex_attention, "
                f"which this run would route to {attn_impl!r}. Fold under flex_attention, or drop use_block_sparse."
            )
        if batch["prompt_input_ids"].device.type == "cpu":
            raise ValueError(
                "the block-sparse fold refuses CPU: mask construction compiles under torch._dynamo, which the "
                "CPU parity tests never needed and only slows down. Fold dense on CPU, sparse on CUDA."
            )
    by_shape: dict[tuple[int, int, int], list[GroupFold]] = {}
    for fold in folds:
        completions, fold_width = fold.completion_ids.shape
        by_shape.setdefault((fold.prompt_ids.numel(), completions, fold_width), []).append(fold)

    logps = torch.zeros((row_count, width), dtype=torch.float32, device=batch["prompt_input_ids"].device)
    forwarded = 0
    for shape in sorted(by_shape):
        packed = pack_folds(by_shape[shape])
        forwarded += packed.input_ids.numel()
        logps = (
            logps
            + folded_completion_logps(
                model,
                packed,
                row_count=row_count,
                selective=selective,
                attn_impl=attn_impl,
                use_block_sparse=use_block_sparse,
                **forward_kwargs,
            ).float()
        )

    prompt_tokens = sum(fold.prompt_ids.numel() for fold in folds)
    report = FoldReport(
        groups=len(folds),
        rows=row_count,
        prompt_tokens=prompt_tokens,
        forwarded_positions=forwarded,
        unfolded_positions=row_count * (batch["prompt_input_ids"].size(1) + width),
    )
    return logps, report


__all__ = [
    "FoldReport",
    "GroupFold",
    "MASK_READING_ATTENTION",
    "PackedFold",
    "fold_and_score",
    "fold_block_mask",
    "fold_groups",
    "folded_completion_logps",
    "folding_refusal_reason",
    "mask_reading_attention",
    "pack_folds",
    "refuse_unreadable_mask",
    "reject_unsupported_folding",
]
