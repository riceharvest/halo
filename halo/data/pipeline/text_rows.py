"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from array import array
from collections.abc import Callable
from typing import Any

import pyarrow as pa
from datasets import Features, List, Value
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.pipeline.text_pieces import encode_text_documents
from halo.models.introspection.context_window import is_bounded_length

# Pinned, not inferred: a writer batch whose documents were all dropped would infer ``list<null>`` and fail casting the
# next one. The widths ``datasets`` infers for these column names, so the rows are stored as the row map stored them.
PACKED_TEXT_FEATURES = Features({"input_ids": List(Value("int32"))})
TEXT_BATCH_FEATURES = Features({**PACKED_TEXT_FEATURES, "attention_mask": List(Value("int8"))})

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    packed: bool = False,
    return_arrow: bool = False,
) -> Callable[[dict[str, list]], dict[str, list] | pa.Table]:
    """Batched map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries. A
    document whose text is empty or not a string, or whose ids come out empty, is left out of the batch, so no filter
    pass follows the map. ``packed`` leaves the overflow to the packing strategy (``bfd_split`` keeps it, ``bfd`` drops
    it) and writes no ``attention_mask``, which the pack would drop: run it with ``features=PACKED_TEXT_FEATURES``,
    else ``TEXT_BATCH_FEATURES``. The ids come from
    :func:`~halo.data.pipeline.text_pieces.encode_text_documents`, which resolves a repeated text's pieces once per
    tokenizer and falls back to this tokenizer's own call for a document it cannot prove it reproduces."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = max_length - 1 if add_eos else max_length
    # Warm the tokenizer's piece-cache state before fork so worker processes inherit it via CoW.
    encode_text_documents(tokenizer, [])
    arrow_schema = (PACKED_TEXT_FEATURES if packed else TEXT_BATCH_FEATURES).arrow_schema

    def process_batch(batch: dict[str, list]) -> dict[str, list] | pa.Table:
        # A missing column drops every document, for the caller's all-dropped refusal to name the field.
        documents = [text for text in batch.get(text_field) or () if isinstance(text, str) and text]
        encoded = encode_text_documents(tokenizer, documents)
        if return_arrow:
            offsets = array("i", [0])
            values = array("i")
            pos = 0
            for ids in encoded:
                n = len(ids)
                if not packed and n > cap:
                    ids = ids[:cap]
                    n = cap
                if add_eos:
                    values.extend(ids)
                    values.append(eos_id)
                    pos += n + 1
                    offsets.append(pos)
                elif n > 0:
                    values.extend(ids)
                    pos += n
                    offsets.append(pos)
            offsets_arr = pa.array(offsets, type=pa.int32())
            ids_arr = pa.ListArray.from_arrays(offsets_arr, pa.array(values, type=pa.int32()))
            if packed:
                return pa.Table.from_arrays([ids_arr], schema=arrow_schema)
            mask_values = pa.Array.from_buffers(pa.int8(), pos, [None, pa.py_buffer(b"\x01" * pos)])
            mask_arr = pa.ListArray.from_arrays(offsets_arr, mask_values)
            return pa.Table.from_arrays([ids_arr, mask_arr], schema=arrow_schema)

        kept = []
        for ids in encoded:
            if not packed and len(ids) > cap:
                ids = ids[:cap]
            # The encode hands back a list of its own, so the terminator is appended rather than copied around one.
            if add_eos:
                ids.append(eos_id)
            if ids:
                kept.append(ids)
        if packed:
            return {"input_ids": kept}
        return {"input_ids": kept, "attention_mask": [[1] * len(ids) for ids in kept]}

    return process_batch
