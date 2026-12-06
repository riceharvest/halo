#!/usr/bin/env python
"""The piece-level text encode returns the tokenizer's own ids for every document, caches a repeated piece once per
tokenizer, and steps aside for a tokenizer or a document whose shape it cannot prove it reproduces."""

import gc

import pytest
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_pieces import (
    _ascii_projection,
    _byte_level,
    _byte_level_tables,
    _class_contents,
    _concatenate_piece_ids,
    _hybrid_split,
    _piece_states,
    _pieces_to_trust,
    encode_text_documents,
    encode_text_documents_arrow,
    prewarm_text_pieces,
    prewarm_vocab_pieces,
)
from halo.data.pipeline.text_rows import build_text_batch_processor

# The pattern Qwen and the GPT-4 family ship: contractions, an optional leading non-letter, letter runs, single
# digits, punctuation runs with their newlines, and whitespace, which the lookahead splits one space at a time.
_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_MERGES = [
    ("t", "h"),
    ("th", "e"),
    ("a", "n"),
    ("an", "d"),
    ("h", "e"),
    ("he", "l"),
    ("hel", "l"),
    ("hell", "o"),
    ("w", "o"),
    ("wo", "r"),
    ("wor", "l"),
    ("worl", "d"),
]


def _fast_tokenizer(pattern: str = _PATTERN, pre_tokenizer=None) -> PreTrainedTokenizerFast:
    """A BPE tokenizer over the byte alphabet, so any text tokenizes, split by ``pattern`` then ByteLevel mapped."""
    byte_level, _ = _byte_level_tables()
    vocab = {char: index for index, char in enumerate(byte_level.values())}
    vocab.update({first + second: len(vocab) + index for index, (first, second) in enumerate(_MERGES)})
    backend = Tokenizer(models.BPE(vocab, _MERGES))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizer or pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")


class _SlowTokenizer:
    """A tokenizer with no fast backend, called one text at a time as the bake calls it."""

    eos_token_id = None
    name_or_path = "org/slow-tokenizer"
    vocab_size = 32000
    chat_template = None

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        return {"input_ids": [100 + len(word) for word in text.split()], "attention_mask": []}


class _OverridingCall:
    """A tokenizer that encodes through its own ``__call__`` while forwarding the backend of one that does not, as
    the gigatoken proxy does; its ids carry a sentinel the piece path would not add."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        return {"input_ids": [*self._inner(text, add_special_tokens=add_special_tokens)["input_ids"], 7]}


_TEXTS = [
    "Hello, world!",
    "a bb ccc  dddd\teeeee",
    "she's SHE'S don't IT'S we're I've you'll he'd",
    "one 12 345 6.5% $1,234 (a) [b] {c}",
    "line one\r\nline two\r\n\r\n  trailing   ",
    "  ",
    "x",
    "e\u0301t\u00e9 na\u00efve \u4f60\u597d \u0645\u0631\u062d\u0628\u0627 \U0001f600",
    "",
]


def _resolved_plan(tokenizer):
    """The plan a tokenizer resolves to, warmed by one document as the bake warms it."""
    encode_text_documents(tokenizer, ["warm the plan"])
    return _piece_states[tokenizer].plan


def _reference(tokenizer, texts):
    return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


@pytest.mark.parametrize("repeat", [1, 3], ids=["once", "repeated-for-the-cache"])
def test_every_document_keeps_the_tokenizers_own_ids(repeat):
    tokenizer = _fast_tokenizer()
    texts = [text for text in _TEXTS if text] * repeat
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)


def test_a_repeated_piece_is_resolved_once_per_tokenizer():
    tokenizer = _fast_tokenizer()
    encode_text_documents(tokenizer, ["hello world"])
    resolved = dict(_piece_states[tokenizer].pieces)
    assert resolved
    encode_text_documents(tokenizer, ["hello world", "hello there, world"])
    assert set(_piece_states[tokenizer].pieces) > set(resolved)


def test_a_document_holding_an_added_token_steps_aside_and_still_matches():
    tokenizer = _fast_tokenizer()
    texts = ["a document <eos> in the middle", "plain  words"]
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)


def test_a_document_a_normalizer_would_change_steps_aside_and_still_matches():
    tokenizer = _fast_tokenizer()
    texts = ["cafe\u0301 au lait", "caf\u00e9 au lait"]
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)


def test_a_pretokenizer_that_splits_on_its_own_regex_steps_aside():
    splitting = pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=True)
    tokenizer = _fast_tokenizer(pre_tokenizer=splitting)
    texts = ["Hello, world!", "a bb  cc"]
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)


def test_a_split_this_module_does_not_reproduce_steps_aside():
    other = r"\w+|\s+|."
    tokenizer = _fast_tokenizer(pattern=other)
    texts = ["Hello, world!", "one 12 345 (a)"]
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)


def test_a_tokenizer_without_a_fast_backend_keeps_its_own_call():
    tokenizer = _SlowTokenizer()
    texts = ["two words", "one"]
    assert encode_text_documents(tokenizer, texts) == [[103, 105], [103]]


def test_a_class_that_overrides_the_call_keeps_its_own_ids():
    tokenizer = _OverridingCall(_fast_tokenizer())
    texts = ["Hello, world!", "a bb  cc"]
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)
    assert _piece_states[tokenizer].plan is None


def test_the_byte_level_table_maps_bytes_as_the_model_reads_them():
    assert _byte_level("hello") == "hello"
    assert _byte_level(" ") == "\u0120"
    assert _byte_level("\u00e9") == "\u00c3\u00a9"
    assert _byte_level("\n") == "\u010a"


class _DroppingPattern:
    """A pattern that leaves one matched piece of every document out, as a pattern not covering the text does."""

    def __init__(self, inner):
        self._inner = inner

    def findall(self, text):
        return self._inner.findall(text)[1:]


def test_a_pattern_that_leaves_a_character_out_steps_aside():
    tokenizer = _fast_tokenizer()
    assert encode_text_documents(tokenizer, ["Hello, world!"]) == _reference(tokenizer, ["Hello, world!"])
    state = _piece_states[tokenizer]
    dropped = state.plan._replace(
        pattern=_DroppingPattern(state.plan.pattern), ascii=_DroppingPattern(state.plan.ascii)
    )
    _piece_states[tokenizer] = state._replace(plan=dropped)
    try:
        assert encode_text_documents(tokenizer, ["Hello, world!"]) == _reference(tokenizer, ["Hello, world!"])
    finally:
        _piece_states[tokenizer] = state


def test_the_piece_map_takes_the_cached_path_and_the_loop_keeps_the_same_ids():
    """A document every piece of which is cached takes the C iterators; the first one that shows a new piece takes the
    loop. Both must hand back the tokenizer's own ids."""
    tokenizer = _fast_tokenizer()
    texts = ["hello world", "hello world", "hello there, world", "hello world"]
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)
    state = _piece_states[tokenizer]
    assert state.pieces
    for text in texts:
        pieces = _pieces_to_trust(text, state.plan)
        assert pieces is not None
        assert _concatenate_piece_ids(pieces, state.plan, state.pieces) == _reference(tokenizer, [text])[0]


def test_a_piece_the_loop_resolved_is_not_mutated_by_the_bake():
    """The EOS the bake appends must not reach the cache: a piece's ids are shared by every document holding it."""
    tokenizer = _fast_tokenizer()
    process = build_text_batch_processor(tokenizer, max_length=64, append_eos=True, packed=True)
    first = process({"text": ["hello world"]})["input_ids"]
    cached = list(_piece_states[tokenizer].pieces["hello"])
    second = process({"text": ["hello world"]})["input_ids"]
    assert first == second == [_reference(tokenizer, ["hello world"])[0] + [tokenizer.eos_token_id]]
    assert _piece_states[tokenizer].pieces["hello"] == cached


def test_the_ascii_projection_is_the_patterns_own_split_of_every_short_ascii_document():
    """A Unicode class replaced by its ASCII members cannot disagree on a run of them, and this checks every run of one
    and of two."""
    plan = _resolved_plan(_fast_tokenizer())
    assert plan.ascii is not None
    for first in range(0x80):
        for second in range(0x80):
            text = chr(first) + chr(second)
            assert plan.ascii.findall(text) == plan.pattern.findall(text), repr(text)
    for text in _TEXTS:
        if text.isascii():
            assert plan.ascii.findall(text) == plan.pattern.findall(text), repr(text)


def test_ascii_documents_take_the_projection_and_still_match():
    tokenizer = _fast_tokenizer()
    texts = ["Hello, world!", "a bb  cc\tdd", "6.5% of $1,234"]
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)
    assert _resolved_plan(tokenizer).ascii is not None


def test_a_pattern_with_no_ascii_spelling_keeps_the_unicode_split():
    r"""``\b`` is a Unicode word boundary to regex and an ASCII one to re, so a pattern holding it is not projected."""
    tokenizer = _fast_tokenizer(pattern=r"\w+\b|\s+|[^\w\s]+")
    texts = ["Hello, world!", "one 12 345 (a)", "e\u0301t\u00e9 na\u00efve"]
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)
    assert _resolved_plan(tokenizer).ascii is None


def test_a_class_of_characters_no_ascii_character_is_in_keeps_the_unicode_split():
    tokenizer = _fast_tokenizer(pattern=r"[\p{Greek}]+|\p{L}+|\s+|.")
    texts = ["Hello, world!", "\u4f60\u597d world"]
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)
    assert _resolved_plan(tokenizer).ascii is None


def test_a_document_that_is_not_ascii_keeps_the_unicode_split():
    tokenizer = _fast_tokenizer()
    texts = ["caf\u00e9 au lait", "na\u00efve \u4f60\u597d 3\u00b7\u00bd"]
    assert encode_text_documents(tokenizer, texts) == _reference(tokenizer, texts)


def test_the_encode_restores_the_collector_it_found():
    tokenizer = _fast_tokenizer()
    was_enabled = gc.isenabled()
    try:
        encode_text_documents(tokenizer, ["hello world"])
        assert gc.isenabled() == was_enabled
        gc.disable()
        encode_text_documents(tokenizer, ["hello world"])
        assert not gc.isenabled()
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


def test_the_encode_restores_the_collector_after_a_failed_document():
    class _Exploding:
        """A pattern that raises on the second document, as a split this module cannot finish would."""

        def __init__(self, inner):
            self._inner = inner
            self.calls = 0

        def findall(self, text):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("split failed")
            return self._inner.findall(text)

    tokenizer = _fast_tokenizer()
    was_enabled = gc.isenabled()
    try:
        _resolved_plan(tokenizer)
        state = _piece_states[tokenizer]
        exploded = state.plan._replace(ascii=_Exploding(state.plan.ascii))
        _piece_states[tokenizer] = state._replace(plan=exploded)
        try:
            with pytest.raises(RuntimeError, match="split failed"):
                encode_text_documents(tokenizer, ["hello world", "goodbye world"])
        finally:
            _piece_states[tokenizer] = state
        assert gc.isenabled() == was_enabled
    finally:
        if was_enabled:
            gc.enable()


def test_the_projection_spells_an_escape_as_the_members_regex_gives_it():
    """Control characters in hex, printable members as themselves, a run as a range."""
    assert _class_contents(r"\p{L}") == "A-Za-z"
    assert _class_contents(r"\p{N}") == "0-9"
    assert _class_contents(r"\s") == "\\x09-\\x0d "
    assert _class_contents(r"\S") == "\\x00-\\x08\\x0e-\\x1f!-\\x7f"
    assert _class_contents(r"\p{Greek}") == ""
    assert _class_contents(r"\p{ThisIsNotAProperty}") is None


def test_the_projection_replaces_classes_inside_and_outside_a_class():
    assert _ascii_projection(r"[\p{L}\p{N}]+") == "[A-Za-z0-9]+"
    assert _ascii_projection(r"[^\r\n\p{L}]") == "[^\\r\\nA-Za-z]"
    assert _ascii_projection(r"\p{L}\s\d") == "[A-Za-z][\\x09-\\x0d ][0-9]"
    # A negated class keeps its meaning when the escape it holds matches no ASCII character: the empty class it is
    # left with no longer compiles, so the projection is dropped rather than used.
    assert _ascii_projection(r"[^\p{Greek}]+") == "[^]+"
    assert _ascii_projection(r"[\p{Greek}]+") is None
    assert _ascii_projection(r"\p{L}\b") is None
    # A class that opens on `]` holds it, so the escape after it is still inside the class.
    assert _ascii_projection(r"[]\p{L}]") == "[]A-Za-z]"
    assert _ascii_projection(r"a\\b") == r"a\\b"
    assert _ascii_projection(r"\x41\.") == "\\x41\\."


def test_hybrid_split_matches_unicode_regex_on_mixed_ascii_and_unicode():
    plan = _resolved_plan(_fast_tokenizer())
    assert plan.ascii is not None
    docs = [
        "Before \u2014 after " + ("the quick brown fox jumps over the lazy dog. " * 4) + "\u201cquoted\u201d\nNext line.",
        "\u00e9clair " + ("plain ascii words 12345 " * 5) + "caf\u00e9",
        "   \r\n" + ("hello world! " * 5) + "na\u00efve\u00a0space  " + ("end of doc. " * 4),
        "she\u2019s don't " + ("more ascii text here, " * 5) + "\u4f60\u597dworld",
        "\U0001f600" + ("a" * 80) + "\U0001f600",
    ]
    for doc in docs:
        assert _hybrid_split(doc, plan.ascii.findall, plan.pattern.findall) == plan.pattern.findall(doc), repr(doc)


@pytest.mark.parametrize("with_eos", [False, True])
def test_encode_text_documents_arrow_matches_encode_text_documents(with_eos):
    tokenizer = _fast_tokenizer()
    texts = [
        "Hello, world!",
        "Before \u2014 after " + ("hello world " * 8) + "\u201cquoted\u201d",
        "a document <eos> in the middle",
        "cafe\u0301 au lait",
        "",
        "hello world",
    ]
    prewarm_text_pieces(tokenizer, texts[:2])
    eos_id = tokenizer.eos_token_id if with_eos else None
    arr, kept = encode_text_documents_arrow(tokenizer, [t for t in texts if t], eos_id=eos_id)
    expected = [
        ids + ([eos_id] if eos_id is not None else [])
        for ids in _reference(tokenizer, [t for t in texts if t])
        if (eos_id is not None or len(ids) > 0)
    ]
    assert kept == len(expected)
    assert arr.to_pylist() == expected


def test_encode_text_documents_arrow_slow_tokenizer_fallback():
    tokenizer = _SlowTokenizer()
    arr, kept = encode_text_documents_arrow(tokenizer, ["two words", "one"], eos_id=999)
    assert kept == 2
    assert arr.to_pylist() == [[103, 105, 999], [103, 999]]


def test_ascii_punct_and_prewarm_vocab_pieces_match_reference():
    tokenizer = _fast_tokenizer()
    prewarm_vocab_pieces(tokenizer, max_entries=65536)
    state = _piece_states[tokenizer]
    assert state.plan is not None
    assert state.plan.ascii_punct is not None
    assert state.piece_bytes
    docs = [
        "It\u2019s a \u201cquoted\u201d em\u2014dash and en\u2013dash at 100\u00b0C \u2022 \u20ac50.",
        "Hello, world! Plain ASCII + ellipsis\u2026 done.",
    ]
    for doc in docs:
        assert state.plan.ascii_punct.findall(doc) == state.plan.pattern.findall(doc)
    arr, kept = encode_text_documents_arrow(tokenizer, docs, eos_id=tokenizer.eos_token_id)
    assert kept == 2
    assert arr.to_pylist() == [ids + [tokenizer.eos_token_id] for ids in _reference(tokenizer, docs)]


def test_o200k_union_class_projects_to_ascii_and_ascii_punct():
    o200k = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tokenizer = _fast_tokenizer(pattern=o200k)
    plan = _resolved_plan(tokenizer)
    assert plan is not None
    assert plan.ascii is not None
    assert plan.ascii_punct is not None
    docs = [
        "Hello, World! It\u2019s 2026 \u2014 GPT-OSS & Inkling-2 work.",
        "CamelCase HTTPServer 12345 \u201cquoted\u201d\n\nNext line.",
        "caf\u00e9 na\u00efve \u4f60\u597d",
    ]
    assert encode_text_documents(tokenizer, docs) == _reference(tokenizer, docs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
