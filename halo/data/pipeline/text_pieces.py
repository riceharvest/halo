"""The piece-level encode a raw-text bake runs in place of one tokenizer call per document.

A document splits into its pretokenizer's pieces and the model is asked only about a piece no earlier document
showed, so a repeated word costs a lookup. A document whose split cannot be shown to give the tokenizer's own
ids, and a tokenizer whose shape this module does not reproduce, take that call.
"""

import gc
import json
import logging
import re
import unicodedata
import weakref
from itertools import chain
from typing import Any, NamedTuple

import regex
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

# Texts the split reproduces before it is trusted: contractions in both cases, digit and punctuation runs, runs of
# spaces, tabs, CRLF, Unicode letters, numbers and combining marks, and a document of one character.
_SELF_CHECK_TEXTS = (
    "Hello, world!",
    "a bb ccc  dddd\n\neeeee\t's SHE'S don't IT'S we're I've you'll he'd",
    "one 12 345 6.5% $1,234 (a) [b] {c} <d> -- e_f",
    "e\u0301t\u00e9 na\u00efve \u00e0 la carte \u4f60\u597d \u0645\u0631\u062d\u0628\u0627 \U0001f600 3\u00b7\u00bd",
    "line one\r\nline two\r\n\r\n  trailing   ",
    "  ",
    "x",
)

# Per-tokenizer fast-path state: the resolved plan, absent when the tokenizer's shape is not reproduced, and the
# ids its pieces resolved to. Weak, so a dropped tokenizer takes its cache with it.
_piece_states: "weakref.WeakKeyDictionary[Any, _PieceState]" = weakref.WeakKeyDictionary()

# The ASCII code points a projection reads each Unicode class over, and the escapes it refuses to project: `\b` and
# `\B` are Unicode word boundaries to `regex` and ASCII ones to `re`, and `\X` and `\K` have no ASCII spelling.
_ASCII_CODES = range(0x80)
_ASCII_CHARACTERS = [chr(code) for code in _ASCII_CODES]
_NOT_PROJECTED = frozenset("bBXK")


class _PiecePlan(NamedTuple):
    """How one tokenizer's documents split: its pattern, its model, its added-token guard, whether its normalizer
    runs NFC, and the ASCII projection of its pattern, which splits an ASCII document into the same pieces."""

    pattern: Any
    model: Any
    added: Any
    normalizes: bool
    ascii: Any = None


class _PieceState(NamedTuple):
    """A tokenizer's resolved plan, None when its shape is not reproduced, and the piece ids it accumulated."""

    plan: _PiecePlan | None
    pieces: dict[str, list[int]]


def _byte_level_tables() -> tuple[dict[int, str], dict[int, str]]:
    """The ByteLevel table mapping each byte to one character, over all bytes and over the printable ASCII range
    an ASCII piece stays inside."""
    identity = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    mapped = {byte: chr(byte) for byte in identity}
    spare = iter(range(0x100, 0x200))
    mapped.update({byte: chr(next(spare)) for byte in range(0x100) if byte not in mapped})
    return mapped, {byte: char for byte, char in mapped.items() if byte < 0x80}


_BYTE_LEVEL, _ASCII_BYTE_LEVEL = _byte_level_tables()


def _byte_level(piece: str) -> str:
    """``piece`` with each of its UTF-8 bytes mapped to its ByteLevel character, which is the string the model reads."""
    if piece.isascii():
        return piece.translate(_ASCII_BYTE_LEVEL)
    return "".join(_BYTE_LEVEL[byte] for byte in piece.encode())


def _split_pattern(pre_tokenizer: Any) -> str | None:
    """The pattern of the one ``Split`` a pretokenizer applies before a plain ``ByteLevel`` mapping, or None when the
    pretokenizer is anything else: another step order or a ``ByteLevel`` that splits on its own regex maps text to
    pieces this module does not reproduce."""
    if not isinstance(pre_tokenizer, dict) or pre_tokenizer.get("type") != "Sequence":
        return None
    steps = pre_tokenizer.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        return None
    split, byte_level = steps
    if split.get("type") != "Split" or split.get("behavior") != "Isolated" or split.get("invert"):
        return None
    pattern = (split.get("pattern") or {}).get("Regex")
    if pattern is None:
        return None
    if byte_level.get("type") != "ByteLevel" or byte_level.get("use_regex") or byte_level.get("add_prefix_space"):
        return None
    return pattern


def _added_token_guard(added_tokens: list[dict]) -> Any:
    """A pattern matching any of the tokenizer's added tokens, which its encoder splits a document at before the
    pretokenizer ever sees it, or None when it has none."""
    contents = sorted({entry.get("content") for entry in added_tokens if entry.get("content")}, key=len, reverse=True)
    if not contents:
        return None
    return regex.compile("|".join(regex.escape(content) for content in contents))


def _literal(code: int) -> str:
    """One ASCII character as a regex literal: a control character in hex, anything a class reads specially escaped."""
    if code < 0x20 or code == 0x7F:
        return f"\\x{code:02x}"
    character = chr(code)
    return f"\\{character}" if character in "\\]^-[" else character


def _class_contents(escape: str) -> str | None:
    """The ASCII characters ``escape`` matches, spelled as the inside of a character class, or None when the escape
    does not compile. The members are read from :mod:`regex` one code point at a time, so a class means here exactly
    what it means to the tokenizer's own engine."""
    try:
        probe = regex.compile(escape)
    except regex.error:
        return None
    codes = [code for code in _ASCII_CODES if probe.fullmatch(chr(code))]
    if not codes:
        return ""
    runs = []
    start = previous = codes[0]
    for code in codes[1:]:
        if code != previous + 1:
            runs.append((start, previous))
            start = code
        previous = code
    runs.append((start, previous))
    return "".join(_literal(start) if start == end else f"{_literal(start)}-{_literal(end)}" for start, end in runs)


def _ascii_projection(pattern: str) -> str | None:
    """``pattern`` with every escape whose meaning is a set of code points replaced by the ASCII members of that set,
    and every other character kept as it is, so an ASCII-only document splits under it into the pattern's own pieces.

    None when the pattern holds an escape those members cannot spell: ``\\b`` and ``\\B`` are Unicode word boundaries
    to :mod:`regex` and ASCII ones to :mod:`re`, a grapheme escape has no ASCII spelling, and a class of characters no
    ASCII character is in would lose its own emptiness.
    """
    projected = []
    index, in_class, negated = 0, False, False
    while index < len(pattern):
        character = pattern[index]
        if character == "\\":
            if index + 1 == len(pattern):
                return None
            kind = pattern[index + 1]
            if kind in "pP":
                end = pattern.find("}", index + 2)
                if end < 0:
                    return None
                escape, index = pattern[index : end + 1], end + 1
            elif kind in "sSdDwW":
                escape, index = pattern[index : index + 2], index + 2
            elif kind in _NOT_PROJECTED:
                return None
            else:
                projected.append(pattern[index : index + 2])
                index += 2
                continue
            contents = _class_contents(escape)
            if contents is None:
                return None
            if in_class:
                # An escape no ASCII character matches leaves a negated class as it was, and empties a positive one.
                if contents:
                    projected.append(contents)
                elif not negated:
                    return None
            elif contents:
                projected.append(f"[{contents}]")
            else:
                return None
            continue
        if not in_class and character == "[":
            negated = pattern[index + 1 : index + 2] == "^"
            in_class = True
            projected.append(pattern[index : index + 2] if negated else character)
            index += 2 if negated else 1
            # A class reads a `]` first as one of its members, not as its end.
            if pattern[index : index + 1] == "]":
                projected.append("]")
                index += 1
            continue
        if in_class and character == "]":
            in_class = negated = False
        projected.append(character)
        index += 1
    if in_class:
        return None
    return "".join(projected)


def _splits_alike(original: Any, projection: Any) -> bool:
    """Whether ``projection`` splits every ASCII document the two engines are tried on exactly as ``original`` does:
    the self-check texts that are ASCII, and every one and two character ASCII string, since a class replaced by its
    members can only disagree on a run of members."""
    for text in _SELF_CHECK_TEXTS:
        if text.isascii() and projection.findall(text) != original.findall(text):
            logger.debug("The ASCII projection splits %r differently", text)
            return False
    for first in _ASCII_CHARACTERS:
        if projection.findall(first) != original.findall(first):
            logger.debug("The ASCII projection splits %r differently", first)
            return False
        for second in _ASCII_CHARACTERS:
            pair = first + second
            if projection.findall(pair) != original.findall(pair):
                logger.debug("The ASCII projection splits %r differently", pair)
                return False
    return True


def _ascii_pattern(plan: _PiecePlan) -> Any:
    """The standard library's compiled ASCII projection of ``plan``'s pattern, or None when the pattern has no
    projection or the projection is not shown to split an ASCII document into the pattern's own pieces. The engine
    reading it is another implementation of the same pattern, so the claim is tested, not assumed."""
    projected = _ascii_projection(plan.pattern.pattern)
    if projected is None:
        return None
    try:
        compiled = re.compile(projected)
    except re.error as error:
        logger.debug("The %r pattern has no ASCII projection (%s)", plan.pattern.pattern, error)
        return None
    return compiled if _splits_alike(plan.pattern, compiled) else None


def _reproduces_pretokenizer(backend: Any, plan: _PiecePlan) -> bool:
    """Whether the compiled pattern yields the pretokenizer's own pieces, byte mapping included, on the self-check
    texts: the two engines are different implementations of one pattern, so the claim is tested, not assumed."""
    for text in _SELF_CHECK_TEXTS:
        normalized = unicodedata.normalize("NFC", text) if plan.normalizes else text
        split = [_byte_level(piece) for piece in plan.pattern.findall(normalized)]
        if split != [piece for piece, _ in backend.pre_tokenizer.pre_tokenize_str(normalized)]:
            logger.debug("The %r split disagrees with the tokenizer's pretokenizer on %r", plan.pattern.pattern, text)
            return False
    return True


def _resolve_piece_plan(tokenizer: Any) -> _PiecePlan | None:
    """The plan ``tokenizer`` splits under, or None with a logged reason when its pretokenizer, normalizer or added
    vocabulary is not the shape this module reproduces."""
    # A class that overrides the call encodes another way, the gigatoken proxy among them: its own ids are what the
    # bake must store, and this module reproduces the ones ``PreTrainedTokenizerBase.__call__`` gives.
    if type(tokenizer).__call__ is not PreTrainedTokenizerBase.__call__:
        logger.info(
            "No fast text split for %s: its class overrides __call__, so its ids are not this split's",
            type(tokenizer).__name__,
        )
        return None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        logger.info("No fast text split for %s: it has no fast tokenizer backend", type(tokenizer).__name__)
        return None
    if type(getattr(backend, "pre_tokenizer", None)).__name__ != "Sequence":
        return None
    try:
        state = json.loads(backend.to_str())
    except Exception as error:
        # Not narrowable: a custom Python component raises whatever it raises.
        logger.info("No fast text split for %s: its backend does not serialize (%s)", type(tokenizer).__name__, error)
        return None
    pattern = _split_pattern(state.get("pre_tokenizer"))
    if pattern is None:
        logger.info(
            "No fast text split for %s: its pretokenizer is not a Split then a plain ByteLevel",
            type(tokenizer).__name__,
        )
        return None
    normalizer = state.get("normalizer")
    if normalizer is not None and normalizer.get("type") != "NFC":
        logger.info(
            "No fast text split for %s: its normalizer is %s, not NFC",
            type(tokenizer).__name__,
            normalizer.get("type"),
        )
        return None
    try:
        compiled = regex.compile(pattern)
    except regex.error as error:
        logger.info("No fast text split for %s: its pattern does not compile (%s)", type(tokenizer).__name__, error)
        return None
    if compiled.groups:
        logger.info("No fast text split for %s: its pattern captures groups", type(tokenizer).__name__)
        return None
    plan = _PiecePlan(
        compiled, backend.model, _added_token_guard(state.get("added_tokens") or []), normalizer is not None
    )
    if not _reproduces_pretokenizer(backend, plan):
        logger.warning(
            "No fast text split for %s: its own pretokenizer and the same pattern in %s disagree, so the bake "
            "tokenizes each document through the tokenizer",
            type(tokenizer).__name__,
            type(compiled).__module__,
        )
        return None
    return plan._replace(ascii=_ascii_pattern(plan))


def _tokenizer_ids(tokenizer: Any, text: str) -> list[int]:
    """One document's ids the slow way, which is the whole of what this module reproduces."""
    return tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]


def _pieces_to_trust(text: str, plan: _PiecePlan) -> list[str] | None:
    """The document's pieces, or None when the fast path cannot be shown to give the tokenizer's own ids for it."""
    if plan.normalizes and not text.isascii() and unicodedata.normalize("NFC", text) != text:
        return None
    if plan.added is not None and plan.added.search(text) is not None:
        return None
    # An ASCII document splits under the projection into the same pieces, twice as fast.
    pattern = plan.ascii if plan.ascii is not None and text.isascii() else plan.pattern
    pieces = pattern.findall(text)
    # A pattern that leaves characters unmatched loses them, as the pretokenizer's own split would keep them as pieces.
    return pieces if len("".join(pieces)) == len(text) else None


def _concatenate_piece_ids(pieces: list[str], plan: _PiecePlan, cache: dict[str, list[int]]) -> list[int]:
    """The document's ids: each piece's ids from the cache, the model asked only about a piece no document showed.

    A document every piece of which is cached takes one pass over the C iterators. A document that shows a piece no
    earlier one did takes the loop, which resolves that piece and then extends through the cache itself.
    """
    try:
        return list(chain.from_iterable(map(cache.__getitem__, pieces)))
    except KeyError:
        pass
    ids: list[int] = []
    extend = ids.extend
    cached = cache.get
    for piece in pieces:
        piece_ids = cached(piece)
        if piece_ids is None:
            piece_ids = cache[piece] = [token.id for token in plan.model.tokenize(_byte_level(piece))]
        extend(piece_ids)
    return ids


def encode_text_documents(tokenizer: Any, texts: list[str]) -> list[list[int]]:
    """Each text's ids in order, untruncated and without the bake's EOS: the same ids
    ``tokenizer(text, add_special_tokens=False, truncation=False)`` gives, with the pieces of text already seen
    resolved once per tokenizer instead of once per document.

    A tokenizer whose pretokenizer this module does not reproduce, and a document it cannot prove identical, take
    that call itself; ``texts`` are the non-empty strings of a batch.
    """
    state = _piece_states.get(tokenizer)
    if state is None:
        state = _piece_states[tokenizer] = _PieceState(_resolve_piece_plan(tokenizer), {})
    plan = state.plan
    if plan is None:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and texts and type(tokenizer).__call__ is PreTrainedTokenizerBase.__call__:
            return [enc.ids for enc in backend.encode_batch_fast(texts, add_special_tokens=False)]
        return [_tokenizer_ids(tokenizer, text) for text in texts]
    cache = state.pieces
    encoded = []
    # The loop allocates a string per piece and an int per id and creates no reference cycle, while the piece table is
    # the one long-lived object it grows: collecting during it only rescans that table.
    collecting = gc.isenabled()
    gc.disable()
    try:
        for text in texts:
            pieces = _pieces_to_trust(text, plan)
            encoded.append(
                _tokenizer_ids(tokenizer, text) if pieces is None else _concatenate_piece_ids(pieces, plan, cache)
            )
    finally:
        if collecting:
            gc.enable()
    return encoded
