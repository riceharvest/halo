"""The piece-level encode a raw-text bake runs in place of one tokenizer call per document.

A document splits into its pretokenizer's pieces and the model is asked only about a piece no earlier document
showed, so a repeated word costs a lookup. A document whose split cannot be shown to give the tokenizer's own
ids, and a tokenizer whose shape this module does not reproduce, take that call.
"""

import gc
import json
import logging
import re
import struct
import unicodedata
import weakref
from array import array
from itertools import chain
from typing import Any, NamedTuple

import pyarrow as pa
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
    "Plain ASCII prefix before curly quote it\u2019s fine and em\u2014dash then plain ASCII suffix.\n\nSecond paragraph 100\u00b0C.",
    "line one\r\nline two\r\n\r\n  trailing   ",
    "  ",
    "x",
)

_NON_ASCII_RUN = re.compile(r"[^\x00-\x7f]+")

# Safe non-ASCII characters in U+0080..U+27FF that are none of \p{L}, \p{N}, \p{M}, \s (e.g. smart quotes, dashes,
# bullets, currency/math symbols). Any document matching no character in ``_unsafe_non_ascii_pattern()`` is
# mathematically identical under the ASCII+punct projection when the pattern only uses these escapes and ASCII literals.
_PUNCT_SAFE_ESCAPES = frozenset(
    (
        r"\p{L}",
        r"\p{Lu}",
        r"\p{Ll}",
        r"\p{Lt}",
        r"\p{Lm}",
        r"\p{Lo}",
        r"\p{N}",
        r"\p{Nd}",
        r"\p{M}",
        r"\s",
        r"\S",
        r"\r",
        r"\n",
        r"\t",
    )
)
_unsafe_non_ascii_cache: re.Pattern[str] | None = None


def _unsafe_non_ascii_pattern() -> re.Pattern[str]:
    global _unsafe_non_ascii_cache
    if _unsafe_non_ascii_cache is None:
        is_lns = regex.compile(r"[\p{L}\p{N}\p{M}\s]").match
        ranges: list[tuple[int, int]] = []
        start = prev = -1
        for cp in range(0x80, 0x2800):
            if not is_lns(chr(cp)):
                if start == -1:
                    start = prev = cp
                elif cp == prev + 1:
                    prev = cp
                else:
                    ranges.append((start, prev))
                    start = prev = cp
        if start != -1:
            ranges.append((start, prev))
        safe_cls = "".join(f"\\u{a:04x}" if a == b else f"\\u{a:04x}-\\u{b:04x}" for a, b in ranges)
        _unsafe_non_ascii_cache = re.compile(f"[^\\x00-\\x7f{safe_cls}]")
    return _unsafe_non_ascii_cache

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
    runs NFC, its ASCII projection, and its ASCII+safe-Unicode-punctuation projection."""

    pattern: Any
    model: Any
    added: Any
    normalizes: bool
    ascii: Any = None
    ascii_punct: Any = None


class _PieceState(NamedTuple):
    """A tokenizer's resolved plan, None when its shape is not reproduced, and the piece ids/bytes it accumulated."""

    plan: _PiecePlan | None
    pieces: dict[str, list[int]]
    piece_bytes: dict[str, bytes]
    vocab_warmed: list[bool]
    vocab: dict[str, int] | None = None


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
    if all(c.isascii() for c in contents):
        return re.compile("|".join(re.escape(content) for content in contents))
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
    index, in_class, negated, class_has_member = 0, False, False, False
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
                if in_class:
                    class_has_member = True
                index += 2
                continue
            contents = _class_contents(escape)
            if contents is None:
                return None
            if in_class:
                # Inside a union character class ``[A B]``, an escape matching no ASCII character contributes the empty
                # set; only a positive class whose *entire* union is empty loses its meaning.
                if contents:
                    projected.append(contents)
                    class_has_member = True
            elif contents:
                projected.append(f"[{contents}]")
            else:
                return None
            continue
        if not in_class and character == "[":
            negated = pattern[index + 1 : index + 2] == "^"
            in_class = True
            class_has_member = False
            projected.append(pattern[index : index + 2] if negated else character)
            index += 2 if negated else 1
            # A class reads a `]` first as one of its members, not as its end.
            if pattern[index : index + 1] == "]":
                projected.append("]")
                class_has_member = True
                index += 1
            continue
        if in_class and character == "]":
            if not negated and not class_has_member:
                return None
            in_class = negated = class_has_member = False
        elif in_class:
            class_has_member = True
        projected.append(character)
        index += 1
    if in_class:
        return None
    return "".join(projected)


def _hybrid_split_chunk(text: str, split_ascii: Any, split_uni: Any) -> list[str]:
    """Split a non-ASCII chunk by sending only minimal non-ASCII islands (cut at ``[A-Za-z0-9] [A-Za-z0-9]``
    boundaries) to ``regex`` while running the surrounding pure-ASCII spans through stdlib ``re``."""
    out: list[str] = []
    pos = 0
    n = len(text)
    search = _NON_ASCII_RUN.search
    while True:
        m = search(text, pos)
        if m is None:
            if pos < n:
                out.extend(split_ascii(text[pos:]))
            return out
        s = m.start()
        cut_l = text.rfind(" ", pos, s)
        while cut_l > pos and not (text[cut_l - 1].isascii() and text[cut_l - 1].isalnum()):
            cut_l = text.rfind(" ", pos, cut_l)
        if cut_l > pos:
            out.extend(split_ascii(text[pos:cut_l]))
        else:
            cut_l = pos
        e = m.end()
        while True:
            cut_r = text.find(" ", e)
            if cut_r == -1 or cut_r + 1 >= n:
                cut_r = n
                break
            c1, c2 = text[cut_r - 1], text[cut_r + 1]
            if c1.isascii() and c1.isalnum() and c2.isascii() and c2.isalnum():
                nxt = search(text, cut_r + 1, min(n, cut_r + 80))
                if nxt is None:
                    break
                e = nxt.end()
            else:
                e = cut_r + 1
        out.extend(split_uni(text[cut_l:cut_r]))
        pos = cut_r


def _hybrid_split(text: str, split_ascii: Any, split_uni: Any) -> list[str]:
    if "\n\n" not in text:
        return _hybrid_split_chunk(text, split_ascii, split_uni)
    parts = text.split("\n\n")
    out: list[str] = []
    last = len(parts) - 1
    for i, part in enumerate(parts):
        chunk = part + "\n\n" if i < last else part
        if not chunk:
            continue
        if chunk.isascii():
            out.extend(split_ascii(chunk))
        else:
            out.extend(_hybrid_split_chunk(chunk, split_ascii, split_uni))
    return out


def _splits_alike(original: Any, projection: Any) -> bool:
    """Whether ``projection`` splits every ASCII document the two engines are tried on exactly as ``original`` does:
    the self-check texts that are ASCII, every one and two character ASCII string, and the hybrid non-ASCII split."""
    for text in _SELF_CHECK_TEXTS:
        if text.isascii():
            if projection.findall(text) != original.findall(text):
                logger.debug("The ASCII projection splits %r differently", text)
                return False
        elif _hybrid_split(text, projection.findall, original.findall) != original.findall(text):
            logger.debug("The hybrid ASCII-island split diverges on %r", text)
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


def _ascii_punct_pattern(plan: _PiecePlan, ascii_compiled: Any) -> Any:
    """When ``plan.pattern`` uses only ``\\p{L}``, ``\\p{N}``, ``\\s``, ``\\S`` and ASCII literals, a single stdlib
    ``re`` call handles every document whose non-ASCII characters are all outside ``[\\p{L}\\p{N}\\s]``."""
    if ascii_compiled is None:
        return None
    src = plan.pattern.pattern
    if not src.isascii():
        return None
    # Verify every backslash escape in ``src`` is either a literal punctuation escape or in ``_PUNCT_SAFE_ESCAPES``.
    i = 0
    n = len(src)
    while i < n:
        if src[i] == "\\":
            if i + 1 >= n:
                return None
            nxt = src[i + 1]
            if nxt in ("p", "P"):
                if i + 2 >= n or src[i + 2] != "{":
                    return None
                close = src.find("}", i + 3)
                if close == -1:
                    return None
                token = src[i : close + 1]
                if token not in _PUNCT_SAFE_ESCAPES:
                    return None
                i = close + 1
                continue
            if nxt.isalpha() and f"\\{nxt}" not in _PUNCT_SAFE_ESCAPES:
                return None
            i += 2
            continue
        i += 1
    punct_src = ascii_compiled.pattern.replace("[\\x00-\\x08\\x0e-\\x1f!-\\x7f]", "[^\\x09-\\x0d ]")
    try:
        compiled = re.compile(punct_src)
    except re.error:
        return None
    unsafe = _unsafe_non_ascii_pattern()
    for text in _SELF_CHECK_TEXTS:
        if unsafe.search(text) is None and compiled.findall(text) != plan.pattern.findall(text):
            return None
    return compiled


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


def _resolve_piece_plan_and_vocab(tokenizer: Any) -> tuple[_PiecePlan | None, dict[str, int] | None]:
    """The plan ``tokenizer`` splits under (plus its serialized BPE vocab dict to avoid re-parsing JSON), or
    ``(None, None)`` with a logged reason when its pretokenizer, normalizer or added vocabulary is not supported."""
    # A class that overrides the call encodes another way, the gigatoken proxy among them: its own ids are what the
    # bake must store, and this module reproduces the ones ``PreTrainedTokenizerBase.__call__`` gives.
    if type(tokenizer).__call__ is not PreTrainedTokenizerBase.__call__:
        logger.info(
            "No fast text split for %s: its class overrides __call__, so its ids are not this split's",
            type(tokenizer).__name__,
        )
        return None, None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        logger.info("No fast text split for %s: it has no fast tokenizer backend", type(tokenizer).__name__)
        return None, None
    if type(getattr(backend, "pre_tokenizer", None)).__name__ != "Sequence":
        return None, None
    try:
        state = json.loads(backend.to_str())
    except Exception as error:
        # Not narrowable: a custom Python component raises whatever it raises.
        logger.info("No fast text split for %s: its backend does not serialize (%s)", type(tokenizer).__name__, error)
        return None, None
    pattern = _split_pattern(state.get("pre_tokenizer"))
    if pattern is None:
        logger.info(
            "No fast text split for %s: its pretokenizer is not a Split then a plain ByteLevel",
            type(tokenizer).__name__,
        )
        return None, None
    normalizer = state.get("normalizer")
    if normalizer is not None and normalizer.get("type") != "NFC":
        logger.info(
            "No fast text split for %s: its normalizer is %s, not NFC",
            type(tokenizer).__name__,
            normalizer.get("type"),
        )
        return None, None
    try:
        compiled = regex.compile(pattern)
    except regex.error as error:
        logger.info("No fast text split for %s: its pattern does not compile (%s)", type(tokenizer).__name__, error)
        return None, None
    if compiled.groups:
        logger.info("No fast text split for %s: its pattern captures groups", type(tokenizer).__name__)
        return None, None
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
        return None, None
    ascii_compiled = _ascii_pattern(plan)
    resolved = plan._replace(ascii=ascii_compiled, ascii_punct=_ascii_punct_pattern(plan, ascii_compiled))
    vocab = state.get("model", {}).get("vocab")
    return resolved, vocab if isinstance(vocab, dict) else None


def _resolve_piece_plan(tokenizer: Any) -> _PiecePlan | None:
    return _resolve_piece_plan_and_vocab(tokenizer)[0]


def _tokenizer_ids(tokenizer: Any, text: str) -> list[int]:
    """One document's ids the slow way, which is the whole of what this module reproduces."""
    return tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]


def _pieces_to_trust(text: str, plan: _PiecePlan) -> list[str] | None:
    """The document's pieces, or None when the fast path cannot be shown to give the tokenizer's own ids for it."""
    is_ascii = text.isascii()
    if plan.normalizes and not is_ascii and unicodedata.normalize("NFC", text) != text:
        return None
    if plan.added is not None and plan.added.search(text) is not None:
        return None
    if plan.ascii is not None:
        if is_ascii:
            pieces = plan.ascii.findall(text)
        elif plan.ascii_punct is not None and _unsafe_non_ascii_pattern().search(text) is None:
            pieces = plan.ascii_punct.findall(text)
        else:
            pieces = _hybrid_split_chunk(text, plan.ascii.findall, plan.pattern.findall)
    else:
        pieces = plan.pattern.findall(text)
    # A pattern that leaves characters unmatched loses them, as the pretokenizer's own split would keep them as pieces.
    return pieces if sum(map(len, pieces)) == len(text) else None


def _resolve_piece_state(tokenizer: Any) -> _PieceState:
    state = _piece_states.get(tokenizer)
    if state is None:
        plan, vocab = _resolve_piece_plan_and_vocab(tokenizer)
        state = _piece_states[tokenizer] = _PieceState(plan, {}, {}, [False], vocab)
    return state


_PACK_I1 = struct.Struct("<i").pack
_PACK_I2 = struct.Struct("<ii").pack
_PACK_I3 = struct.Struct("<iii").pack


def _concatenate_piece_bytes(
    pieces: list[str],
    plan: _PiecePlan,
    b_cache: dict[str, bytes],
) -> bytes:
    """Encode ``pieces`` directly into packed little-endian ``int32`` bytes without allocating a Python ``list[int]``."""
    try:
        return b"".join(map(b_cache.__getitem__, pieces))
    except KeyError:
        pass
    parts: list[bytes] = []
    append = parts.append
    b_get = b_cache.get
    tokenize = plan.model.tokenize
    for piece in pieces:
        raw = b_get(piece)
        if raw is None:
            toks = tokenize(_byte_level(piece))
            nt = len(toks)
            if nt == 1:
                raw = _PACK_I1(toks[0].id)
            elif nt == 2:
                raw = _PACK_I2(toks[0].id, toks[1].id)
            elif nt == 3:
                raw = _PACK_I3(toks[0].id, toks[1].id, toks[2].id)
            else:
                raw = array("i", (t.id for t in toks)).tobytes()
            b_cache[piece] = raw
        append(raw)
    return b"".join(parts)


def prewarm_vocab_pieces(tokenizer: Any, *, max_entries: int = 65536) -> None:
    """Pre-seed ``piece_bytes`` with exact single-token BPE vocabulary entries once before ``fork()`` so worker
    processes hit ~87-92% of pieces without redundant BPE lookups or re-parsing tokenizer JSON."""
    state = _resolve_piece_state(tokenizer)
    plan = state.plan
    if plan is None or state.vocab_warmed[0]:
        return
    state.vocab_warmed[0] = True
    vocab = state.vocab
    if not vocab:
        return
    trans = {ord(v): k for k, v in _BYTE_LEVEL.items()}
    b_cache = state.piece_bytes
    tokenize = plan.model.tokenize
    pack1 = _PACK_I1
    # Release the reference to the full vocab dict after seeding so fork() does not copy its page tables.
    _piece_states[tokenizer] = state._replace(vocab=None)
    items = (
        vocab.items()
        if len(vocab) <= max_entries
        else ((tok_str, tid) for tok_str, tid in vocab.items() if tid < max_entries)
    )
    for tok_str, tid in items:
        res = tokenize(tok_str)
        if len(res) == 1 and res[0].id == tid:
            try:
                raw_piece = tok_str.translate(trans).encode("latin1").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
            b_cache[raw_piece] = pack1(tid)


def prewarm_text_pieces(tokenizer: Any, texts: list[str]) -> None:
    """Populate the tokenizer's piece caches before ``fork()`` so worker processes share warm entries via CoW."""
    state = _resolve_piece_state(tokenizer)
    plan = state.plan
    if plan is None or not texts:
        return
    b_cache = state.piece_bytes
    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        pieces = _pieces_to_trust(text, plan)
        if pieces is not None:
            _concatenate_piece_bytes(pieces, plan, b_cache)


def encode_text_documents_arrow(
    tokenizer: Any, texts: list[str], *, eos_id: int | None
) -> tuple[pa.ListArray, int]:
    """Encode non-empty ``texts`` directly into a zero-copy ``pa.ListArray`` of ``int32`` token ids."""
    state = _resolve_piece_state(tokenizer)
    plan = state.plan
    eos_bytes = struct.pack("<i", eos_id) if eos_id is not None else b""
    offsets = array("i", [0])
    parts: list[bytes] = []
    pos = 0
    if plan is None:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and texts and type(tokenizer).__call__ is PreTrainedTokenizerBase.__call__:
            encoded_list = [enc.ids for enc in backend.encode_batch_fast(texts, add_special_tokens=False)]
        else:
            encoded_list = [_tokenizer_ids(tokenizer, text) for text in texts]
        for ids in encoded_list:
            n = len(ids)
            if eos_id is not None:
                parts.append(array("i", ids).tobytes())
                parts.append(eos_bytes)
                pos += n + 1
                offsets.append(pos)
            elif n > 0:
                parts.append(array("i", ids).tobytes())
                pos += n
                offsets.append(pos)
    else:
        b_cache = state.piece_bytes
        collecting = gc.isenabled()
        gc.disable()
        try:
            for text in texts:
                pieces = _pieces_to_trust(text, plan)
                if pieces is None:
                    ids = _tokenizer_ids(tokenizer, text)
                    raw = array("i", ids).tobytes()
                else:
                    raw = _concatenate_piece_bytes(pieces, plan, b_cache)
                n = len(raw) >> 2
                if eos_id is not None:
                    parts.append(raw)
                    parts.append(eos_bytes)
                    pos += n + 1
                    offsets.append(pos)
                elif n > 0:
                    parts.append(raw)
                    pos += n
                    offsets.append(pos)
        finally:
            if collecting:
                gc.enable()
    kept = len(offsets) - 1
    buf = b"".join(parts)
    val_arr = pa.Array.from_buffers(pa.int32(), pos, [None, pa.py_buffer(buf)])
    off_arr = pa.Array.from_buffers(pa.int32(), len(offsets), [None, pa.py_buffer(offsets)])
    return pa.ListArray.from_arrays(off_arr, val_arr), kept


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
    state = _resolve_piece_state(tokenizer)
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
