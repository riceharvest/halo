#!/usr/bin/env python3
"""Turn the ft-meta training rows into fenced code blocks, so the verifier can read what the model writes.

The eval bank grades an answer by extracting a ```` ```python ```` fenced block
(:func:`ft_meta.eval_verifier.extract_code_block`) and executing it. The training rows never
carried a fence: an assistant turn is the verified ``solution`` followed by a teacher's prose
paragraph. A model trained on that emits exactly that, so every response scored
``missing_code_block`` no matter how correct it was. The fence belongs in the data; the verifier's
contract is shared with the other tracks' verifiers and stays as it is.

The body of the fence is the row's own ``solution`` field — byte for byte, not a guess cut out of
the prose. Two rules pin it, and :func:`verify` re-checks both on every row:

* ``solution`` is a byte prefix of the assistant turn it was rendered into, and
* ``solution`` is the longest prefix of that turn ``ast.parse`` accepts, so it is the code the turn
  actually starts with rather than a boundary this module picked.

The trailing prose paragraph is dropped from the assistant turn. Keeping it outside the fence would
contradict the system directive the same build appends ("...and nothing outside it") and would teach
an answer shape the grader does not read; every field that records the teacher's work -- ``solution``,
``self_test``, ``candidates``, ``judge`` -- keeps it untouched. ``completion`` is a byte-identical
mirror of the last assistant turn in all 420 source rows, and stays one.

Usage:
    python -m ft_meta.build_fenced_dataset --input partner-factory/ft_meta/train_verified.jsonl \\
        --output partner-factory/ft_meta/train_verified_fenced.jsonl --report /tmp/fenced_report.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

#: The one line the build appends to a row's system turn, after the row's own text.
SYSTEM_DIRECTIVE = (
    "Respond with exactly one ```python fenced code block containing the complete implementation, "
    "and nothing outside it."
)
#: Separates the row's own system text from the directive, so neither reads as part of the other.
SYSTEM_JOIN = "\n\n"
#: Fence tags :func:`ft_meta.eval_verifier.extract_code_block` executes.
FENCE_OPEN = "```python"
FENCE_CLOSE = "```"
#: Fields a build may rewrite. Everything else is compared byte for byte against the source row.
REWRITABLE_FIELDS = ("messages", "completion")
#: A fenced block as the verifier's own regex reads one, so this module counts blocks the same way.
_FENCE_RE = re.compile(r"```(?P<lang>[A-Za-z0-9_+-]*)\n(?P<body>.*?)```", re.DOTALL)


def fence_code(code: str) -> str:
    """One ```` ```python ```` block around ``code``, with no trailing blank line inside the fence."""
    body = code.rstrip()
    if not body.strip():
        raise ValueError("refusing to fence an empty solution")
    if FENCE_CLOSE in body:
        raise ValueError("the solution already contains a fence, so the block would not be the only one")
    return f"{FENCE_OPEN}\n{body}\n{FENCE_CLOSE}"


def code_prefix(text: str) -> str | None:
    """Longest prefix of ``text`` (cut at a line boundary) that ``ast.parse`` accepts, or None.

    Independent of the ``solution`` field: it reads the assistant turn alone, which is what makes it
    usable as a check on that field instead of a second copy of the same assumption.
    """
    lines = text.split("\n")
    for end in range(len(lines), 0, -1):
        candidate = "\n".join(lines[:end])
        if not candidate.strip():
            continue
        try:
            ast.parse(candidate)
        except SyntaxError:
            continue
        return candidate
    return None


def _last_assistant_index(messages: Sequence[dict[str, Any]]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            return index
    raise ValueError("row carries no assistant turn")


def _system_index(messages: Sequence[dict[str, Any]]) -> int | None:
    for index, message in enumerate(messages):
        if message.get("role") == "system":
            return index
    return None


def fence_row(row: dict[str, Any]) -> dict[str, Any]:
    """One source row with its last assistant turn fenced and the system directive appended.

    Idempotent: a row whose assistant turn is already one fenced block, and whose system turn already
    carries the directive, comes back unchanged.
    """
    built = json.loads(json.dumps(row))
    messages = built["messages"]
    index = _last_assistant_index(messages)
    solution = str(built.get("solution") or "")
    content = str(messages[index].get("content") or "")
    if not solution:
        raise ValueError(f"{built.get('task_id')}: row carries no solution to fence")
    try:
        ast.parse(solution)
    except SyntaxError as exc:
        raise ValueError(f"{built.get('task_id')}: the solution does not parse: {exc}") from exc

    already_fenced = content.strip().startswith(FENCE_OPEN) and content.count(FENCE_CLOSE) == 2
    if already_fenced:
        body = content.strip()[len(FENCE_OPEN) : -len(FENCE_CLOSE)].strip("\n")
        if body.strip() != solution.strip():
            raise ValueError(f"{built.get('task_id')}: the turn is fenced, but not around its own solution")
    else:
        if not content.startswith(solution):
            raise ValueError(f"{built.get('task_id')}: the solution is not a prefix of the assistant turn")
        prefix = code_prefix(content)
        if prefix is None or prefix.strip() != solution.strip():
            raise ValueError(f"{built.get('task_id')}: the solution is not the code the assistant turn starts with")
        messages[index]["content"] = fence_code(solution)
        if "completion" in built and built["completion"] == content:
            built["completion"] = messages[index]["content"]

    system = _system_index(messages)
    if system is not None:
        text = str(messages[system].get("content") or "")
        if SYSTEM_DIRECTIVE not in text:
            messages[system]["content"] = text + SYSTEM_JOIN + SYSTEM_DIRECTIVE
    return built


def fence_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every row fenced, in the order given."""
    return [fence_row(row) for row in rows]


def _fenced_blocks(text: str) -> list[str]:
    """Bodies of the ```` ```python ```` blocks in ``text``, the way the verifier's regex reads them."""
    return [m.group("body") for m in _FENCE_RE.finditer(text) if (m.group("lang") or "").strip().lower() == "python"]


def _digest(rows: Sequence[dict[str, Any]]) -> str:
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n" for row in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify(source: Sequence[dict[str, Any]], built: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Every claim the build makes, re-checked against both sides. Raises on the first that fails."""
    if len(source) != len(built):
        raise ValueError(f"row count changed: {len(source)} -> {len(built)}")
    problems: list[str] = []
    parsed_rows = 0
    unchanged: Counter[str] = Counter()
    changed: Counter[str] = Counter()
    for original, row in zip(source, built, strict=True):
        task_id = str(original.get("task_id"))
        if sorted(original) != sorted(row):
            problems.append(f"{task_id}: row keys changed")
            continue
        for field in original:
            if field in REWRITABLE_FIELDS:
                continue
            if json.dumps(original[field], sort_keys=True) != json.dumps(row[field], sort_keys=True):
                problems.append(f"{task_id}: field {field!r} changed")
            else:
                unchanged[field] += 1
        if _system_index(row["messages"]) is None:
            problems.append(f"{task_id}: no system turn to carry the directive")
        system = _system_index(row["messages"])
        if system is not None:
            before_system = str(original["messages"][system]["content"])
            if SYSTEM_DIRECTIVE not in before_system:
                before_system = before_system + SYSTEM_JOIN + SYSTEM_DIRECTIVE
            if str(row["messages"][system]["content"]) != before_system:
                problems.append(f"{task_id}: the system turn is not the row's own text plus the directive")
        index = _last_assistant_index(row["messages"])
        content = str(row["messages"][index]["content"])
        if content != fence_code(str(original["solution"])):
            problems.append(f"{task_id}: the assistant turn is not the fence around its own solution")
        blocks = _fenced_blocks(content)
        if len(blocks) != 1:
            problems.append(f"{task_id}: {len(blocks)} fenced python blocks, want exactly 1")
            continue
        try:
            ast.parse(blocks[0])
        except SyntaxError as exc:
            problems.append(f"{task_id}: fenced block does not parse: {exc}")
            continue
        parsed_rows += 1
        if blocks[0].strip("\n") + "\n" != str(original["solution"]).rstrip("\n") + "\n":
            problems.append(f"{task_id}: the fenced block is not the row's solution")
        # The turns before the assistant one, apart from the system turn the directive rides in.
        for turn in range(index):
            if turn == system:
                continue
            if row["messages"][turn] != original["messages"][turn]:
                problems.append(f"{task_id}: turn {turn} before the assistant one changed")
        if "completion" in original and row["completion"] != content:
            problems.append(f"{task_id}: completion is no longer a mirror of the assistant turn")
        if "completion" in original and original["completion"] == original["messages"][index]["content"]:
            changed["completion"] += 1
        if str(row["messages"][system]["content"]) != str(original["messages"][system]["content"]):
            changed["messages[0].content"] += 1
        changed["messages[-1].content"] += 1
    if problems:
        raise ValueError(f"{len(problems)} verification failures, first 10: {problems[:10]}")
    return {
        "rows": len(built),
        "rows_with_exactly_one_fenced_python_block": len(built),
        "fenced_blocks_ast_clean": parsed_rows,
        "fields_byte_identical": dict(sorted(unchanged.items())),
        "fields_rewritten": dict(sorted(changed.items())),
        "sha256": _digest(built),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """The rows of a JSONL bank, refusing a blank line rather than skipping it silently."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                raise ValueError(f"{path}:{line_no}: blank line")
            rows.append(json.loads(stripped))
    return rows


def dump_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Write ``rows`` one JSON object per line, byte-stable for a re-run to compare."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def diff_summary(source: Sequence[dict[str, Any]], built: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Which fields moved and by how much, so nothing outside the two intended edits can hide."""
    per_field: dict[str, dict[str, int]] = {}
    for original, row in zip(source, built, strict=True):
        for field in original:
            before = original[field]
            after = row.get(field)
            if json.dumps(before, sort_keys=True) == json.dumps(after, sort_keys=True):
                continue
            entry = per_field.setdefault(field, {"rows_changed": 0, "chars_removed": 0, "chars_added": 0})
            entry["rows_changed"] += 1
            before_chars = len(json.dumps(before, ensure_ascii=False))
            after_chars = len(json.dumps(after, ensure_ascii=False))
            entry["chars_removed"] += max(0, before_chars - after_chars)
            entry["chars_added"] += max(0, after_chars - before_chars)
    return {"changed_fields": per_field, "unchanged_fields": sorted(set(source[0]) - set(per_field))}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--input", type=Path, required=True, help="the unfenced training bank")
    parser.add_argument("--output", type=Path, required=True, help="where the fenced bank is written")
    parser.add_argument("--report", type=Path, default=None, help="also write the report JSON here")
    parser.add_argument("--quiet", action="store_true", help="write the file, print nothing")
    args = parser.parse_args(argv)

    source = load_jsonl(args.input)
    built = fence_rows(source)
    report = verify(source, built)
    report["input"] = str(args.input)
    report["output"] = str(args.output)
    report["input_sha256"] = _digest(source)
    report["diff"] = diff_summary(source, built)
    dump_jsonl(built, args.output)
    report["output_sha256_on_disk"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(json.dumps(report, indent=2))  # noqa: T201 - CLI output is the interface
    return 0


__all__ = [
    "FENCE_CLOSE",
    "FENCE_OPEN",
    "SYSTEM_DIRECTIVE",
    "code_prefix",
    "diff_summary",
    "dump_jsonl",
    "fence_code",
    "fence_row",
    "fence_rows",
    "load_jsonl",
    "main",
    "verify",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
