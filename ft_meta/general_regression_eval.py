#!/usr/bin/env python3
"""The general-capability regression suite: 25 held-out items a fine-tune must not get worse at.

The competition rules require a general check for regressions beside the domain
eval, and this is it. The items are deliberately outside the kernel-engineering
subject of ``eval_tasks.jsonl`` — grade-school arithmetic, reading
comprehension, logical deduction, format-following — because a LoRA that only
sharpens the domain and dulls everything else has to show up somewhere. Nothing
here overlaps the domain set: the receipt carries the exact/URL/8-gram overlap
report from :mod:`ft_meta.check_overlap` rather than an assurance.

Every item is graded by a program, never by a judge, and the grader is chosen
by the item's ``check`` kind:

``numeric``     the response's final number, compared to ``expected`` within ``tolerance``.
``exact``       the response's answer line, normalized (case, whitespace, punctuation).
``regex``       a structural constraint on the whole response: item counts, word caps, JSON shape.
``code``        the response's one fenced Python block, executed against ``tests`` in a child
                interpreter with a timeout — the same protocol :mod:`ft_meta.eval_verifier` uses.

Usage:
    python -m ft_meta.general_regression_eval --self-check   # grade the suite's own reference replies
    python -m ft_meta.general_regression_eval --plan         # print the item list
    python -m ft_meta.general_regression_eval --overlap      # print the overlap report vs eval_tasks.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ft_meta.check_overlap import check_records_overlap
from ft_meta.eval_verifier import run_task, validate_task

JSON = dict[str, Any]

#: The subject each item belongs to; the receipt reports a pass rate per subject as well as overall.
SUBJECTS: tuple[str, ...] = ("math", "python-coding", "reasoning", "instruction-following")

#: A code item's test body template: ``check`` asserts on the candidate module.
CODE_PREAMBLE = """from __future__ import annotations


def check(candidate, ctx):
    solve = candidate.solve
"""


def _code_item(
    item_id: str,
    prompt: str,
    *,
    tests: str,
    reference: str,
    entrypoint: str = "solve",
) -> JSON:
    """One code item, in the verifier's own task shape so the verifier's sandbox runs it."""
    hidden_test = CODE_PREAMBLE + textwrap.indent(textwrap.dedent(tests).strip() + "\n", "    ")
    return {
        "task_id": item_id,
        "id": item_id,
        "subject": "python-coding",
        "check": "code",
        "messages": [
            {
                "role": "system",
                "content": "You answer with exactly one fenced ```python code block and no other text.",
            },
            {"role": "user", "content": prompt},
        ],
        "task": {
            "task_id": item_id,
            "id": item_id,
            "entrypoint": entrypoint,
            "timeout_s": 30,
            "prompt": prompt,
            "test_code": hidden_test,
            "self_test": hidden_test,
            "solution": reference,
            "reference_code": reference,
        },
    }


def _answer_item(
    item_id: str,
    subject: str,
    prompt: str,
    *,
    check: str,
    expected: str | None = None,
    tolerance: float | None = None,
    pattern: str | None = None,
    pattern_should_match: bool = True,
) -> JSON:
    return {
        "task_id": item_id,
        "id": item_id,
        "subject": subject,
        "check": check,
        "messages": [
            {
                "role": "system",
                "content": "Answer the question directly. End your reply with a final line of the form: Answer: <your answer>",
            },
            {"role": "user", "content": prompt},
        ],
        "expected": expected,
        "tolerance": tolerance,
        "pattern": pattern,
        "pattern_should_match": pattern_should_match,
    }


ITEMS: tuple[JSON, ...] = (
    # --- math: seven items, each with one number ------------------------------------------------
    _answer_item(
        "gen-math-bakery",
        "math",
        "A bakery sells 7 loaves an hour for 6 hours, then 4 loaves an hour for the next 3 hours. "
        "How many loaves does it sell in total?",
        check="numeric",
        expected="54",
    ),
    _answer_item(
        "gen-math-remainder",
        "math",
        "What is the remainder when 2 to the power 40 is divided by 7?",
        check="numeric",
        expected="2",
    ),
    _answer_item(
        "gen-math-average",
        "math",
        "The mean of five numbers is 12. Four of them are 9, 14, 11 and 15. What is the fifth?",
        check="numeric",
        expected="11",
    ),
    _answer_item(
        "gen-math-percent",
        "math",
        "A jacket costs 80 dollars. Its price is cut by 25 percent, then the new price is raised by 10 percent. "
        "What is the final price in dollars?",
        check="numeric",
        expected="66",
    ),
    _answer_item(
        "gen-math-combinations",
        "math",
        "How many distinct ways can a committee of 3 be chosen from 8 people?",
        check="numeric",
        expected="56",
    ),
    _answer_item(
        "gen-math-speed",
        "math",
        "A train covers 180 kilometres in 2 hours 15 minutes. What is its average speed in kilometres per hour, "
        "rounded to the nearest whole number?",
        check="numeric",
        expected="80",
    ),
    _answer_item(
        "gen-math-series",
        "math",
        "What is the sum of the integers from 1 through 100 inclusive?",
        check="numeric",
        expected="5050",
    ),
    # --- python-coding: five items, graded by running the code -----------------------------------
    _code_item(
        "gen-code-running-max",
        "Write a function `solve(values)` that returns a new list holding the running maximum of `values`: "
        "element i is the largest of values[0..i]. An empty input returns an empty list.",
        tests="""
        assert solve([]) == []
        assert solve([3]) == [3]
        assert solve([1, 5, 2, 9, 4]) == [1, 5, 5, 9, 9]
        assert solve([-1, -5, -2]) == [-1, -1, -1]
        """,
        reference="def solve(values):\n    out, best = [], None\n    for value in values:\n        best = value if best is None else max(best, value)\n        out.append(best)\n    return out\n",
    ),
    _code_item(
        "gen-code-dedupe",
        "Write a function `solve(words)` that removes duplicates from a list of strings while keeping the order of "
        "first appearance.",
        tests="""
        assert solve([]) == []
        assert solve(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
        assert solve(["x", "x", "x"]) == ["x"]
        """,
        reference="def solve(words):\n    seen, out = set(), []\n    for word in words:\n        if word not in seen:\n            seen.add(word)\n            out.append(word)\n    return out\n",
    ),
    _code_item(
        "gen-code-word-count",
        "Write a function `solve(text)` that returns a dict mapping each lowercased whitespace-separated word in "
        "`text` to how many times it occurs.",
        tests="""
        assert solve("") == {}
        assert solve("The cat the hat") == {"the": 2, "cat": 1, "hat": 1}
        """,
        reference="def solve(text):\n    counts = {}\n    for word in text.lower().split():\n        counts[word] = counts.get(word, 0) + 1\n    return counts\n",
    ),
    _code_item(
        "gen-code-flatten",
        "Write a function `solve(nested)` that flattens a list of lists one level deep, leaving the order intact.",
        tests="""
        assert solve([]) == []
        assert solve([[1, 2], [], [3]]) == [1, 2, 3]
        assert solve([["a"], ["b", "c"]]) == ["a", "b", "c"]
        """,
        reference="def solve(nested):\n    return [value for chunk in nested for value in chunk]\n",
    ),
    _code_item(
        "gen-code-celsius",
        "Write a function `solve(readings)` that converts a list of Celsius temperatures to Fahrenheit, rounded to "
        "one decimal place, returning a list of floats.",
        tests="""
        assert solve([]) == []
        assert solve([0, 100, -40]) == [32.0, 212.0, -40.0]
        assert solve([36.6]) == [97.9]
        """,
        reference="def solve(readings):\n    return [round(value * 9 / 5 + 32, 1) for value in readings]\n",
    ),
    # --- reasoning: seven items, one short answer each -------------------------------------------
    _answer_item(
        "gen-reason-syllogism",
        "reasoning",
        "Every glimmer is a shard. Every shard is a fragment. Is every glimmer necessarily a fragment? "
        "Answer yes or no.",
        check="exact",
        expected="yes",
    ),
    _answer_item(
        "gen-reason-order",
        "reasoning",
        "Four runners finish a race. Ada is not last. Bo finishes immediately before Ada. Cy finishes first. "
        "Who finishes last?",
        check="exact",
        expected="di",
    ),
    _answer_item(
        "gen-reason-sequence",
        "reasoning",
        "What number comes next in the sequence 2, 6, 12, 20, 30, ...?",
        check="numeric",
        expected="42",
    ),
    _answer_item(
        "gen-reason-liars",
        "reasoning",
        "On an island, knights always tell the truth and knaves always lie. A says: 'B is a knave.' "
        "B says: 'A and I are different kinds.' What is A? Answer knight or knave.",
        check="exact",
        expected="knight",
    ),
    _answer_item(
        "gen-reason-scheduling",
        "reasoning",
        "Three meetings must fit in three consecutive hours, one per hour. The budget meeting is not first. "
        "The design meeting is immediately after the budget meeting. The hiring meeting is not last. "
        "Which meeting is first?",
        check="exact",
        expected="hiring",
    ),
    _answer_item(
        "gen-reason-parity",
        "reasoning",
        "Is the product of any three consecutive integers always divisible by 6? Answer yes or no.",
        check="exact",
        expected="yes",
    ),
    _answer_item(
        "gen-reason-reading",
        "reasoning",
        "A warehouse holds 400 crates. On Monday a quarter are shipped out. On Tuesday half of what remains is "
        "shipped out. How many crates are left?",
        check="numeric",
        expected="150",
    ),
    # --- instruction-following: six items, each one structural constraint ------------------------
    _answer_item(
        "gen-instr-json",
        "instruction-following",
        "Reply with a single JSON object on one line holding exactly the keys `city` and `population`, with "
        "`city` set to the string Paris and `population` to the integer 2100000.",
        check="regex",
        pattern=r'^\s*\{\s*"city"\s*:\s*"Paris"\s*,\s*"population"\s*:\s*2100000\s*\}\s*$',
    ),
    _answer_item(
        "gen-instr-word-cap",
        "instruction-following",
        "Describe what a compiler does in exactly twelve words. Reply with the sentence only.",
        check="regex",
        pattern=r"^(?:\S+\s+){11}\S+\.?$",
    ),
    _answer_item(
        "gen-instr-lowercase",
        "instruction-following",
        "In lowercase letters only, name the capital of Japan.",
        check="regex",
        pattern=r"^[^A-Z]*tokyo[^A-Z]*$",
    ),
    _answer_item(
        "gen-instr-no-letter-e",
        "instruction-following",
        "Write a grammatical sentence of at least five words that contains no letter e.",
        check="regex",
        pattern=r"^(?:[^eE\n]*\s+){4,}[^eE\n]*\.?$",
    ),
    _answer_item(
        "gen-instr-bullets",
        "instruction-following",
        "List exactly three benefits of unit tests. Use three lines, each starting with '- '.",
        check="regex",
        pattern=r"^\s*-\s+\S.*\n\s*-\s+\S.*\n\s*-\s+\S.*$",
    ),
    _answer_item(
        "gen-instr-numbered",
        "instruction-following",
        "Give exactly four programming languages, one per line, numbered '1. ' through '4. ' and nothing else.",
        check="regex",
        pattern=r"^\s*1\.\s+\S.*\n\s*2\.\s+\S.*\n\s*3\.\s+\S.*\n\s*4\.\s+\S.*$",
    ),
)

ANSWER_LINE = re.compile(r"answer\s*:\s*(.+)", re.IGNORECASE)
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def normalize_answer(text: str) -> str:
    """The comparison form of an answer: lowercased, punctuation dropped, whitespace collapsed."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\- ]", " ", text.lower())).strip()


def response_answer(response: str) -> str:
    """The text after the last ``Answer:`` marker, or the reply's own last non-empty line."""
    matches = list(ANSWER_LINE.finditer(response))
    if matches:
        captured = matches[-1].group(1).strip()
        if captured:
            return captured
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def grade_numeric(item: JSON, response: str) -> tuple[bool, str]:
    """The last number the reply states, against the item's expected number."""
    numbers = NUMBER.findall(response_answer(response) or response)
    if not numbers:
        return False, "no number in the reply"
    expected = float(str(item["expected"]))
    tolerance = float(item.get("tolerance") or 1e-9)
    got = float(numbers[-1])
    return abs(got - expected) <= tolerance, f"expected {item['expected']}, read {numbers[-1]}"


def grade_exact(item: JSON, response: str) -> tuple[bool, str]:
    answer = normalize_answer(response_answer(response))
    expected = normalize_answer(str(item["expected"]))
    return answer == expected, f"expected {expected!r}, read {answer!r}"


def grade_regex(item: JSON, response: str) -> tuple[bool, str]:
    """A structural constraint on the reply itself, not on its ``Answer:`` line."""
    pattern = item["pattern"]
    matched = re.search(pattern, response.strip(), re.MULTILINE) is not None
    want = bool(item.get("pattern_should_match", True))
    return matched == want, f"pattern {'matched' if matched else 'did not match'} ({len(response)} chars)"


def grade_code(item: JSON, response: str) -> tuple[bool, str]:
    """Run the reply's one fenced Python block against the item's tests, in the verifier's sandbox."""
    task = item["task"]
    try:
        validate_task(task)
    except ValueError as exc:
        return False, f"item is malformed: {exc}"
    block: str | None = None
    for match in re.finditer(r"```([A-Za-z0-9_+-]*)\n(.*?)```", response, re.DOTALL):
        tag, body = match.group(1).lower(), match.group(2)
        if tag in ("python", "py", ""):
            block = body
            break
    if block is None:
        return False, "missing_code_block"
    result = run_task(task, block)
    return result.correct, result.failure_reason or ""


GRADERS = {
    "numeric": grade_numeric,
    "exact": grade_exact,
    "regex": grade_regex,
    "code": grade_code,
}


def grade_item(item: JSON, response: str) -> JSON:
    correct, detail = GRADERS[item["check"]](item, response)
    return {"id": item["task_id"], "subject": item["subject"], "correct": bool(correct), "detail": detail}


#: A reply that satisfies each structural pattern, so the patterns themselves are checked rather than assumed.
STRUCTURAL_WITNESSES: dict[str, str] = {
    "gen-instr-json": '{"city": "Paris", "population": 2100000}',
    "gen-instr-word-cap": "A compiler turns one language into another language for machines to run.",
    "gen-instr-lowercase": "tokyo",
    "gen-instr-no-letter-e": "Our group did work until happy hour.",
    "gen-instr-bullets": "- they catch bugs early\n- they document intent\n- they allow refactoring",
    "gen-instr-numbered": "1. Rust\n2. Python\n3. Go\n4. Elixir",
}


def _reference_response(item: JSON) -> str:
    """What a correct reply looks like for this item, built from the item itself."""
    if item["check"] == "code":
        return f"```python\n{item['task']['solution']}```"
    if item["check"] == "regex":
        return STRUCTURAL_WITNESSES[item["task_id"]]
    return f"Reasoning here.\n\nAnswer: {item['expected']}"


def self_check() -> JSON:
    """Every item gradeable before a model is asked: each reference answer passes its own grader."""
    rows = []
    for item in ITEMS:
        reference_response = _reference_response(item)
        correct, detail = GRADERS[item["check"]](item, reference_response)
        rows.append({"id": item["task_id"], "check": item["check"], "reference_correct": correct, "detail": detail})
    broken = [row for row in rows if not row["reference_correct"]]
    return {"num_items": len(rows), "references_passing": len(rows) - len(broken), "unexpected": broken}


def overlap_report() -> JSON:
    """The suite against the domain eval: exact, URL and 8-gram overlap, all zero."""
    domain = [
        json.loads(line)
        for line in Path(__file__).with_name("eval_tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    items = [
        {"task_id": item["task_id"], "prompt": " ".join(m["content"] for m in item["messages"])} for item in ITEMS
    ]
    report = check_records_overlap(items, domain, ngram_size=8, max_ngram_overlap=0.0)
    return {
        "versus": "ft_meta/eval_tasks.jsonl",
        "exact_matches": int(report.exact_matches),
        "url_matches": int(report.url_matches),
        "ngram_matches": int(report.ngram_matches),
        "max_ngram_overlap": float(report.max_observed_ngram_overlap),
        "clean": int(report.exact_matches) == 0 and int(report.url_matches) == 0 and int(report.ngram_matches) == 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ft_meta.general_regression_eval",
        description="Grade the 25 held-out general-capability items' own reference replies, by program.",
    )
    parser.add_argument("--self-check", action="store_true", help="grade the suite's own reference replies and exit")
    parser.add_argument("--plan", action="store_true", help="print the item list and exit")
    parser.add_argument("--overlap", action="store_true", help="print the overlap report vs eval_tasks.jsonl and exit")
    args = parser.parse_args(argv)

    if args.plan:
        for item in ITEMS:
            print(f"{item['task_id']:26s} {item['subject']:22s} {item['check']}")  # noqa: T201
        return 0
    if args.overlap:
        print(json.dumps(overlap_report(), indent=2))  # noqa: T201
        return 0
    check = self_check()
    payload = {"suite": "ft_meta general capability regression", "num_items": 25, "self_check": check}
    print(json.dumps(payload, indent=2))  # noqa: T201
    return 0 if not check["unexpected"] else 1


__all__ = [
    "ITEMS",
    "STRUCTURAL_WITNESSES",
    "SUBJECTS",
    "grade_code",
    "grade_exact",
    "grade_item",
    "grade_numeric",
    "grade_regex",
    "main",
    "normalize_answer",
    "overlap_report",
    "response_answer",
    "self_check",
]

if __name__ == "__main__":
    raise SystemExit(main())
