#!/usr/bin/env python3
"""The general-capability regression suite: 25 held-out items a fine-tune must not dull.

A domain sharpening that quietly costs general capability is the classic post-training
failure, and the competition's rules ask for a general check beside the domain bench. The
items here are deliberately outside the data-pipeline subject of ``eval_tasks.jsonl`` —
grade-school arithmetic, small pure-Python problems, deduction — so a LoRA that only
sharpens pyarrow shows up as a regression instead of hiding inside its own subject.

Every item is graded by a program, never by a judge, and the grader follows the item's
``check`` kind:

``numeric``     the final number of the reply, against ``expected`` within ``tolerance``.
``exact``       the reply's answer line, normalised (case, punctuation, whitespace).
``regex``       a structural constraint on the whole reply: line counts, word caps, JSON shape.
``code``        the reply's one fenced Python block, executed against the item's test in the
                sandbox :mod:`ft_hf.eval_verifier` owns — the same jail the domain bank uses.

``--self-test`` proves the suite before a model is asked: every item's reference reply passes
its own grader (25/25) and a wrong reply fails. ``--overlap`` measures the suite against the
committed domain bank with the exact / URL / 8-gram gate, so "0% overlap" is a receipt rather
than an assurance.

Usage::

    python -m ft_hf.general_regression_eval --self-test --overlap
    python -m ft_hf.general_regression_eval --base-url http://127.0.0.1:8000/v1 \\
        --model ft-hf-lora --seeds 42,43,44 --json-out competition/artifacts/ft_hf_general.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ft_hf.decontam import check_overlap, load_jsonl
from ft_hf.eval_verifier import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEEDS,
    EVAL_TASKS_PATH,
    CodeBlockMissing,
    extract_code_block,
    post_chat,
    run_task,
)

JSON = dict[str, Any]

#: The subject each item belongs to; the receipt reports a pass rate per subject as well as overall.
SUBJECTS: tuple[str, ...] = ("math", "python-coding", "reasoning", "instruction-following")

#: How a code item is asked, and the shape its reference module keeps.
CODE_SYSTEM = "You answer with exactly one fenced ```python code block and no other text."
ANSWER_SYSTEM = (
    "Answer the question directly and briefly. End your reply with a final line of the form: Answer: <your answer>"
)
FORMAT_SYSTEM = "Follow the format instructions exactly and output nothing else."

_ANSWER_LINE = re.compile(r"answer\s*:\s*(.+)", re.IGNORECASE)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _code_item(item_id: str, prompt: str, *, reference: str, test_code: str) -> JSON:
    """One code item, in the domain bench's own task shape so its sandbox runs it."""
    return {
        "id": item_id,
        "subject": "python-coding",
        "check": "code",
        "messages": [
            {"role": "system", "content": CODE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "reference": reference,
        "test_code": test_code,
        "timeout_s": 30,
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
) -> JSON:
    """One answer item: a number, an exact string, or a structural constraint on the reply."""
    system = FORMAT_SYSTEM if check == "regex" else ANSWER_SYSTEM
    return {
        "id": item_id,
        "subject": subject,
        "check": check,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "expected": expected,
        "tolerance": tolerance,
        "pattern": pattern,
    }


ITEMS: tuple[JSON, ...] = (
    # --- math: seven items, one number each -----------------------------------------------------
    _answer_item(
        "gen-math-bakery",
        "math",
        "A bakery sells 7 loaves an hour for 6 hours, then 4 loaves an hour for the next 3 hours. "
        "How many loaves does it sell in total?",
        check="numeric",
        expected="54",
    ),
    _answer_item(
        "gen-math-average-speed",
        "math",
        "A train covers 180 kilometres in 3 hours, then another 240 kilometres in 4 hours. "
        "What was its average speed over the whole journey, in kilometres per hour?",
        check="numeric",
        expected="60",
    ),
    _answer_item(
        "gen-math-tiles",
        "math",
        "A floor is 12 feet by 9 feet. Square tiles are 1.5 feet on a side. "
        "How many whole tiles cover the floor with no cutting?",
        check="numeric",
        expected="48",
    ),
    _answer_item(
        "gen-math-discount",
        "math",
        "A jacket costs 80 dollars. It is discounted by 25 percent, and the discounted price is then "
        "taxed at 10 percent. What is the final price in dollars?",
        check="numeric",
        expected="66",
    ),
    _answer_item(
        "gen-math-weeks",
        "math",
        "How many whole weeks fit into 100 days, and how many days are left over? "
        "Answer with the number of leftover days only.",
        check="numeric",
        expected="2",
    ),
    _answer_item(
        "gen-math-shelf",
        "math",
        "A shelf holds 8 books per row and has 6 rows full. Then 14 books are taken away. How many books remain?",
        check="numeric",
        expected="34",
    ),
    _answer_item(
        "gen-math-sequence",
        "math",
        "What is the next term of the sequence 2, 6, 18, 54, ... ?",
        check="numeric",
        expected="162",
    ),
    # --- python-coding: six small pure-Python problems -------------------------------------------
    _code_item(
        "gen-code-dedupe",
        "Write solve(xs) that returns a new list with duplicates removed, keeping the order in which "
        "values first appeared. solve([]) must return [].",
        reference=(
            "def solve(xs):\n"
            "    seen = set()\n"
            "    out = []\n"
            "    for value in xs:\n"
            "        if value not in seen:\n"
            "            seen.add(value)\n"
            "            out.append(value)\n"
            "    return out\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve([3, 1, 3, 2, 1]) == [3, 1, 2], solve([3, 1, 3, 2, 1])\n"
            "assert solve([]) == [], solve([])\n"
            "assert solve(['b', 'a', 'b']) == ['b', 'a'], solve(['b', 'a', 'b'])\n"
        ),
    ),
    _code_item(
        "gen-code-word-count",
        "Write solve(text) that returns a dict mapping each whitespace-separated word, lowercased, "
        "to how many times it occurs. Punctuation is kept as part of the word.",
        reference=(
            "def solve(text):\n"
            "    counts = {}\n"
            "    for word in text.split():\n"
            "        key = word.lower()\n"
            "        counts[key] = counts.get(key, 0) + 1\n"
            "    return counts\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve('a A b') == {'a': 2, 'b': 1}, solve('a A b')\n"
            "assert solve('') == {}, solve('')\n"
            "assert solve('one,two one,two') == {'one,two': 2}, solve('one,two one,two')\n"
        ),
    ),
    _code_item(
        "gen-code-chunks",
        "Write solve(xs, size) that returns the list of consecutive chunks of xs, each of length size "
        "except possibly the last. Nothing may be dropped, and size must be at least 1.",
        reference=(
            "def solve(xs, size):\n"
            "    if size < 1:\n"
            "        raise ValueError('size must be at least 1')\n"
            "    return [list(xs[index : index + size]) for index in range(0, len(xs), size)]\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]], solve([1, 2, 3, 4, 5], 2)\n"
            "assert solve([], 3) == [], solve([], 3)\n"
            "assert solve([1], 1) == [[1]], solve([1], 1)\n"
            "try:\n"
            "    solve([1], 0)\n"
            "except ValueError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('size 0 must be refused')\n"
        ),
    ),
    _code_item(
        "gen-code-binary-search",
        "Write solve(xs, target) that returns the index of target in the ascending list xs using "
        "binary search, or -1 when target is absent.",
        reference=(
            "def solve(xs, target):\n"
            "    low, high = 0, len(xs) - 1\n"
            "    while low <= high:\n"
            "        middle = (low + high) // 2\n"
            "        if xs[middle] == target:\n"
            "            return middle\n"
            "        if xs[middle] < target:\n"
            "            low = middle + 1\n"
            "        else:\n"
            "            high = middle - 1\n"
            "    return -1\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve([1, 3, 5, 7], 5) == 2, solve([1, 3, 5, 7], 5)\n"
            "assert solve([1, 3, 5, 7], 4) == -1, solve([1, 3, 5, 7], 4)\n"
            "assert solve([], 1) == -1, solve([], 1)\n"
        ),
    ),
    _code_item(
        "gen-code-run-length",
        "Write solve(text) that returns the run-length encoding of text as a list of [character, count] "
        "pairs, in order. The empty string gives an empty list.",
        reference=(
            "def solve(text):\n"
            "    runs = []\n"
            "    for character in text:\n"
            "        if runs and runs[-1][0] == character:\n"
            "            runs[-1][1] += 1\n"
            "        else:\n"
            "            runs.append([character, 1])\n"
            "    return runs\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve('aaabbc') == [['a', 3], ['b', 2], ['c', 1]], solve('aaabbc')\n"
            "assert solve('') == [], solve('')\n"
            "assert solve('ab') == [['a', 1], ['b', 1]], solve('ab')\n"
        ),
    ),
    _code_item(
        "gen-code-integers",
        "Write solve(text) that returns every integer appearing in text, in order, as ints. "
        "A minus sign directly before the digits makes the number negative.",
        reference=(
            "import re\n\n\ndef solve(text):\n    return [int(match) for match in re.findall(r'-?\\d+', text)]\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve('a 1 b -22 c 3') == [1, -22, 3], solve('a 1 b -22 c 3')\n"
            "assert solve('none') == [], solve('none')\n"
            "assert solve('0') == [0], solve('0')\n"
        ),
    ),
    # --- reasoning: six items, deduction rather than recall --------------------------------------
    _answer_item(
        "gen-reason-syllogism",
        "reasoning",
        "All Bloops are Razzies. All Razzies are Lazzies. Are all Bloops Lazzies? Answer yes or no.",
        check="exact",
        expected="yes",
    ),
    _answer_item(
        "gen-reason-contrapositive",
        "reasoning",
        "If it rains the ground is wet. The ground is not wet. Did it rain? Answer yes or no.",
        check="exact",
        expected="no",
    ),
    _answer_item(
        "gen-reason-kilogram",
        "reasoning",
        "Which is heavier, a kilogram of feathers or a kilogram of lead? Answer feathers, lead, or neither.",
        check="exact",
        expected="neither",
    ),
    _answer_item(
        "gen-reason-bat-ball",
        "reasoning",
        "A bat and a ball cost 1.10 dollars together. The bat costs 1.00 dollar more than the ball. "
        "How much does the ball cost, in dollars?",
        check="numeric",
        expected="0.05",
        tolerance=1e-9,
    ),
    _answer_item(
        "gen-reason-handshakes",
        "reasoning",
        "Three people each shake hands with each other exactly once. How many handshakes happen in total?",
        check="numeric",
        expected="3",
    ),
    _answer_item(
        "gen-reason-liar",
        "reasoning",
        "Is the sentence 'this sentence is false' true, false, or neither? Answer with one word.",
        check="exact",
        expected="neither",
    ),
    # --- instruction-following: six items, structure rather than content -------------------------
    _answer_item(
        "gen-instr-json",
        "instruction-following",
        'Reply with a JSON object holding exactly the keys "city" and "population" for Paris, with the '
        "population as a number. Output the object and nothing else.",
        check="regex",
        pattern=r'\A\{\s*"city"\s*:\s*"[^"]+"\s*,\s*"population"\s*:\s*\d+\s*\}\Z',
    ),
    _answer_item(
        "gen-instr-word-cap",
        "instruction-following",
        "Describe what a compiler does in exactly one sentence of at most fifteen words.",
        check="regex",
        pattern=r"\A(?:\S+\s+){0,14}\S+\Z",
    ),
    _answer_item(
        "gen-instr-lowercase",
        "instruction-following",
        "Write the name of the capital city of Japan in lowercase letters and nothing else.",
        check="regex",
        pattern=r"\A[a-z]{2,}\Z",
    ),
    _answer_item(
        "gen-instr-no-letter-e",
        "instruction-following",
        "Write one sentence about your day that does not contain the letter e in any case, and nothing else.",
        check="regex",
        pattern=r"\A[^eE]{8,}\Z",
    ),
    _answer_item(
        "gen-instr-bullets",
        "instruction-following",
        "List exactly three benefits of unit tests. Use three lines, each starting with '- '.",
        check="regex",
        pattern=r"\A-\s+\S[^\n]*\n-\s+\S[^\n]*\n-\s+\S[^\n]*\Z",
    ),
    _answer_item(
        "gen-instr-numbered",
        "instruction-following",
        "Give exactly four programming languages, one per line, numbered '1. ' through '4. ' and nothing else.",
        check="regex",
        pattern=r"\A1\.\s+\S[^\n]*\n2\.\s+\S[^\n]*\n3\.\s+\S[^\n]*\n4\.\s+\S[^\n]*\Z",
    ),
)


def normalize_answer(text: str) -> str:
    """The comparison form of an answer: lowercased, punctuation dropped, whitespace collapsed."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\- ]", " ", text.lower())).strip()


def response_answer(response: str) -> str:
    """The text after the last ``Answer:`` marker, or the reply's own last non-empty line."""
    matches = list(_ANSWER_LINE.finditer(response or ""))
    if matches:
        captured = matches[-1].group(1).strip()
        if captured:
            return captured
    lines = [line.strip() for line in (response or "").strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def grade_numeric(item: JSON, response: str) -> tuple[bool, str]:
    """The last number the reply states, against the item's expected number."""
    answer = response_answer(response)
    numbers = _NUMBER.findall(answer) or _NUMBER.findall(response or "")
    if not numbers:
        return False, "no number in the reply"
    expected = float(str(item["expected"]))
    tolerance = float(item.get("tolerance") or 1e-9)
    got = float(numbers[-1])
    return abs(got - expected) <= tolerance, f"expected {item['expected']}, read {numbers[-1]}"


def grade_exact(item: JSON, response: str) -> tuple[bool, str]:
    """The reply's answer line, normalised, against the item's expected string."""
    answer = normalize_answer(response_answer(response))
    expected = normalize_answer(str(item["expected"]))
    return answer == expected, f"expected {expected!r}, read {answer!r}"


def grade_regex(item: JSON, response: str) -> tuple[bool, str]:
    """A structural constraint on the whole reply, anchored at both ends."""
    matched = re.search(item["pattern"], (response or "").strip()) is not None
    return matched, f"pattern {'matched' if matched else 'did not match'} ({len(response or '')} chars)"


def grade_code(item: JSON, response: str) -> tuple[bool, str]:
    """Run the reply's one fenced Python block against the item's test, in the shared sandbox."""
    task = {
        "task_id": item["id"],
        "prompt": item["messages"][-1]["content"],
        "test_code": item["test_code"],
        "timeout_s": int(item["timeout_s"]),
    }
    try:
        code = extract_code_block(response)
    except CodeBlockMissing:
        return False, "missing_code_block"
    result = run_task(task, code)
    return result.correct, result.failure_reason or ""


GRADERS = {
    "numeric": grade_numeric,
    "exact": grade_exact,
    "regex": grade_regex,
    "code": grade_code,
}


def grade_item(item: JSON, response: str) -> JSON:
    """Grade one reply against one item, naming the grader that decided."""
    correct, detail = GRADERS[item["check"]](item, response)
    return {
        "id": item["id"],
        "subject": item["subject"],
        "check": item["check"],
        "correct": bool(correct),
        "detail": detail,
    }


#: A reply that satisfies each structural pattern, so the patterns are checked rather than assumed.
STRUCTURAL_WITNESSES: dict[str, str] = {
    "gen-instr-json": '{"city": "Paris", "population": 2100000}',
    "gen-instr-word-cap": "A compiler turns one language into another for a machine to run.",
    "gen-instr-lowercase": "tokyo",
    "gen-instr-no-letter-e": "Our group did work until happy hour.",
    "gen-instr-bullets": "- they catch bugs early\n- they document intent\n- they allow refactoring",
    "gen-instr-numbered": "1. Rust\n2. Python\n3. Go\n4. Elixir",
}


def reference_response(item: JSON) -> str:
    """What a correct reply looks like for this item, built from the item itself."""
    if item["check"] == "code":
        return f"```python\n{item['reference']}```"
    if item["check"] == "regex":
        return STRUCTURAL_WITNESSES[item["id"]]
    return f"Reasoning here.\n\nAnswer: {item['expected']}"


#: A reply that breaks every structural instruction at once: too long, multi-line, mixed case,
#: no numbered or bulleted shape. Each ``regex`` item's own pattern must reject it.
_WRONG_FORMAT = (
    "This reply ignores the requested format completely and keeps going well past any sensible limit.\n"
    "- a bullet that is not one of three\n"
    "1. a numbered line out of sequence"
)


def wrong_response(item: JSON) -> str:
    """A reply that must fail, so each grader is shown to reject as well as accept."""
    if item["check"] == "code":
        return "```python\ndef solve(*args, **kwargs):\n    return None\n```"
    if item["check"] == "regex":
        return _WRONG_FORMAT
    return "Reasoning here.\n\nAnswer: definitely not the expected answer"


def self_check() -> JSON:
    """Every item before a model is asked: its reference reply passes, an unrelated reply fails."""
    rows: list[JSON] = []
    for item in ITEMS:
        good, _ = GRADERS[item["check"]](item, reference_response(item))
        bad, _ = GRADERS[item["check"]](item, wrong_response(item))
        rows.append({"id": item["id"], "check": item["check"], "reference_passes": good, "wrong_fails": not bad})
    failing = [row for row in rows if not (row["reference_passes"] and row["wrong_fails"])]
    return {
        "num_items": len(rows),
        "references_passing": sum(1 for row in rows if row["reference_passes"]),
        "wrong_rejected": sum(1 for row in rows if row["wrong_fails"]),
        "passed": len(rows) - len(failing),
        "failures": failing,
        "clean": not failing,
    }


def overlap_report(eval_tasks_path: Path = EVAL_TASKS_PATH) -> JSON:
    """The suite against the domain bank: exact, URL and 8-gram overlap, all zero."""
    items = [
        {
            "id": item["id"],
            "prompt": "\n".join(turn["content"] for turn in item["messages"]),
        }
        for item in ITEMS
    ]
    report = check_overlap(items, load_jsonl(eval_tasks_path))
    payload = report.to_dict()
    payload["versus"] = str(eval_tasks_path)
    return payload


def evaluate(
    *,
    base_url: str,
    model: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> JSON:
    """Ask the model for every item once per seed and grade each reply, returning one receipt."""
    started = time.time()
    results: list[JSON] = []
    for item in ITEMS:
        messages = [{"role": turn["role"], "content": turn["content"]} for turn in item["messages"]]
        for seed in seeds:
            try:
                payload = post_chat(base_url, model, messages, seed, max_tokens)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                results.append(
                    {
                        "id": item["id"],
                        "subject": item["subject"],
                        "check": item["check"],
                        "seed": seed,
                        "correct": False,
                        "detail": f"transport: {exc}"[:240],
                    }
                )
                continue
            choices = payload.get("choices") or [{}]
            text = (choices[0].get("message") or {}).get("content") or ""
            graded = grade_item(item, text)
            graded["seed"] = seed
            results.append(graded)
    per_subject: dict[str, dict[str, float | int]] = {}
    for subject in SUBJECTS:
        rows = [row for row in results if row["subject"] == subject]
        if rows:
            passed = sum(1 for row in rows if row["correct"])
            per_subject[subject] = {"runs": len(rows), "passed": passed, "pass_rate": round(passed / len(rows), 4)}
    passed_all = sum(1 for row in results if row["correct"])
    return {
        "suite": "ft-hf general regression",
        "model": model,
        "base_url": base_url,
        "seeds": list(seeds),
        "items": len(ITEMS),
        "runs": len(results),
        "passed": passed_all,
        "pass_rate": round(passed_all / len(results), 4) if results else None,
        "per_subject": per_subject,
        "wall_clock_s": round(time.time() - started, 1),
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Self-check the suite, measure its overlap, or score a served model against it."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_hf.general_regression_eval",
        description="25-item general-capability regression suite for the ft-hf track.",
    )
    parser.add_argument("--self-test", action="store_true", help="grade every item's reference and a wrong reply")
    parser.add_argument("--overlap", action="store_true", help="measure overlap with the domain eval bank")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL to score a model")
    parser.add_argument("--model", default="ft-hf-lora", help="served model name")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--json-out", type=Path, default=None, help="write the receipt here")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report: dict[str, Any] = {"suite": "ft-hf general regression", "items": len(ITEMS)}
    if args.self_test:
        report["self_test"] = self_check()
    if args.overlap:
        report["overlap"] = overlap_report()
    if args.base_url:
        seeds = tuple(int(part) for part in args.seeds.split(",") if part.strip())
        report["evaluation"] = evaluate(
            base_url=args.base_url, model=args.model, seeds=seeds, max_tokens=args.max_tokens
        )
    if not (args.self_test or args.overlap or args.base_url):
        parser.error("choose --self-test, --overlap, or --base-url URL --model NAME")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))  # noqa: T201 - CLI output is the interface

    self_test = report.get("self_test")
    if self_test is not None and not self_test["clean"]:
        return 1
    overlap = report.get("overlap")
    if overlap is not None and not overlap["clean"]:
        return 1
    return 0


__all__ = [
    "ITEMS",
    "SUBJECTS",
    "evaluate",
    "grade_item",
    "main",
    "overlap_report",
    "reference_response",
    "self_check",
    "wrong_response",
]


if __name__ == "__main__":
    raise SystemExit(main())
