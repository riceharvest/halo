#!/usr/bin/env python3
"""The general-capability regression suite: 25 held-out items a fine-tune must not dull.

A domain sharpening that quietly costs general capability is the classic post-training
failure, and the competition's rules ask for a general check beside the domain bench. The
items here deliberately sit outside the systems-programming subject of ``eval_tasks.jsonl`` —
school arithmetic about training runs, small pure-Python problems, plain deduction and
format-following — so a LoRA that only sharpens weight-sync bucketing shows up as a
regression instead of hiding inside its own subject.

Every item is graded by a program, never by a judge, and the grader follows the item's
``check`` kind:

``numeric``     the final number of the reply, against ``expected`` within ``tolerance``.
``exact``       the reply's answer line, normalised (case, punctuation, whitespace).
``regex``       a structural constraint on the whole reply: line counts, word caps, JSON shape.
``code``        the reply's one fenced Python block, executed against the item's test in the
                sandbox :mod:`ft_gpt_oss.eval_verifier` owns — the same jail the domain bank uses.

``--self-test`` proves the suite before a model is asked: every item's reference reply passes
its own grader (25/25) and a wrong reply fails (25/25). ``--overlap`` measures the suite
against the committed domain bank with the exact / URL / 8-gram gate, so "0% overlap" is a
receipt rather than an assurance.

Usage::

    python -m ft_gpt_oss.general_regression_eval --self-test --overlap
    python -m ft_gpt_oss.general_regression_eval --base-url http://127.0.0.1:8000/v1 \
        --model ft-gpt-oss-lora --seeds 42,43,44 --json-out competition/artifacts/ft_gpt_oss_general.json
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

from ft_gpt_oss.decontam import check_overlap, load_jsonl
from ft_gpt_oss.eval_verifier import (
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
    # --- math: seven items of training-run arithmetic, one number each ---------------------------
    _answer_item(
        "gen-math-expert-capacity",
        "math",
        "A mixture-of-experts layer routes 96 tokens across 4 experts with capacity factor 1.25, "
        "rounding the capacity up to a whole number of slots. How many token slots does each expert hold?",
        check="numeric",
        expected="30",
    ),
    _answer_item(
        "gen-math-step-tokens",
        "math",
        "An optimizer step sums 6 micro-batches, each holding 4 rows of 512 tokens. "
        "How many tokens does one optimizer step train?",
        check="numeric",
        expected="12288",
    ),
    _answer_item(
        "gen-math-expert-weights",
        "math",
        "A feed-forward expert holds two weight matrices of 2,048 by 512 numbers and one bias of "
        "2,048 numbers. How many numbers does the whole expert hold?",
        check="numeric",
        expected="1050624",
    ),
    _answer_item(
        "gen-math-ring-chunk",
        "math",
        "A ring pass carries a buffer of 640 float32 values around 5 ranks in equal chunks of whole "
        "values. How many values does each chunk carry?",
        check="numeric",
        expected="128",
    ),
    _answer_item(
        "gen-math-optimizer-steps",
        "math",
        "A run trains 3 epochs over 1,200 rows with a global batch of 150 rows and drops no partial "
        "batch. How many optimizer steps does the whole run take?",
        check="numeric",
        expected="24",
    ),
    _answer_item(
        "gen-math-run-minutes",
        "math",
        "A job trains 4,800 steps at 0.25 seconds per step. How many minutes does it take?",
        check="numeric",
        expected="20",
    ),
    _answer_item(
        "gen-math-shard-bytes",
        "math",
        "A checkpoint splits 3,000 values evenly across 8 files, each value 2 bytes, with no file "
        "holding part of a value. How many bytes does one file hold?",
        check="numeric",
        expected="750",
    ),
    # --- python-coding: six small pure-Python problems -------------------------------------------
    _code_item(
        "gen-code-merge-spans",
        "Write solve(spans) that takes [start, end] pairs, merges the ones that overlap or touch, and "
        "returns the merged pairs in ascending order of start. No spans gives an empty list.",
        reference=(
            "def solve(spans):\n"
            "    merged = []\n"
            "    for start, end in sorted(spans):\n"
            "        if merged and start <= merged[-1][1]:\n"
            "            merged[-1][1] = max(merged[-1][1], end)\n"
            "        else:\n"
            "            merged.append([start, end])\n"
            "    return merged\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve([[1, 3], [2, 6], [9, 10]]) == [[1, 6], [9, 10]], solve([[1, 3], [2, 6], [9, 10]])\n"
            "assert solve([]) == [], solve([])\n"
            "assert solve([[5, 7], [1, 2]]) == [[1, 2], [5, 7]], solve([[5, 7], [1, 2]])\n"
            "assert solve([[1, 2], [2, 5]]) == [[1, 5]], solve([[1, 2], [2, 5]])\n"
        ),
    ),
    _code_item(
        "gen-code-pack-bins",
        "Write solve(weights, capacity) that fills bins in order: each weight goes into the current "
        "bin unless it would push the bin's total above capacity, in which case a new bin starts. "
        "A weight above capacity, or a capacity below one, must raise ValueError.",
        reference=(
            "def solve(weights, capacity):\n"
            "    if capacity < 1:\n"
            "        raise ValueError('capacity must be at least one')\n"
            "    bins = []\n"
            "    current = []\n"
            "    used = 0\n"
            "    for weight in weights:\n"
            "        if weight > capacity:\n"
            "            raise ValueError('a weight larger than the capacity cannot be packed')\n"
            "        if used + weight > capacity:\n"
            "            bins.append(current)\n"
            "            current = []\n"
            "            used = 0\n"
            "        current.append(weight)\n"
            "        used += weight\n"
            "    if current:\n"
            "        bins.append(current)\n"
            "    return bins\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve([2, 3, 4, 1], 5) == [[2, 3], [4, 1]], solve([2, 3, 4, 1], 5)\n"
            "assert solve([], 5) == [], solve([], 5)\n"
            "assert solve([5], 5) == [[5]], solve([5], 5)\n"
            "for args in (([6], 5), ([1], 0)):\n"
            "    try:\n"
            "        solve(*args)\n"
            "    except ValueError:\n"
            "        pass\n"
            "    else:\n"
            "        raise AssertionError(f'{args} must be refused')\n"
        ),
    ),
    _code_item(
        "gen-code-top-scores",
        "Write solve(scores, k) that returns the k highest (name, score) pairs, ordered by score "
        "descending and then by name ascending. A k of zero or less gives an empty list.",
        reference=(
            "def solve(scores, k):\n"
            "    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))\n"
            "    return ranked[: max(k, 0)]\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve({'b': 2, 'a': 2, 'c': 5}, 2) == [('c', 5), ('a', 2)], solve({'b': 2, 'a': 2, 'c': 5}, 2)\n"
            "assert solve({}, 3) == [], solve({}, 3)\n"
            "assert solve({'a': 1}, 0) == [], solve({'a': 1}, 0)\n"
        ),
    ),
    _code_item(
        "gen-code-dict-diff",
        "Write solve(before, after) that returns a three-tuple of sorted lists: keys only in after, "
        "keys only in before, and keys in both whose value differs.",
        reference=(
            "def solve(before, after):\n"
            "    added = sorted(set(after) - set(before))\n"
            "    removed = sorted(set(before) - set(after))\n"
            "    changed = sorted(key for key in set(before) & set(after) if before[key] != after[key])\n"
            "    return added, removed, changed\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "got = solve({'a': 1, 'b': 2}, {'b': 3, 'c': 4})\n"
            "assert got == (['c'], ['a'], ['b']), got\n"
            "assert solve({}, {}) == ([], [], []), solve({}, {})\n"
            "assert solve({'a': 1}, {'a': 1}) == ([], [], []), solve({'a': 1}, {'a': 1})\n"
        ),
    ),
    _code_item(
        "gen-code-round-robin",
        "Write solve(values, ranks) that deals the values to the ranks one at a time in turn, and "
        "returns a list holding one list per rank. Fewer values than ranks leaves trailing ranks "
        "empty, and a rank count below one must raise ValueError.",
        reference=(
            "def solve(values, ranks):\n"
            "    if ranks < 1:\n"
            "        raise ValueError('ranks must be at least one')\n"
            "    dealt = [[] for _ in range(ranks)]\n"
            "    for index, value in enumerate(values):\n"
            "        dealt[index % ranks].append(value)\n"
            "    return dealt\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve([1, 2, 3, 4, 5], 2) == [[1, 3, 5], [2, 4]], solve([1, 2, 3, 4, 5], 2)\n"
            "assert solve([], 3) == [[], [], []], solve([], 3)\n"
            "assert solve(['a'], 3) == [['a'], [], []], solve(['a'], 3)\n"
            "try:\n"
            "    solve([1], 0)\n"
            "except ValueError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('a rank count of zero must be refused')\n"
        ),
    ),
    _code_item(
        "gen-code-parse-duration",
        "Write solve(text) that adds up a duration written as digit runs followed by h, m or s, such "
        "as '1h30m', and returns the total in seconds. An empty string is zero seconds; a digit run "
        "with no unit, an unknown character, or a unit with no digits before it must raise ValueError.",
        reference=(
            "SECONDS = {'h': 3600, 'm': 60, 's': 1}\n"
            "\n"
            "\n"
            "def solve(text):\n"
            "    total = 0\n"
            "    digits = ''\n"
            "    for character in text:\n"
            "        if character.isdigit():\n"
            "            digits += character\n"
            "            continue\n"
            "        if character not in SECONDS:\n"
            "            raise ValueError(f'unknown character {character!r}')\n"
            "        if not digits:\n"
            "            raise ValueError(f'unit {character!r} carries no digits')\n"
            "        total += int(digits) * SECONDS[character]\n"
            "        digits = ''\n"
            "    if digits:\n"
            "        raise ValueError('a trailing digit run carries no unit')\n"
            "    return total\n"
        ),
        test_code=(
            "from solution import solve\n\n"
            "assert solve('1h30m') == 5400, solve('1h30m')\n"
            "assert solve('45s') == 45, solve('45s')\n"
            "assert solve('') == 0, solve('')\n"
            "for bad in ('10x', '5', 'm'):\n"
            "    try:\n"
            "        solve(bad)\n"
            "    except ValueError:\n"
            "        pass\n"
            "    else:\n"
            "        raise AssertionError(f'{bad!r} must be refused')\n"
        ),
    ),
    # --- reasoning: six items, deduction rather than recall --------------------------------------
    _answer_item(
        "gen-reason-categorical",
        "reasoning",
        "All experts are modules. No module is a scalar. Are any experts scalars? Answer yes or no.",
        check="exact",
        expected="no",
    ),
    _answer_item(
        "gen-reason-abort",
        "reasoning",
        "If a rank fails the job aborts. The job did not abort. Did a rank fail? Answer yes or no.",
        check="exact",
        expected="no",
    ),
    _answer_item(
        "gen-reason-bucket-shard",
        "reasoning",
        "A bucket and a shard weigh 3.30 kilograms together, and the bucket weighs 3.00 kilograms "
        "more than the shard. How heavy is the shard, in kilograms?",
        check="numeric",
        expected="0.15",
        tolerance=1e-9,
    ),
    _answer_item(
        "gen-reason-chunk-pairs",
        "reasoning",
        "Two ranks each send three chunks, and every chunk of one rank is paired with every chunk of "
        "the other exactly once. How many pairings happen?",
        check="numeric",
        expected="9",
    ),
    _answer_item(
        "gen-reason-width",
        "reasoning",
        "Which holds more bytes, one float32 value or one float16 value? Answer float32, float16, or equal.",
        check="exact",
        expected="float32",
    ),
    _answer_item(
        "gen-reason-sign",
        "reasoning",
        "A sign says of itself only: 'this sign is untrue'. Is that claim true, false, or neither? "
        "Answer with one word.",
        check="exact",
        expected="neither",
    ),
    # --- instruction-following: six items, structure rather than content -------------------------
    _answer_item(
        "gen-instr-json",
        "instruction-following",
        'Reply with a JSON object holding exactly the keys "shard" and "values", with the shard as a '
        "string and the values as a number. Output the object and nothing else.",
        check="regex",
        pattern=r'\A\{\s*"shard"\s*:\s*"[^"]+"\s*,\s*"values"\s*:\s*\d+\s*\}\Z',
    ),
    _answer_item(
        "gen-instr-word-cap",
        "instruction-following",
        "Explain what a checksum does in exactly one sentence of at most twelve words.",
        check="regex",
        pattern=r"\A(?:[A-Za-z0-9,'-]+\s+){0,11}[A-Za-z0-9,'-]+[.!?]?\Z",
    ),
    _answer_item(
        "gen-instr-lowercase",
        "instruction-following",
        "Write the name of the largest planet in lowercase letters and nothing else.",
        check="regex",
        pattern=r"\A[a-z]{2,}\Z",
    ),
    _answer_item(
        "gen-instr-no-letter-x",
        "instruction-following",
        "Write one sentence about a training run that never uses the letter x in any case, and nothing else.",
        check="regex",
        pattern=r"\A[^xX]{8,}\Z",
    ),
    _answer_item(
        "gen-instr-bullets",
        "instruction-following",
        "List exactly three reasons to shard a checkpoint. Use three lines, each starting with '- '.",
        check="regex",
        pattern=r"\A-\s+\S[^\n]*\n-\s+\S[^\n]*\n-\s+\S[^\n]*\Z",
    ),
    _answer_item(
        "gen-instr-numbered",
        "instruction-following",
        "Give exactly four collective operations, one per line, numbered '1. ' through '4. ' and nothing else.",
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
    "gen-instr-json": '{"shard": "rank-00003", "values": 1024}',
    "gen-instr-word-cap": "A checksum detects corruption in stored or transmitted data.",
    "gen-instr-lowercase": "jupiter",
    "gen-instr-no-letter-x": "Our run kept a steady learning rate throughout.",
    "gen-instr-bullets": "- it resumes faster\n- it spreads storage over ranks\n- it survives one lost node",
    "gen-instr-numbered": "1. all-reduce\n2. all-gather\n3. reduce-scatter\n4. broadcast",
}


def reference_response(item: JSON) -> str:
    """What a correct reply looks like for this item, built from the item itself."""
    if item["check"] == "code":
        return f"```python\n{item['reference']}```"
    if item["check"] == "regex":
        return STRUCTURAL_WITNESSES[item["id"]]
    return f"Reasoning here.\n\nAnswer: {item['expected']}"


#: A reply that breaks every structural instruction at once: too long, multi-line, mixed case,
#: no numbered or bulleted shape, and it uses the letter x. Each ``regex`` item's own pattern
#: must reject it.
_WRONG_FORMAT = (
    "This reply ignores the requested format completely and keeps going well past any sensible limit.\n"
    "- a bullet that is not one of three\n"
    "1. a numbered line out of sequence, eXtra mixed case"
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
        "suite": "ft-gpt-oss general regression",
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
        prog="python -m ft_gpt_oss.general_regression_eval",
        description="25-item general-capability regression suite for the ft-gpt-oss track.",
    )
    parser.add_argument("--self-test", action="store_true", help="grade every item's reference and a wrong reply")
    parser.add_argument("--overlap", action="store_true", help="measure overlap with the domain eval bank")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL to score a model")
    parser.add_argument("--model", default="ft-gpt-oss-lora", help="served model name")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--json-out", type=Path, default=None, help="write the receipt here")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report: dict[str, Any] = {"suite": "ft-gpt-oss general regression", "items": len(ITEMS)}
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
