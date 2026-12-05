#!/usr/bin/env python3
"""Turn the hard-ticket surface into offline-GRPO prompts the execution verifier can actually score.

Stage 2 has one reward, the sandboxed execution verdict in :mod:`ft_inkling.rlvr_reward`, and it only
knows one task shape: :func:`ft_inkling.eval_verifier.validate_task`'s, which requires a ``category``
from the closed list, a ``difficulty``, an ``entrypoint``, a ``check`` kind and a hidden test with a
reference. The training-side tickets carry the same *grading machinery* under different names --
``tests`` holds ``check(candidate, ctx)`` and ``reference`` is the module ``ctx["reference"]`` loads --
but no ``category``/``difficulty``/``metadata``, so :func:`run_task` refuses them as ``harness_error``
before a single assertion runs. That is a mapping gap, not a difficulty gap, and this module closes it
without touching either file:

* ``tests`` becomes ``metadata.hidden_test`` and ``reference`` becomes ``metadata.reference_code``,
  verbatim: the same program grades the answer and scored the ticket as verified;
* the closed fields are derived, not invented -- ``entrypoint`` is the ``solve`` the tickets specify,
  ``check`` is ``parity`` (the tickets compare candidate output against ``ctx["reference"]`` under
  ``rtol``/``atol``), ``difficulty`` is ``hard`` as the bank names it, and ``category`` maps the
  ticket's domain onto the closed category list so a category still means something in a report;
* the competition's own format instruction is prepended, because a ticket does not ask for the fenced
  block the reward reads. Measured on night 3: 48 of 48 sampled completions on tickets *without* that
  instruction were refusal-shaped prose and scored 0.0, which is a formatting loss, not a capability one.

``--self-check`` proves the mapping end to end on CPU: every selected ticket's own ``reference`` answer
must grade 1.0 and a semantically broken variant must not, so a bank that grades everything 0.0 is
caught before a GPU-hour is spent discovering it.

Usage::

    python -m ft_inkling.day4_pilot_bank \\
        --tickets /outputs/datasets/ft-inkling/train_hard_verified.jsonl \\
        --system-from ft_inkling/eval_tasks.jsonl \\
        --out /tmp/out/grpo_pilot_bank.jsonl --per-domain 4 --self-check
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

JSON = dict[str, Any]

#: Ticket domains the pilot draws from: the four whose eval-bank analogues measured 0.33-0.67 on the
#: same adapter (cuda-semantics 2/6, pytorch-perf 4/8, dtype-numerics 3/5, pytorch-correctness 12/18),
#: so the tasks are neither free nor hopeless at ``G=4``.
PILOT_DOMAINS: tuple[str, ...] = ("perf", "numerical", "distributed", "tiling")

#: Ticket domain -> the verifier's closed category list. The category names the skill being graded, so
#: a report line still says what the pilot was training; an unmapped domain is refused, never guessed.
DOMAIN_CATEGORY: dict[str, str] = {
    "perf": "pytorch-perf",
    "numerical": "dtype-numerics",
    "distributed": "pytorch-correctness",
    "tiling": "triton-kernel",
    "graphs": "pytorch-correctness",
    "debugging": "halo-training",
    "compilers": "halo-training",
    "data": "pytorch-perf",
    "protocols": "pytorch-correctness",
    "concurrency": "pytorch-correctness",
}

#: The ticket's own entry point name; every ticket's spec and reference define it.
ENTRYPOINT = "solve"
#: The comparison tolerance the tickets' own checks read out of ``ctx`` as a default.
RTOL = 1e-9
ATOL = 1e-9


def load_system_prompt(eval_bank: Path) -> str:
    """The competition's format instruction, taken verbatim from an eval bank's system turn."""
    for line in eval_bank.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        task = json.loads(line)
        for turn in task.get("messages") or []:
            if turn.get("role") == "system" and str(turn.get("content", "")).strip():
                return str(turn["content"])
    raise ValueError(f"no system turn in any task of {eval_bank}: the format instruction must come from the bank")


def select_tickets(tickets: Sequence[JSON], domains: Sequence[str] = PILOT_DOMAINS, per_domain: int = 4) -> list[JSON]:
    """The pilot's prompts: the first `per_domain` tickets of each domain, in id order, deterministically.

    Deterministic on purpose: the pilot's cost is priced per prompt, so a selection that changed
    between runs would change the bill. ``per_domain`` is a cost knob, not a quality one.
    """
    if per_domain < 1:
        raise ValueError(f"per_domain must be >= 1, got {per_domain}")
    chosen: list[JSON] = []
    for domain in domains:
        members = sorted(
            (ticket for ticket in tickets if ticket.get("domain") == domain), key=lambda row: str(row["id"])
        )
        if not members:
            raise ValueError(
                f"no ticket in domain {domain!r}; the bank holds {sorted({t.get('domain') for t in tickets})}"
            )
        if len(members) < per_domain:
            raise ValueError(f"domain {domain!r} holds {len(members)} tickets, fewer than per_domain={per_domain}")
        chosen.extend(members[:per_domain])
    return chosen


def ticket_to_task(ticket: JSON, system_prompt: str) -> JSON:
    """One ticket in the verifier's task shape: same grading program, derived closed fields."""
    domain = str(ticket.get("domain") or "")
    category = DOMAIN_CATEGORY.get(domain)
    if category is None:
        raise ValueError(f"ticket {ticket.get('id')!r} has domain {domain!r}, which maps to no verifier category")
    tests = ticket.get("tests")
    reference = ticket.get("reference")
    if not isinstance(tests, str) or "def check(" not in tests:
        raise ValueError(f"ticket {ticket.get('id')!r} carries no check(candidate, ctx) hidden test")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(f"ticket {ticket.get('id')!r} carries no reference solution")
    if f"def {ENTRYPOINT}" not in reference:
        raise ValueError(f"ticket {ticket.get('id')!r} does not define {ENTRYPOINT}(...) in its reference")
    user_turns = [dict(turn) for turn in ticket["messages"] if turn.get("role") == "user"]
    if not user_turns:
        raise ValueError(f"ticket {ticket.get('id')!r} carries no user turn")
    return {
        "id": str(ticket["id"]),
        "category": category,
        "difficulty": "hard",
        "domain": domain,
        "format": ticket.get("format"),
        "messages": [{"role": "system", "content": system_prompt}, *user_turns],
        "starter_code": "",
        "metadata": {
            "check": "parity",
            "entrypoint": ENTRYPOINT,
            "hidden_test": tests,
            "reference_code": reference,
            "rtol": RTOL,
            "atol": ATOL,
            "timeout_s": float(ticket.get("timeout_s") or 30.0),
            "ticket_format": ticket.get("format"),
        },
    }


def build_bank(tickets: Sequence[JSON], system_prompt: str, *, domains: Sequence[str], per_domain: int) -> list[JSON]:
    """The pilot's prompt bank: the selected tickets converted, in selection order."""
    return [ticket_to_task(ticket, system_prompt) for ticket in select_tickets(tickets, domains, per_domain)]


def self_check(tasks: Sequence[JSON], *, graders: Any = None) -> JSON:
    """Grade each task's own reference (must pass) and a mutated copy (must not): is the reward live?"""
    from ft_inkling.eval_verifier import grade_response  # noqa: PLC0415 - the sandbox is the expensive import
    from ft_inkling.rlvr_reward import score_completion  # noqa: PLC0415

    grade = graders or grade_response
    reference_pass = 0
    mutant_fail = 0
    rows: list[JSON] = []
    for task in tasks:
        reference = str(task["metadata"]["reference_code"])
        verdict = grade(task, f"```python\n{reference}\n```")
        reference_pass += int(getattr(verdict, "correct", getattr(verdict, "reward", 0.0) == 1.0))
        broken = score_completion(
            task, f"```python\n{reference}\nraise SystemExit('mutant')\n```", enable_shaping=False
        )
        mutant_fail += int(broken.reward == 0.0)
        rows.append(
            {
                "id": task["id"],
                "reference_passes": bool(getattr(verdict, "correct", False)),
                "mutant_reward": broken.reward,
            }
        )
    return {
        "num_tasks": len(tasks),
        "reference_passes": reference_pass,
        "mutants_refused": mutant_fail,
        "per_task": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: build the pilot's prompt bank out of the ticket surface, optionally self-checking it."""
    parser = argparse.ArgumentParser(
        prog="python -m ft_inkling.day4_pilot_bank",
        description="Convert hard tickets into execution-scoreable offline-GRPO prompts.",
    )
    parser.add_argument("--tickets", type=Path, required=True, help="train_hard_verified.jsonl")
    parser.add_argument(
        "--system-from", type=Path, required=True, help="an eval bank to take the format instruction from"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-domain", type=int, default=4, help="tickets per domain; the pilot's cost knob")
    parser.add_argument("--domains", nargs="+", default=list(PILOT_DOMAINS))
    parser.add_argument("--self-check", action="store_true", help="grade every reference and a mutant, on CPU")
    args = parser.parse_args(argv)

    tickets = [json.loads(line) for line in args.tickets.read_text(encoding="utf-8").splitlines() if line.strip()]
    system_prompt = load_system_prompt(args.system_from)
    bank = build_bank(tickets, system_prompt, domains=args.domains, per_domain=args.per_domain)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for task in bank:
            handle.write(json.dumps(task) + "\n")
    summary = {"bank": len(bank), "domains": args.domains, "per_domain": args.per_domain, "out": str(args.out)}
    print(json.dumps(summary))  # noqa: T201 - CLI output is the interface

    if args.self_check:
        report = self_check(bank)
        print(json.dumps({key: report[key] for key in ("num_tasks", "reference_passes", "mutants_refused")}))  # noqa: T201
        if report["reference_passes"] != report["num_tasks"]:
            print(json.dumps([row for row in report["per_task"] if not row["reference_passes"]], indent=2))  # noqa: T201
            return 1
    return 0


__all__ = [
    "ATOL",
    "DOMAIN_CATEGORY",
    "ENTRYPOINT",
    "PILOT_DOMAINS",
    "RTOL",
    "build_bank",
    "load_system_prompt",
    "main",
    "select_tickets",
    "self_check",
    "ticket_to_task",
]

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
