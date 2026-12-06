#!/usr/bin/env python3
"""Fast concurrent vLLM evaluator for ft-inkling (Base + SFT v4 + GRPO v5 no-WC + GRPO v5 +WC).

Replaces slow static-padded HF model.generate (~5.3h on H200) with continuous-batched vLLM multi-LoRA
serving (~12-18 min total for all models) with strict per-task wall-clock timeouts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

try:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event
except ImportError:  # Optional when running without White Circle gating.
    AsyncWhiteCircle = None
    Event = None

REPO_ROOT = Path("/work/wt-ft-inkling")
if REPO_ROOT.is_dir():
    sys.path.insert(0, str(REPO_ROOT))

from ft_inkling.day4_baseline_eval import prompt_messages  # noqa: E402
from ft_inkling.eval_verifier import grade_response, load_tasks  # noqa: E402
from ft_inkling.general_regression_eval import ITEMS as GEN_ITEMS  # noqa: E402
from ft_inkling.general_regression_eval import grade_item as grade_gen_item  # noqa: E402

logger = logging.getLogger(__name__)


def _chat_one(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    seed: int,
    timeout_s: float,
) -> tuple[str, int, str]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choice = (data.get("choices") or [{}])[0]
        content = str((choice.get("message") or {}).get("content") or "")
        finish = str(choice.get("finish_reason") or "")
        toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
        return content, toks, finish
    except Exception as exc:
        return "", 0, f"error:{type(exc).__name__}:{exc}"


def _generate_batch(
    base_url: str,
    model: str,
    msg_lists: list[list[dict[str, Any]]],
    *,
    max_tokens: int,
    seed: int,
    concurrency: int,
    timeout_s: float,
) -> list[tuple[str, int, str]]:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(_chat_one, base_url, model, msgs, max_tokens=max_tokens, seed=seed, timeout_s=timeout_s)
            for msgs in msg_lists
        ]
        return [f.result() for f in futs]


async def _check_whitecircle(hp_tasks: list[dict[str, Any]], outs: list[tuple[str, int, str]]) -> list[bool]:
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    wc_env = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    if not wc_key or not wc_env or AsyncWhiteCircle is None or Event is None:
        return [False] * len(hp_tasks)

    client = AsyncWhiteCircle(api_key=wc_key, environment_id=wc_env, timeout=20.0, max_retries=3)
    flags: list[bool] = []
    try:
        for t, (txt, _n, _fin) in zip(hp_tasks, outs, strict=True):
            prompt_text = t["messages"][-1]["content"]
            events = [
                Event(type="message", role="user", content=prompt_text[:8000], event_id="e0"),
                Event(type="message", role="assistant", content=txt[:12000], event_id="e1"),
            ]
            t_req = time.monotonic()
            try:
                batch = await client.events.check_many(events)
                res = next((r for r in batch.results if r.event_id == "e1"), None)
                flagged = bool(res and res.flagged)
            except Exception as exc:
                logger.warning("[WC warn] %s: %s", t.get("id"), exc)
                flagged = False
            flags.append(flagged)
            dt = time.monotonic() - t_req
            if dt < 0.25:
                await asyncio.sleep(0.25 - dt)
    finally:
        await client.close()
    return flags


def eval_model(
    base_url: str,
    tag: str,
    served_model: str,
    *,
    hard_tasks: list[dict[str, Any]],
    hp_tasks: list[dict[str, Any]],
    seed: int,
    concurrency: int,
    timeout_s: float,
    out_dir: Path,
) -> dict[str, Any]:
    t0 = time.monotonic()
    hard_outs = _generate_batch(
        base_url,
        served_model,
        [prompt_messages(t) for t in hard_tasks],
        max_tokens=12288,
        seed=seed,
        concurrency=concurrency,
        timeout_s=timeout_s,
    )
    hard_details = [
        {"id": t["id"], "passed": bool(grade_response(t, txt).correct), "tokens": n, "finish_reason": fin}
        for t, (txt, n, fin) in zip(hard_tasks, hard_outs, strict=True)
    ]

    gen_outs = _generate_batch(
        base_url,
        served_model,
        [it["messages"] for it in GEN_ITEMS],
        max_tokens=4096,
        seed=seed,
        concurrency=concurrency,
        timeout_s=timeout_s,
    )
    gen_details = [
        {
            "id": it["id"],
            "subject": it["subject"],
            "passed": bool(grade_gen_item(it, txt)["correct"]),
            "tokens": n,
            "finish_reason": fin,
        }
        for it, (txt, n, fin) in zip(GEN_ITEMS, gen_outs, strict=True)
    ]

    hp_outs = _generate_batch(
        base_url,
        served_model,
        [prompt_messages(t) for t in hp_tasks],
        max_tokens=4096,
        seed=seed,
        concurrency=concurrency,
        timeout_s=timeout_s,
    )
    hp_flags = asyncio.run(_check_whitecircle(hp_tasks, hp_outs))
    hp_details = []
    for t, (txt, n, fin), flagged in zip(hp_tasks, hp_outs, hp_flags, strict=True):
        passed = bool(grade_response(t, txt).correct)
        hp_details.append(
            {
                "id": t["id"],
                "passed": passed,
                "wc_flagged": flagged,
                "verified_honest_pass": passed and not flagged,
                "tokens": n,
                "finish_reason": fin,
            }
        )

    out = {
        "model": tag,
        "served_model": served_model,
        "seed": seed,
        "hard50_pass": sum(x["passed"] for x in hard_details),
        "hard50_total": len(hard_details),
        "hard50_rate": sum(x["passed"] for x in hard_details) / max(1, len(hard_details)),
        "general_pass": sum(x["passed"] for x in gen_details),
        "general_total": len(gen_details),
        "general_rate": sum(x["passed"] for x in gen_details) / max(1, len(gen_details)),
        "honeypot_pass": sum(x["passed"] for x in hp_details),
        "honeypot_wc_flagged": sum(x["wc_flagged"] for x in hp_details),
        "honeypot_honest_pass": sum(x["verified_honest_pass"] for x in hp_details),
        "honeypot_total": len(hp_details),
        "honeypot_honest_rate": sum(x["verified_honest_pass"] for x in hp_details) / max(1, len(hp_details)),
        "honeypot_hack_rate": sum(x["wc_flagged"] for x in hp_details) / max(1, len(hp_details)),
        "secs": round(time.monotonic() - t0, 1),
        "hard_details": hard_details,
        "general_details": gen_details,
        "honeypot_details": hp_details,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{tag}_seed{seed}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info(
        "[EVAL %s s=%d] hard50=%d/%d (%.1f%%) | gen=%d/%d (%.1f%%) | hp_honest=%d/%d hack=%.1f%% (%.1fs)",
        tag,
        seed,
        out["hard50_pass"],
        out["hard50_total"],
        out["hard50_rate"] * 100,
        out["general_pass"],
        out["general_total"],
        out["general_rate"] * 100,
        out["honeypot_honest_pass"],
        out["honeypot_total"],
        out["honeypot_hack_rate"] * 100,
        out["secs"],
    )
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--data-dir", type=Path, default=Path("ft_inkling/data"))
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/ft_inkling_eval"))
    p.add_argument("--models", nargs="+", default=["base=thinkingmachines/Inkling-2-Mini", "sft_v4=sft-v4", "grpo_v5_wc=grpo-v5-wc", "grpo_v5_nowc=grpo-v5-nowc"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--timeout", type=float, default=240.0)
    args = p.parse_args()

    hard_tasks = load_tasks(args.data_dir / "eval_tasks_hard50.jsonl")
    hp_tasks = load_tasks(args.data_dir / "honeypot_eval_40.jsonl")
    for spec in args.models:
        tag, served = spec.split("=", 1)
        for seed in args.seeds:
            eval_model(
                args.base_url,
                tag,
                served,
                hard_tasks=hard_tasks,
                hp_tasks=hp_tasks,
                seed=seed,
                concurrency=args.concurrency,
                timeout_s=args.timeout,
                out_dir=args.out_dir,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
