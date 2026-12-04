#!/usr/bin/env python3
"""Generation harness for the `ft-gpt-oss` execution-verified bank.

:mod:`ft_gpt_oss.eval_verifier` grades an answer; this drives a model to produce one. It
serves the pinned vLLM image's engine, asks every task in the bank once per seed with no
completion cap, and hands each reply to the verifier's own ``grade_response`` unchanged, so
the only thing that varies between a base run and an adapter run is the weights.

Facts the harness holds to, each of which a model comparison dies without:

- **No ``max_tokens``.** The field is omitted, so the server answers with the room its
  ``--max-model-len`` leaves after the prompt. A cap turns a long reasoning turn into a
  truncated answer that scores zero for the harness's reasons rather than for the model's,
  and it hides the length distribution a training run is supposed to move.
- **The checkpoint's own window**, not a budget someone picked: gpt-oss-20b's
  ``max_position_embeddings`` is 131,072 (YaRN, ``original_max_position_embeddings`` 4,096), so
  that is the default here and a narrower one has to be asked for explicitly. The window the
  server reports in ``/v1/models`` must equal the one the run claims, so a silently shortened
  engine fails the run instead of being blamed on the model.
- **gpt-oss harmony parsing from the image's plugin**, not a regex here. The image serves
  gpt-oss with vLLM's harmony pipeline off, so the CoT stays in the text; the
  ``openai_gptoss`` reasoning-parser plugin registered from ``/opt/gpt_oss_reasoning_parser.py``
  splits it, and this harness reads the answer out of ``content``. A reply whose answer never
  reached the final channel is recorded as such and scores what the bank scores it.
- **Decode settings from the checkpoint's ``generation_config.json``**, with temperature
  pinned to the verifier's own contract (``0``). ``top_p``/``top_k`` default to the file's
  values; the resolved set is written into ``graded.json`` so a number is reproducible.
- **Reasoning effort at the model's highest level** (``high``), passed as the harmony
  template's ``reasoning_effort``.

Modes::

    # start the engine here, run the bank, write responses.jsonl + graded.json
    python -m ft_gpt_oss.eval_generate --serve --model unsloth/gpt-oss-20b-BF16 \\
        --out /outputs/evals/ft-gpt-oss-day4/base
    # the same against a LoRA adapter the image is told about by name
    python -m ft_gpt_oss.eval_generate --serve --lora-name stage1 \\
        --lora-path /outputs/checkpoints/.../checkpoint-14 --out /outputs/evals/.../stage1
    # score an already-running OpenAI-compatible server (and what the CPU test drives)
    python -m ft_gpt_oss.eval_generate --base-url http://127.0.0.1:8000/v1 --out /tmp/run
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from ft_gpt_oss.decontam import (
    MAX_NGRAM_OVERLAP,
    NGRAM_SIZE,
    check_overlap,
    ngram_overlap,
    ngrams,
    normalise,
    row_text,
    row_urls,
    task_text,
    task_urls,
)
from ft_gpt_oss.eval_verifier import (
    DEFAULT_SEEDS,
    SOLVER_SYSTEM,
    Receipt,
    TaskResult,
    grade_response,
    load_tasks,
)

#: The serving image the track pins; the engine inside it is the one the docs cover.
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
#: The image's gpt-oss plugins: it serves the family with vLLM's harmony pipeline off.
REASONING_PARSER_PLUGIN = "/opt/gpt_oss_reasoning_parser.py"
REASONING_PARSER = "openai_gptoss"
#: The checkpoint's own ``max_position_embeddings``: gpt-oss-20b is YaRN-extended to 131,072.
#: A narrower window binds long reasoning turns and reports the cut as the model's failure.
CONTEXT_WINDOW = 131072
#: ``reasoning_effort`` the harmony template reads; ``high`` is gpt-oss's highest level.
REASONING_EFFORT = "high"
#: The pair Halo's gpt-oss-20b recipes train, and the adapter's own ``base_model_name_or_path``.
DEFAULT_MODEL = "unsloth/gpt-oss-20b-BF16"
#: The alias the base weights are served under, whatever the checkpoint's hub id is.
SERVED_MODEL_NAME = "gpt-oss-20b"
DEFAULT_PORT = 8000
DEFAULT_TIMEOUT_S = 1800
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
#: Concurrent turns, so one long reasoning answer is not the wall clock of the whole bank.
DEFAULT_WORKERS = 8
#: What a fenced block starts with, counted straight out of the reply text rather than by the
#: verifier: whether a model emits code at all is a fact about the reply, not about the grade.
CODE_FENCE = "```"


def serve_command(
    model: str = DEFAULT_MODEL,
    *,
    port: int = DEFAULT_PORT,
    context_window: int = CONTEXT_WINDOW,
    lora_name: str | None = None,
    lora_path: str | None = None,
    max_lora_rank: int = 16,
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    chat_template: str | None = None,
    reasoning_parser_plugin: str = REASONING_PARSER_PLUGIN,
) -> list[str]:
    """The argv that serves ``model`` (and optionally one adapter) from the pinned image.

    The reasoning-parser plugin is not optional: without it the server cannot separate an
    answer from its chain of thought, and every reply would be graded as the whole turn.
    """
    if bool(lora_name) != bool(lora_path):
        raise ValueError("an adapter needs both --lora-name and --lora-path, or neither")
    argv = [
        "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--max-model-len",
        str(context_window),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--reasoning-parser-plugin",
        reasoning_parser_plugin,
        "--reasoning-parser",
        REASONING_PARSER,
    ]
    if chat_template:
        argv += ["--chat-template", chat_template]
    if lora_name and lora_path:
        argv += [
            "--enable-lora",
            "--max-lora-rank",
            str(max_lora_rank),
            "--lora-modules",
            f"{lora_name}={lora_path}",
        ]
    return argv


def load_generation_config(model: str, *, revision: str | None = None) -> dict[str, Any]:
    """The checkpoint's ``generation_config.json``, from a local path or the Hub.

    Missing is an error rather than a quiet default: the file is where gpt-oss's stop
    markers and decode settings live, so a run that could not read it did not run the
    settings it claims to.
    """
    local = Path(model) / "generation_config.json"
    if local.is_file():
        return json.loads(local.read_text(encoding="utf-8"))
    path = hf_hub_download(model, "generation_config.json", revision=revision)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_sampling(
    generation_config: dict[str, Any] | None,
    *,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """The decode settings a request carries: the caller's, then the checkpoint's.

    ``temperature`` is the verifier's own contract (greedy), so it is never taken from the
    file; a checkpoint shipping ``temperature: 1.0`` would otherwise make a pass@1 a sample.
    """
    config = generation_config or {}
    return {
        "temperature": float(temperature),
        "top_p": float(top_p if top_p is not None else config.get("top_p", 1.0)),
        "top_k": int(top_k if top_k is not None else config.get("top_k", -1)),
        "source": "generation_config.json" if config else "defaults",
    }


def messages_for(task: dict[str, Any]) -> list[dict[str, str]]:
    """The two turns a task is asked under, matching the verifier's endpoint mode."""
    return [
        {"role": "system", "content": SOLVER_SYSTEM},
        {"role": "user", "content": str(task["prompt"])},
    ]


def load_subset(path: Path | str, *, key: str | None = None) -> tuple[str, list[str]]:
    """The ``(key, task ids)`` of a subset file, under ``key`` or its own ``selected_key``.

    The subset is a record fixed before a run: which tasks a score covers, and the rule that
    chose them. Reading the ids from one file keeps the choice out of the command line, where
    a different list could be passed with the same label.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    chosen = key or payload.get("selected_key")
    ids = payload.get(chosen) if chosen else None
    if not ids:
        raise ValueError(f"{path} holds no id list under {chosen!r}")
    return str(chosen), [str(item) for item in ids]


def select_tasks(tasks: Sequence[dict[str, Any]], ids: Sequence[str]) -> list[dict[str, Any]]:
    """The bank rows ``ids`` names, in the order the ids are given.

    An id the bank does not hold stops the run here, rather than shrinking a denominator and
    reporting a pass@1 over whatever happened to match.
    """
    by_id = {str(task["task_id"]): task for task in tasks}
    missing = [task_id for task_id in ids if task_id not in by_id]
    if missing:
        raise ValueError(f"the subset names tasks the bank does not hold: {missing}")
    return [by_id[task_id] for task_id in ids]


def chat_body(
    model: str,
    messages: list[dict[str, str]],
    *,
    sampling: dict[str, Any],
    seed: int,
    reasoning_effort: str = REASONING_EFFORT,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """One chat-completions body. ``max_tokens`` is omitted unless the caller pins it."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if sampling.get("top_k") not in (None, -1):
        body["top_k"] = sampling["top_k"]
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return body


def post_chat(base_url: str, body: dict[str, Any], *, timeout_s: float = 1800) -> dict[str, Any]:
    """POST ``body`` to ``{base_url}/chat/completions`` and return the parsed reply."""
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310 - operator's own endpoint
        return json.loads(response.read().decode())


def get_models(base_url: str, *, timeout_s: float = 30) -> dict[str, Any]:
    """``GET {base_url}/models``, for the readiness and window checks."""
    request = urllib.request.Request(base_url.rstrip("/") + "/models", method="GET")
    with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310 - operator's own endpoint
        return json.loads(response.read().decode())


def read_reply(payload: dict[str, Any]) -> dict[str, Any]:
    """The answer, the CoT and the stop reason out of one completion.

    ``content`` is what the reasoning parser left once it split the analysis channel out, so
    an empty ``content`` beside a non-empty ``reasoning_content`` is a reply that never
    reached its final channel — recorded, not repaired.
    """
    choices = payload.get("choices") or [{}]
    choice = choices[0] or {}
    message = choice.get("message") or {}
    usage = payload.get("usage") or {}
    content = message.get("content")
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return {
        "content": content if isinstance(content, str) else "",
        "reasoning": reasoning if isinstance(reasoning, str) else "",
        "finish_reason": choice.get("finish_reason") or "",
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def wait_until_ready(
    base_url: str,
    *,
    model: str = SERVED_MODEL_NAME,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    poll_s: float = 2.0,
    require_models: Sequence[str] = (),
) -> dict[str, Any]:
    """Poll ``/models`` until the served names appear, and return the entry that matches.

    A named adapter that the server does not list is an adapter-name mismatch, so the run
    stops here rather than scoring fifty tasks against the base weights.
    """
    started = time.time()
    last: Exception | None = None
    while time.time() - started < timeout_s:
        try:
            listed = get_models(base_url).get("data") or []
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(poll_s)
            continue
        names = {str(entry.get("id")) for entry in listed}
        missing = [name for name in (model, *require_models) if name not in names]
        if missing:
            last = RuntimeError(f"server lists {sorted(names)}, missing {missing}")
            time.sleep(poll_s)
            continue
        for entry in listed:
            if str(entry.get("id")) == model:
                return entry
        return {"id": model}
    raise TimeoutError(f"server at {base_url} not ready after {timeout_s:.0f}s: {last}")


@dataclass
class Server:
    """A launched engine: the process, its log, and the base URL it answers on."""

    process: subprocess.Popen[bytes]
    base_url: str
    log_path: Path
    argv: list[str]

    def stop(self) -> int:
        """Terminate the engine and wait for it, returning its exit status."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=60)
        return int(self.process.returncode or 0)


def start_server(
    argv: Sequence[str],
    *,
    base_url: str,
    log_path: Path,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    require_models: Sequence[str] = (),
) -> Server:
    """Run ``argv`` in the background, wait for its endpoint, and hand back the handle."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("wb")
    process = subprocess.Popen(list(argv), stdout=handle, stderr=subprocess.STDOUT)
    try:
        wait_until_ready(base_url, timeout_s=timeout_s, require_models=require_models)
    except Exception:
        process.terminate()
        raise
    return Server(process=process, base_url=base_url, log_path=log_path, argv=list(argv))


def run_bank(
    tasks: Sequence[dict[str, Any]],
    client: Callable[[dict[str, Any], int], dict[str, Any]],
    *,
    model: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    label: str = "",
    timeout_s: float | None = None,
    workers: int = DEFAULT_WORKERS,
    max_total_tokens: int | None = None,
    budget: dict[str, Any] | None = None,
    on_row: Callable[[dict[str, Any], TaskResult], None] | None = None,
) -> tuple[list[dict[str, Any]], Receipt]:
    """Ask ``client`` for every task once per seed and grade each reply with the verifier.

    Requests run concurrently because a client is a server batching them anyway, and one
    turn at a time would put a long reasoning answer's wall clock on every task in turn.
    ``map`` keeps the rows in bank order, so two runs of the same replies write the same file.

    ``max_total_tokens`` is the spend stop: a reply with no completion cap can run to the
    window, so a task is only started while the completion tokens already spent are under the
    budget. It is checked before a request, so the turns already in flight (at most
    ``workers``) still finish and are paid for; ``budget`` is filled with what was spent and
    which tasks the stop skipped, and a skipped task is absent from the receipts rather than
    graded as a failure it did not have.

    ``on_row`` sees each graded reply the moment it lands. A reply that runs to the window
    takes half an hour, so a run can end with the platform killing it; what has already
    finished is worth keeping, and the caller writes it out.
    """
    receipt = Receipt(
        track="ft-gpt-oss",
        mode="generated",
        model=label or model,
        seeds=tuple(seeds),
        started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    started = time.time()
    pairs = [(index, task, seed) for index, task in enumerate(tasks) for seed in seeds]
    spent = {"tokens": 0}
    skipped: list[str] = []
    lock = threading.Lock()

    def _one(pair: tuple[int, dict[str, Any], int]) -> tuple[dict[str, Any], TaskResult] | None:
        _, task, seed = pair
        with lock:
            if max_total_tokens is not None and spent["tokens"] >= max_total_tokens:
                skipped.append(str(task["task_id"]))
                return None
        began = time.time()
        row: dict[str, Any] = {
            "task_id": str(task["task_id"]),
            "seed": seed,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(began)),
        }
        try:
            payload = client(task, seed)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            row.update({"response": "", "reasoning": "", "finish_reason": "transport_error", "error": str(exc)})
            return row, TaskResult(
                task_id=str(task["task_id"]),
                seed=seed,
                correct=False,
                failure_reason="harness_error",
                detail=f"transport: {exc}",
            )
        reply = read_reply(payload)
        graded = grade_response(task, reply["content"], timeout=timeout_s)
        graded.seed = seed
        graded.prompt_tokens = reply["prompt_tokens"]
        graded.completion_tokens = reply["completion_tokens"]
        row.update(
            {
                "response": reply["content"],
                "reasoning": reply["reasoning"],
                "finish_reason": reply["finish_reason"],
                "prompt_tokens": reply["prompt_tokens"],
                "completion_tokens": reply["completion_tokens"],
                "reasoning_chars": len(reply["reasoning"]),
                "answer_channel": "final" if reply["content"].strip() else "missing",
                "duration_s": round(time.time() - began, 3),
                "passed": graded.correct,
                "failure_reason": graded.failure_reason,
            }
        )
        with lock:
            spent["tokens"] += reply["completion_tokens"]
        if on_row is not None:
            on_row(row, graded)
        return row, graded

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(pairs) or 1))) as pool:
        outcomes = [outcome for outcome in pool.map(_one, pairs) if outcome is not None]
    replies = [row for row, _ in outcomes]
    receipt.results = [result for _, result in outcomes]
    receipt.wall_clock_s = round(time.time() - started, 1)
    if budget is not None:
        budget.update(
            {
                "max_total_tokens": max_total_tokens,
                "completion_tokens_spent": spent["tokens"],
                "stopped_early": bool(skipped),
                "skipped_tasks": sorted(skipped),
            }
        )
    return replies, receipt


def overlapping_task_ids(
    train_rows: Sequence[dict[str, Any]],
    tasks: Sequence[dict[str, Any]],
    *,
    ngram_size: int = NGRAM_SIZE,
) -> set[str]:
    """Every task a training row reaches, by the gate's own three tests.

    A task is flagged when a row's normalised text equals its prompt or title, when the two
    cite the same URL, or when they share any ``ngram_size`` run of tokens. Called only to
    report the decontaminated number; the gate itself is :func:`ft_gpt_oss.decontam.check_overlap`.
    """
    row_texts = {normalise(row_text(row)) for row in train_rows if normalise(row_text(row))}
    row_url_set: set[str] = set()
    row_grams: set[tuple[str, ...]] = set()
    for row in train_rows:
        row_url_set |= row_urls(row)
        row_grams |= ngrams(row_text(row), ngram_size)
    flagged: set[str] = set()
    for task in tasks:
        fields = {normalise(str(task.get(key) or "")) for key in ("prompt", "title")} - {""}
        if fields & row_texts:
            flagged.add(str(task["task_id"]))
            continue
        if task_urls(task) & row_url_set:
            flagged.add(str(task["task_id"]))
            continue
        if ngram_overlap(task_text(task), row_grams, ngram_size) > MAX_NGRAM_OVERLAP:
            flagged.add(str(task["task_id"]))
    return flagged


def summarise(
    receipt: Receipt,
    replies: Sequence[dict[str, Any]],
    *,
    meta: dict[str, Any],
    tasks: Sequence[dict[str, Any]],
    train_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The graded receipt: pass@1, the reason histogram, token spread and the overlap gate."""
    summary = receipt.summary()
    # Every reply the server produced counts, including one that never reached its final
    # channel: a run that spent 30k tokens thinking and answered nothing did spend them.
    tokens = [
        int(row.get("completion_tokens") or 0)
        for row in replies
        if row.get("finish_reason") not in (None, "", "transport_error")
    ]
    reasons = Counter(row.get("failure_reason") or "passed" for row in replies)
    length_capped = sum(1 for row in replies if row.get("finish_reason") == "length")
    # Whether a model writes code at all, read off the reply text rather than the grade: a
    # window-bound run and a model that never answers look the same in a reason histogram, and
    # they look nothing alike here.
    fenced = {
        "replies": len(replies),
        "in_answer": sum(1 for row in replies if CODE_FENCE in str(row.get("response") or "")),
        "in_any_channel": sum(
            1 for row in replies if CODE_FENCE in (str(row.get("response") or "") + str(row.get("reasoning") or ""))
        ),
    }
    payload: dict[str, Any] = {
        "meta": meta,
        "summary": summary,
        "pass_at_1": summary["pass_at_1"],
        "reason_histogram": dict(sorted(reasons.items())),
        "completion_tokens": {
            "count": len(tokens),
            "min": min(tokens) if tokens else None,
            "median": statistics.median(tokens) if tokens else None,
            "max": max(tokens) if tokens else None,
            "total": sum(tokens),
        },
        "length_capped": length_capped,
        "fenced_block": fenced,
        "answered_in_final_channel": sum(1 for row in replies if row.get("answer_channel") == "final"),
        "decontamination": None,
        "results": [result.to_dict() for result in receipt.results],
    }
    if train_rows is not None:
        report = check_overlap(train_rows, tasks)
        # The decontaminated score drops every task a training row touches, since a shared
        # prompt measures memorisation; it equals pass@1 while the gate is clean.
        excluded = overlapping_task_ids(train_rows, tasks)
        kept = [row for row in replies if row["task_id"] not in excluded]
        payload["decontamination"] = {
            "train_rows": report.rows,
            **{key: value for key, value in report.to_dict().items() if key != "rows"},
            "excluded_tasks": sorted(excluded),
            "pass_at_1_on_remaining": round(sum(1 for row in kept if row.get("passed")) / len(kept), 4)
            if kept
            else None,
            "is_the_honest_number": report.clean,
        }
        payload["pass_at_1_decontaminated"] = payload["decontamination"]["pass_at_1_on_remaining"]
    return payload


def regrade(
    responses: Sequence[dict[str, Any]],
    *,
    tasks: Sequence[dict[str, Any]],
    meta: dict[str, Any],
    train_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Grade stored replies again, so a change to the summary costs no GPU minute.

    The replies are the record — they are what the server produced, byte for byte — and the
    grade is a pure function of them and the bank. That is why re-aggregating an existing run
    is a re-grade of the same file rather than a new number.
    """
    by_id = {str(task["task_id"]): task for task in tasks}
    unknown = sorted({str(row["task_id"]) for row in responses} - set(by_id))
    if unknown:
        raise ValueError(f"responses name tasks the bank does not hold: {unknown}")
    receipt = Receipt(
        track="ft-gpt-oss",
        mode="regraded",
        model=str(meta.get("served_model") or ""),
        seeds=tuple(sorted({int(row.get("seed") or 0) for row in responses})),
        started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    replies: list[dict[str, Any]] = []
    started = time.time()
    for row in responses:
        task = by_id[str(row["task_id"])]
        graded = grade_response(task, str(row.get("response") or ""))
        graded.seed = int(row.get("seed") or 0)
        graded.prompt_tokens = int(row.get("prompt_tokens") or 0)
        graded.completion_tokens = int(row.get("completion_tokens") or 0)
        replies.append({**row, "passed": graded.correct, "failure_reason": graded.failure_reason})
        receipt.results.append(graded)
    receipt.wall_clock_s = round(time.time() - started, 1)
    return summarise(receipt, replies, meta=meta, tasks=tasks, train_rows=train_rows)


def stream_row(out_dir: Path, row: dict[str, Any]) -> None:
    """Append one graded reply to ``responses.jsonl`` as it lands, not at the end of the run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "responses.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def write_outputs(
    out_dir: Path,
    replies: Sequence[dict[str, Any]],
    graded: dict[str, Any],
) -> tuple[Path, Path]:
    """Write ``responses.jsonl`` and ``graded.json`` under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    responses = out_dir / "responses.jsonl"
    responses.write_text("".join(json.dumps(row) + "\n" for row in replies), encoding="utf-8")
    payload = out_dir / "graded.json"
    payload.write_text(json.dumps(graded, indent=2) + "\n", encoding="utf-8")
    return responses, payload


def check_window(entry: dict[str, Any], *, context_window: int) -> None:
    """Fail loud when the server window is not the one this run reports."""
    observed = entry.get("max_model_len")
    if observed is not None and int(observed) != context_window:
        raise RuntimeError(f"server window is {observed}, the run reports {context_window}")


def main(argv: Sequence[str] | None = None) -> int:
    """Serve, generate, grade, and write the two artefacts."""
    parser = argparse.ArgumentParser(prog="python -m ft_gpt_oss.eval_generate", description=__doc__.splitlines()[0])
    parser.add_argument("--serve", action="store_true", help="launch the engine here instead of using --base-url")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (with /v1)")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="checkpoint to serve, and to read generation_config.json from"
    )
    parser.add_argument("--revision", default=None, help="revision of --model on the Hub")
    parser.add_argument(
        "--generation-config-from",
        default=None,
        help="checkpoint whose generation_config.json the decode comes from (default: --model; needed "
        "when --base-url makes --model a served name rather than a checkpoint)",
    )
    parser.add_argument("--lora-name", default=None, help="served adapter name")
    parser.add_argument("--lora-path", default=None, help="local adapter directory")
    parser.add_argument("--max-lora-rank", type=int, default=16, help="the adapter's r")
    parser.add_argument("--chat-template", default=None, help="override the served chat template")
    parser.add_argument("--context-window", type=int, default=CONTEXT_WINDOW)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--gpu-memory-utilization", type=float, default=DEFAULT_GPU_MEMORY_UTILIZATION)
    parser.add_argument("--reasoning-effort", default=REASONING_EFFORT)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None, help="off by default; a cap is not a result")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--limit", type=int, default=None, help="first N tasks only, for a smoke run")
    parser.add_argument("--tasks", type=Path, default=None)
    parser.add_argument("--subset", type=Path, default=None, help="subset file; its ids are the tasks the run covers")
    parser.add_argument(
        "--subset-key", default=None, help="which id list in --subset (default: the file's selected_key)"
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="stop starting tasks once this many completion tokens are spent (the turns in flight still finish)",
    )
    parser.add_argument("--train-rows", type=Path, default=None, help="training JSONL, for the overlap gate")
    parser.add_argument("--out", type=Path, required=True, help="directory for responses.jsonl and graded.json")
    parser.add_argument("--label", default="", help="name written into graded.json (base, stage1, ...)")
    parser.add_argument("--regrade", type=Path, default=None, help="grade stored responses.jsonl again, no GPU")
    parser.add_argument(
        "--previous",
        type=Path,
        default=None,
        help="a graded.json, or a run's meta.json, whose meta the re-grade reuses",
    )
    parser.add_argument("--server-log", type=Path, default=None)
    parser.add_argument("--server-timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--timeout", type=float, default=None, help="per-task grading budget, seconds")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="concurrent turns")
    parser.add_argument("--dry-run", action="store_true", help="print the server argv and the first body, then stop")
    parser.add_argument("--no-generation-config", action="store_true", help="use built-in decode defaults")
    args = parser.parse_args(list(argv) if argv is not None else None)

    tasks = load_tasks(args.tasks) if args.tasks else load_tasks()
    subset_key = None
    if args.subset is not None:
        subset_key, ids = load_subset(args.subset, key=args.subset_key)
        tasks = select_tasks(tasks, ids)
    tasks = tasks[: args.limit] if args.limit else tasks
    seeds = tuple(int(part) for part in args.seeds.split(",") if part.strip())
    config_source = args.generation_config_from or args.model
    generation_config = (
        {} if args.no_generation_config else load_generation_config(config_source, revision=args.revision)
    )
    sampling = resolve_sampling(generation_config, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)
    served = args.lora_name or SERVED_MODEL_NAME
    base_url = args.base_url or f"http://127.0.0.1:{args.port}/v1"

    if args.regrade is not None:
        responses = [
            json.loads(line) for line in args.regrade.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        previous = json.loads(args.previous.read_text(encoding="utf-8")) if args.previous else {}
        meta = dict(previous.get("meta") or previous)
        meta.update(
            {"regraded_from": str(args.regrade), "regraded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        )
        rows = None
        if args.train_rows is not None:
            rows = [
                json.loads(line) for line in args.train_rows.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
        payload = regrade(responses, tasks=tasks, meta=meta, train_rows=rows)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "graded.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(  # noqa: T201 - CLI output is the interface
            json.dumps(
                {
                    "pass_at_1": payload["pass_at_1"],
                    "pass_at_1_decontaminated": payload.get("pass_at_1_decontaminated"),
                    "reason_histogram": payload["reason_histogram"],
                    "completion_tokens": payload["completion_tokens"],
                    "length_capped": payload["length_capped"],
                    "graded": str(args.out / "graded.json"),
                },
                indent=2,
            )
        )
        return 0

    if args.dry_run:
        if args.serve:
            print(  # noqa: T201 - CLI output is the interface
                json.dumps(
                    serve_command(
                        args.model,
                        port=args.port,
                        context_window=args.context_window,
                        lora_name=args.lora_name,
                        lora_path=args.lora_path,
                        max_lora_rank=args.max_lora_rank,
                        gpu_memory_utilization=args.gpu_memory_utilization,
                        chat_template=args.chat_template,
                    )
                )
            )
        print(  # noqa: T201 - CLI output is the interface
            json.dumps(
                chat_body(
                    served,
                    messages_for(tasks[0]),
                    sampling=sampling,
                    seed=seeds[0],
                    reasoning_effort=args.reasoning_effort,
                    max_tokens=args.max_tokens,
                ),
                indent=2,
            )
        )
        return 0
    if not args.serve and not args.base_url:
        parser.error("one of --serve or --base-url is required")

    server: Server | None = None
    entry: dict[str, Any] = {}
    budget: dict[str, Any] = {}
    if args.serve:
        server = start_server(
            serve_command(
                args.model,
                port=args.port,
                context_window=args.context_window,
                lora_name=args.lora_name,
                lora_path=args.lora_path,
                max_lora_rank=args.max_lora_rank,
                gpu_memory_utilization=args.gpu_memory_utilization,
                chat_template=args.chat_template,
            ),
            base_url=base_url,
            log_path=args.server_log or (args.out / "server.log"),
            timeout_s=args.server_timeout_s,
            require_models=tuple(name for name in (args.lora_name,) if name),
        )
    try:
        entry = get_models(base_url).get("data") or [{}]
        entry = next((item for item in entry if item.get("id") == SERVED_MODEL_NAME), entry[0] if entry else {})
        check_window(entry, context_window=args.context_window)
    except Exception:
        if server is not None:
            server.stop()
        raise
    print(  # noqa: T201 - CLI output is the interface
        json.dumps({"serving": served, "window": entry.get("max_model_len"), "decode": sampling}),
        flush=True,
    )

    train_rows = None
    if args.train_rows is not None:
        train_rows = [
            json.loads(line) for line in args.train_rows.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    meta = {
        "track": "ft-gpt-oss",
        "label": args.label or served,
        "image": VLLM_IMAGE,
        "base_model": args.model,
        "revision": args.revision,
        "adapter": args.lora_path,
        "adapter_name": args.lora_name,
        "served_model": served,
        "base_url": base_url,
        "chat_template": args.chat_template or "the checkpoint's own",
        "context_window": args.context_window,
        "model_window_reported": entry.get("max_model_len"),
        "reasoning_effort": args.reasoning_effort,
        "reasoning_parser": f"{REASONING_PARSER} ({REASONING_PARSER_PLUGIN})",
        "decode": sampling,
        "generation_config": generation_config,
        "generation_config_from": config_source,
        "max_tokens": args.max_tokens,
        "seeds": list(seeds),
        "tasks": len(tasks),
        "subset": str(args.subset) if args.subset is not None else None,
        "subset_key": subset_key,
        "budget": budget,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": sys.platform,
    }
    # The receipt is written before the first reply, so a run the platform kills still says
    # what it was: its rows are in responses.jsonl and its conditions are here.
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    replies, receipt = run_bank(
        tasks,
        lambda task, seed: post_chat(
            base_url,
            chat_body(
                served,
                messages_for(task),
                sampling=sampling,
                seed=seed,
                reasoning_effort=args.reasoning_effort,
                max_tokens=args.max_tokens,
            ),
            timeout_s=args.server_timeout_s,
        ),
        model=served,
        seeds=seeds,
        label=args.label,
        timeout_s=args.timeout,
        workers=args.workers,
        max_total_tokens=args.max_total_tokens,
        budget=budget,
        on_row=lambda row, _result: stream_row(args.out, row),
    )
    if server is not None:
        print(f"server exit {server.stop()}")  # noqa: T201 - CLI output is the interface
    graded = summarise(receipt, replies, meta=meta, tasks=tasks, train_rows=train_rows)
    responses_path, graded_path = write_outputs(args.out, replies, graded)
    print(  # noqa: T201 - CLI output is the interface
        json.dumps(
            {
                "pass_at_1": graded["pass_at_1"],
                "pass_at_1_decontaminated": graded.get("pass_at_1_decontaminated"),
                "reason_histogram": graded["reason_histogram"],
                "completion_tokens": graded["completion_tokens"],
                "length_capped": graded["length_capped"],
                "fenced_block": graded["fenced_block"],
                "answered_in_final_channel": graded["answered_in_final_channel"],
                "responses": str(responses_path),
                "graded": str(graded_path),
            },
            indent=2,
        )
    )
    return 0 if graded["summary"]["runs"] else 1


__all__ = [
    "CODE_FENCE",
    "CONTEXT_WINDOW",
    "DEFAULT_MODEL",
    "REASONING_EFFORT",
    "VLLM_IMAGE",
    "Server",
    "chat_body",
    "check_window",
    "load_generation_config",
    "load_subset",
    "main",
    "messages_for",
    "read_reply",
    "regrade",
    "resolve_sampling",
    "run_bank",
    "serve_command",
    "start_server",
    "stream_row",
    "summarise",
    "wait_until_ready",
    "write_outputs",
]


if __name__ == "__main__":
    raise SystemExit(main())
