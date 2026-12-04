#!/usr/bin/env python3
"""Ask a served model for one answer per held-out task, then grade every answer by executing it.

:mod:`ft_meta.eval_verifier` grades code and never talks to a model; this module is the other half. It
renders each task's prompt behind the SFT bank's own system turn, sends it to the pinned vLLM image's
OpenAI-compatible endpoint, saves the answers as emitted, and hands each one to
:func:`ft_meta.eval_verifier.grade_response`. Every number in the report is a verifier verdict about
executed code, never a judge's opinion and never hand-written.

Three things this harness owns, and why each is here rather than in the verifier:

* **No output cap.** ``max_tokens`` is left out of the request, so vLLM decodes to the model's end of
  turn or the server's 32,768-token context, whichever comes first. A capped run measures the cap:
  night 3 cut Inkling's reasoning off before its code fence in 64% of tasks.
* **The decode settings come from the model.** ``temperature``, ``top_p`` and ``top_k`` are read from the
  served model's ``generation_config.json``; the reasoning level is the family's highest, ``high``.
* **The recipient header is detokenised away.** Muse Glimmer opens an assistant turn as
  ``<|start|>assistant to=<recipient><|message|>``, and its ``add_generation_prompt`` branch stops at
  ``<|start|>assistant``, so the model emits `` to=user`` itself and vLLM returns it inside
  ``message.content``. That marker is the role header, not content: :func:`strip_recipient_header`
  removes a leading one and nothing else. The verifier's fence requirement is untouched.

Usage:
    python -m ft_meta.eval_generate --base-url http://127.0.0.1:8000/v1 --model base \\
        --out-dir /tmp/out/eval-base
    python -m ft_meta.eval_generate --print-serve-command --lora-path /path/to/checkpoint-50
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import count
from pathlib import Path
from threading import Lock
from typing import Any

from ft_meta.eval_verifier import grade_response, load_tasks

#: The family this harness was written for, and the revision the recipes pin.
DEFAULT_MODEL = "meta-models/Muse-Glimmer-30B"
DEFAULT_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
#: The pinned engine. Never a floating tag: the graders rerun on this one.
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
#: The chat template the SFT recipes train with, served unchanged so both sides render alike.
CHAT_TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
#: The context the server is started with, and therefore the longest answer that can be decoded.
DEFAULT_CONTEXT = 32768
#: The family's highest reasoning level; the template's own fallback is the same.
DEFAULT_REASONING_EFFORT = "high"
#: Name of the adapter when the server serves one (`--lora-modules stage1=<path>`).
DEFAULT_LORA_NAME = "stage1"
#: Header the harness sends; a proxy log then shows which client asked.
USER_AGENT = "halo-ft-meta-eval-generate/1.0"

#: The SFT bank's own system turn, byte for byte: the row's text, then the fence directive the build in
#: :mod:`ft_meta.build_fenced_dataset` appends. Evaluation must see what training saw.
SYSTEM_PROMPT = (
    "You are a senior systems engineer producing training data for post-training a code model. You write "
    "production-grade Python with explicit dtypes, exact edge-case handling, and no unstated assumptions. "
    "You always emit a test that would fail on a wrong implementation.\n\n"
    "Track: ft-meta.\n\n"
    "Respond with exactly one ```python fenced code block containing the complete implementation, and "
    "nothing outside it."
)

#: A leading recipient header: ` to=user`, ` to=self`, ` to=namespace.tool`. Nothing after it is touched.
RECIPIENT_HEADER = re.compile(r"^\s*to=(?:user|self|[A-Za-z0-9_]+\.[A-Za-z0-9_]+)")

JSON = dict[str, Any]


class GenerationError(RuntimeError):
    """An answer could not be obtained. A missing answer is a broken run, never a wrong answer."""


@dataclass(frozen=True)
class DecodeSettings:
    """The sampling parameters the served model asks for in its own ``generation_config.json``."""

    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64

    @classmethod
    def from_generation_config(cls, config: JSON) -> DecodeSettings:
        """Read the three fields a chat completion accepts, keeping Halo's defaults where one is absent."""
        return cls(
            temperature=float(config.get("temperature", 1.0)),
            top_p=float(config.get("top_p", 0.95)),
            top_k=int(config.get("top_k", 64)),
        )

    @classmethod
    def from_file(cls, path: Path) -> DecodeSettings:
        return cls.from_generation_config(json.loads(path.read_text(encoding="utf-8")))

    def as_payload(self) -> JSON:
        return {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k}


@dataclass
class Answer:
    """One task's answer as emitted, the bytes before and after the header strip, and what it cost."""

    task_id: str
    content: str
    raw_len: int
    usage: JSON = field(default_factory=dict)
    finish_reason: str = ""
    error: str = ""

    @property
    def length_capped(self) -> bool:
        """True when the engine stopped at the context or a cap, so the answer is not the model's end."""
        return self.finish_reason == "length"

    @property
    def answered(self) -> bool:
        """False when the request itself failed: an empty answer the verifier grades as missing."""
        return not self.error

    def to_row(self) -> JSON:
        return {
            "task_id": self.task_id,
            "content": self.content,
            "raw_len": self.raw_len,
            "usage": self.usage,
            "finish_reason": self.finish_reason,
            "error": self.error,
        }


def strip_recipient_header(content: str) -> str:
    """Drop one leading ``to=<recipient>`` role marker; every other byte of the answer stays."""
    return RECIPIENT_HEADER.sub("", content, count=1)


def build_messages(task: JSON, system: str = SYSTEM_PROMPT) -> list[JSON]:
    """The SFT bank's system turn followed by this task's prompt, which is what training rendered."""
    prompt = str(task.get("prompt") or "")
    if not prompt.strip():
        raise GenerationError(f"task {task.get('task_id')!r} carries no prompt")
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def _post_json(url: str, payload: JSON, headers: dict[str, str], timeout: float) -> JSON:
    """POST one JSON body and decode the JSON reply; an HTTP error carries the endpoint's own message."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise GenerationError(f"endpoint error {exc.code} at {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise GenerationError(f"endpoint unreachable at {url}: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise GenerationError(f"endpoint at {url} did not answer with JSON: {exc}") from exc
    except TimeoutError as exc:
        raise GenerationError(f"endpoint at {url} timed out after {timeout}s") from exc


def answer_one(
    task: JSON,
    *,
    base_url: str,
    model: str,
    decode: DecodeSettings,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    seed: int | None = None,
    api_key: str = "",
    timeout: float = 3600.0,
    transport: Callable[[str, JSON, dict[str, str], float], JSON] = _post_json,
) -> Answer:
    """One task's chat completion: the answer with its header stripped, plus the usage the engine reported.

    ``max_tokens`` is deliberately absent: the engine decodes to the model's end of turn or the server's
    context. It is not a tunable here, because a cap turns the score into a measurement of the cap.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: JSON = {
        "model": model,
        "messages": build_messages(task),
        **decode.as_payload(),
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if seed is not None:
        payload["seed"] = seed
    reply = transport(url, payload, headers, timeout)
    choices = reply.get("choices") or []
    if not choices:
        raise GenerationError(f"no choices in the reply for task {task.get('task_id')!r}")
    choice = choices[0]
    raw = str((choice.get("message") or {}).get("content") or "")
    return Answer(
        task_id=str(task.get("task_id") or task.get("id")),
        content=strip_recipient_header(raw),
        raw_len=len(raw),
        usage={
            "prompt_tokens": int((reply.get("usage") or {}).get("prompt_tokens") or 0),
            "completion_tokens": int((reply.get("usage") or {}).get("completion_tokens") or 0),
        },
        finish_reason=str(choice.get("finish_reason") or ""),
    )


def generate_all(
    tasks: Sequence[JSON],
    *,
    base_url: str,
    model: str,
    decode: DecodeSettings,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    seed: int | None = None,
    api_key: str = "",
    timeout: float = 3600.0,
    concurrency: int = 8,
    progress: bool = False,
    sink: Path | None = None,
    transport: Callable[[str, JSON, dict[str, str], float], JSON] = _post_json,
) -> list[Answer]:
    """Every task answered, in the order the bank lists them, with answers generated concurrently.

    `progress` prints one line per finished task to stderr: a job log is the only view of a long uncapped
    decode, and an estimate of the remaining time is what keeps a run inside its budget.
    """
    counter = count(1)
    lock = Lock()
    landed: list[Answer] = []
    if sink is not None:
        sink.write_text("", encoding="utf-8")

    def record(answer: Answer) -> Answer:
        """Append one finished answer to the sink, so a killed job still holds every answer it paid for."""
        with lock:
            landed.append(answer)
            if sink is not None:
                with sink.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(answer.to_row(), ensure_ascii=False) + "\n")

    def ask(task: JSON) -> Answer:
        answer = answer_one(
            task,
            base_url=base_url,
            model=model,
            decode=decode,
            reasoning_effort=reasoning_effort,
            seed=seed,
            api_key=api_key,
            timeout=timeout,
            transport=transport,
        )
        record(answer)
        if progress:
            done = next(counter)
            tokens = int((answer.usage or {}).get("completion_tokens") or 0)
            capped = " capped" if answer.length_capped else ""
            status = f"error={answer.error}" if answer.error else f"tokens={tokens}{capped}"
            print(  # noqa: T201 - a job log is the only view of a long decode
                f"[{done}/{len(tasks)}] {answer.task_id} {status}", file=sys.stderr, flush=True
            )
        return answer

    def guarded(task: JSON) -> Answer:
        try:
            return ask(task)
        except GenerationError as exc:
            answer = Answer(
                task_id=str(task.get("task_id") or task.get("id")),
                content="",
                raw_len=0,
                finish_reason="no_answer",
                error=str(exc),
            )
            record(answer)
            if progress:
                print(  # noqa: T201 - a job log is the only view of a long decode
                    f"[{next(counter)}/{len(tasks)}] {answer.task_id} error={answer.error}",
                    file=sys.stderr,
                    flush=True,
                )
            return answer

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(guarded, tasks))


def grade_all(tasks: Sequence[JSON], answers: Sequence[Answer], *, timeout: float | None = None) -> list[JSON]:
    """Every answer graded by the unmodified verifier, in task order."""
    by_id = {str(task.get("task_id") or task.get("id")): task for task in tasks}
    graded: list[JSON] = []
    for answer in answers:
        task = by_id.get(answer.task_id)
        if task is None:
            raise GenerationError(f"answer for an unknown task id {answer.task_id!r}")
        graded.append(grade_response(task, answer.content, timeout=timeout).to_dict())
    return graded


def _percentiles(values: Sequence[int]) -> JSON:
    if not values:
        return {"min": 0, "median": 0, "max": 0}
    return {
        "min": min(values),
        "median": int(statistics.median(values)),
        "max": max(values),
    }


def summarise(answers: Sequence[Answer], graded: Sequence[JSON]) -> JSON:
    """The graded report: pass@1, the failure histogram, the token span and how much was cut off."""
    correct = sum(1 for row in graded if row["correct"])
    reasons = Counter(str(row["failure_reason"]) for row in graded if not row["correct"])
    completion = [int((answer.usage or {}).get("completion_tokens") or 0) for answer in answers]
    return {
        "tasks": len(graded),
        "passed": correct,
        "pass_at_1": round(correct / len(graded), 6) if graded else 0.0,
        "failure_reasons": dict(sorted(reasons.items())),
        "completion_tokens": _percentiles(completion),
        "length_capped": sum(1 for answer in answers if answer.length_capped),
        "empty_answers": sum(1 for answer in answers if not answer.content.strip()),
        "no_answer": sum(1 for answer in answers if not answer.answered),
        "no_answer_ids": [answer.task_id for answer in answers if not answer.answered],
        "answers_needing_header_strip": sum(1 for answer in answers if answer.raw_len != len(answer.content)),
        "rows": graded,
    }


def serve_command(
    *,
    model: str,
    revision: str,
    port: int,
    served_name: str = "base",
    lora_name: str = DEFAULT_LORA_NAME,
    lora_path: str | None = None,
    context: int = DEFAULT_CONTEXT,
    chat_template: str = CHAT_TEMPLATE,
    gpu_memory_utilization: float = 0.92,
) -> str:
    """The `vllm serve` line this harness expects, so the two cannot drift.

    The family needs its reasoning and tool parsers or the `to=self` header lands in the content; the
    chat template is the recipe's file on both sides, so base and adapter render alike.
    """
    parts = [
        "vllm serve",
        model,
        f"--revision {revision}",
        f"--port {port}",
        f"--served-model-name {served_name}",
        "--enforce-eager",
        f"--max-model-len {context}",
        f"--gpu-memory-utilization {gpu_memory_utilization}",
        "--reasoning-parser muse_glimmer",
        "--tool-call-parser muse_glimmer",
        f"--chat-template {chat_template}",
        f'--default-chat-template-kwargs \'{{"reasoning_effort": "{DEFAULT_REASONING_EFFORT}"}}\'',
    ]
    if lora_path:
        parts += ["--enable-lora", "--max-lora-rank 16", f"--lora-modules {lora_name}={lora_path}"]
    return " ".join(parts)


def write_outputs(
    out_dir: Path,
    answers: Sequence[Answer],
    tasks: Sequence[JSON],
    graded: JSON,
    manifest: JSON,
) -> tuple[Path, Path]:
    """`responses.jsonl` and `graded.json`, written before anything is published."""
    out_dir.mkdir(parents=True, exist_ok=True)
    responses_path = out_dir / "responses.jsonl"
    with responses_path.open("w", encoding="utf-8") as handle:
        for answer in answers:
            handle.write(json.dumps(answer.to_row(), ensure_ascii=False) + "\n")
    graded_path = out_dir / "graded.json"
    payload = {"manifest": manifest, "tasks": len(tasks), **graded}
    graded_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return responses_path, graded_path


def generate_config_for(model: str, revision: str, local: Path | None = None) -> DecodeSettings:
    """The model's own decode settings: from ``--generation-config``, else from the Hub at its revision."""
    if local is not None:
        return DecodeSettings.from_file(local)
    try:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - a CPU box may have no hub client
    except ImportError as exc:  # pragma: no cover - the image has it; a bare CPU box may not
        raise GenerationError("huggingface_hub is needed to read the model's generation_config.json") from exc
    path = hf_hub_download(repo_id=model, filename="generation_config.json", revision=revision)
    return DecodeSettings.from_file(Path(path))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible root")
    parser.add_argument("--model", default="base", help="the served model name to ask for")
    parser.add_argument("--tasks", type=Path, default=Path("ft_meta/eval_tasks.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("eval-out"))
    parser.add_argument("--limit", type=int, default=None, help="only the first N tasks (a smoke run)")
    parser.add_argument("--seed", type=int, default=None, help="sampling seed; pass one to make a draw repeatable")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--progress", action="store_true", help="one line per finished task, on stderr")
    parser.add_argument(
        "--partial",
        action="store_true",
        help="append each answer to responses.jsonl as it lands, so a killed run keeps what it paid for",
    )
    parser.add_argument(
        "--deadline",
        type=float,
        default=900.0,
        help="per-request wall clock, not a token cap: a draw that exceeds it is recorded as no answer",
    )
    parser.add_argument("--api-key-env", default="EVAL_API_KEY", help="read the bearer token from this variable")
    parser.add_argument("--generation-config", type=Path, default=None, help="a local generation_config.json")
    parser.add_argument("--model-id", default=DEFAULT_MODEL, help="the weights' Hub id, for the decode settings")
    parser.add_argument("--model-revision", default=DEFAULT_REVISION)
    parser.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--label", default="", help="what this run is, written into graded.json")
    parser.add_argument("--print-serve-command", action="store_true", help="print the server line and exit")
    parser.add_argument("--lora-path", default=None, help="the adapter path, for --print-serve-command")
    args = parser.parse_args(argv)

    if args.print_serve_command:
        print(  # noqa: T201 - CLI output is the interface
            serve_command(
                model=args.model_id,
                revision=args.model_revision,
                port=8000,
                served_name=args.model,
                lora_path=args.lora_path,
            )
        )
        return 0

    tasks = load_tasks(args.tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    decode = generate_config_for(args.model_id, args.model_revision, args.generation_config)
    answers = generate_all(
        tasks,
        base_url=args.base_url,
        model=args.model,
        decode=decode,
        reasoning_effort=args.reasoning_effort,
        seed=args.seed,
        api_key=os.environ.get(args.api_key_env, ""),
        timeout=args.deadline,
        concurrency=args.concurrency,
        progress=args.progress,
        sink=(args.out_dir / "responses.jsonl") if args.partial else None,
    )
    graded = grade_all(tasks, answers)
    report = summarise(answers, graded)
    manifest = {
        "label": args.label,
        "model": args.model,
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "base_url": args.base_url,
        "tasks": str(args.tasks),
        "decode": asdict(decode),
        "reasoning_effort": args.reasoning_effort,
        "seed": args.seed,
        "max_tokens": None,
        "context": DEFAULT_CONTEXT,
        "vllm_image": VLLM_IMAGE,
        "chat_template": CHAT_TEMPLATE,
        "system_prompt_sha_len": len(SYSTEM_PROMPT),
    }
    responses_path, graded_path = write_outputs(args.out_dir, answers, tasks, report, manifest)
    summary = {key: value for key, value in report.items() if key != "rows"}
    summary["responses"] = str(responses_path)
    summary["graded"] = str(graded_path)
    print(json.dumps(summary, indent=2))  # noqa: T201 - CLI output is the interface
    return 0


__all__ = [
    "CHAT_TEMPLATE",
    "DEFAULT_CONTEXT",
    "DEFAULT_MODEL",
    "DEFAULT_REASONING_EFFORT",
    "DEFAULT_REVISION",
    "SYSTEM_PROMPT",
    "VLLM_IMAGE",
    "Answer",
    "DecodeSettings",
    "GenerationError",
    "answer_one",
    "build_messages",
    "generate_all",
    "generate_config_for",
    "grade_all",
    "main",
    "serve_command",
    "strip_recipient_header",
    "summarise",
    "write_outputs",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
