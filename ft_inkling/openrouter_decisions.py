#!/usr/bin/env python3
"""The OpenRouter Decisions API as the pipeline's gatekeeper, and the cheapest-first teacher ladder.

Two jobs, and neither of them generates a training row:

1. **Decide** with a System-1 decision model through ``POST /api/alpha/decisions``
   (:data:`DECISIONS_URL`). :data:`DECISION_MODEL_FREE` is ``perplexity/pplx-decider-v1.3:free`` at $0.00 per
   Mtok, and the paid decision models in :data:`DECISION_MODELS` are there for a decision that needs more
   reasoning. Two questions are asked: :func:`filter_doc` keeps a Firecrawl-scraped document only when it
   carries concrete kernel or systems detail, so a teacher never spends tokens on navigation chrome, and
   :func:`route_teacher` names the cheapest teacher tier that can solve one task.
2. **Probe the teacher ladder** cheapest-first (:data:`TEACHER_LADDER`), measuring ``$/verified-pass@1`` on a
   small sample before any bulk generation (:func:`probe_ladder`). The rung the probe selects is the teacher the
   bulk run uses; a rung that costs more per verified pass is not bought.

Prices come from OpenRouter's public model list (:func:`fetch_prices`) or from the caller. A rung whose price
is unknown reports tokens and passes with no dollar figure, rather than a guessed one.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
API_KEY_VARIABLE = "OPENROUTER_API_KEY"
HTTP_REFERER = "https://github.com/riceharvest/halo"
X_TITLE = "Halo Competition ft-inkling"
DEFAULT_TIMEOUT = 120

#: $0.00 per Mtok, so filtering and routing cost nothing.
DECISION_MODEL_FREE = "perplexity/pplx-decider-v1.3:free"
#: Paid decision models, for a decision the free one cannot make; the rung of the ladder is what pays for
#: generation, never these.
DECISION_MODELS: tuple[str, ...] = (
    DECISION_MODEL_FREE,
    "microsoft/microsoft-decision-1.1",
    "typesafe/jev-1.14",
)

#: The tiers the router answers, and the order they escalate in.
TASK_TIERS: tuple[str, ...] = ("standard", "hard", "frontier")


class DecisionError(RuntimeError):
    """A decisions request failed, or answered in a shape this module cannot read."""


class DecisionFormatError(DecisionError):
    """The payload carries no answer for a question the caller asked."""


@dataclass(frozen=True)
class LadderRung:
    """One teacher on the ladder: the model id, the tier it serves and what it is for."""

    model: str
    tier: str
    role: str


#: Cheapest first, and the only teachers a bulk generation may run on.
TEACHER_LADDER: tuple[LadderRung, ...] = (
    LadderRung("deepseek/deepseek-v4.1-flash-1017", "standard", "cheapest"),
    LadderRung("anthropic/claude-haiku-5.5", "hard", "mid"),
    LadderRung("google/gemini-4-neon", "frontier", "frontier"),
)


@dataclass(frozen=True)
class ModelPrice:
    """A model's price in US dollars per million tokens, prompt and completion."""

    prompt: float
    completion: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """The dollars one call of these token counts costs."""
        return (prompt_tokens * self.prompt + completion_tokens * self.completion) / 1_000_000


#: The free decision model costs nothing; its ``:free`` suffix is the same statement.
FREE_MODEL_PRICE = ModelPrice(0.0, 0.0)


def _api_key(api_key: str | None = None) -> str:
    """The key from the argument, else the environment; a missing key names the variable."""
    resolved = (api_key or os.environ.get(API_KEY_VARIABLE, "")).strip()
    if not resolved:
        raise DecisionError(f"no OpenRouter key: set {API_KEY_VARIABLE}")
    return resolved


def _headers(key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": HTTP_REFERER,
        "X-Title": X_TITLE,
        "User-Agent": "halo-ft-inkling/1.1",
    }


def _post_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
    """One ``POST`` returning the decoded body; a non-200 status raises with the body's head."""
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise DecisionError(f"OpenRouter answered {exc.code} at {url}: {detail}") from exc


def decide(
    state: str,
    questions: dict[str, Any],
    *,
    model: str = DECISION_MODEL_FREE,
    api_key: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    post: Callable[[str, dict[str, Any], dict[str, str], int], dict[str, Any]] = _post_json,
) -> dict[str, Any]:
    """Ask ``questions`` about ``state`` through ``POST /api/alpha/decisions`` and return the raw payload."""
    body = {"model": model, "state": state, "questions": questions}
    return post(DECISIONS_URL, body, _headers(_api_key(api_key)), timeout)


def _answers(payload: dict[str, Any]) -> dict[str, Any]:
    """The per-question answers of a decisions payload, flattened to ``{question: answer}``.

    The API answers one entry per question id under ``answers``, each typed: a ``noul`` question returns its
    probability of *true* under ``noul``, a ``score`` question a fractional ``score``, and a ``choice`` question
    the chosen ``choice``. ``answer``, ``value`` and ``label`` are accepted too, so an older spelling parses. A
    shape holding none of them raises, rather than reading as an empty decision.
    """
    entries = payload.get("answers") or payload.get("decisions") or payload.get("results")
    if isinstance(entries, list):
        keyed: dict[str, Any] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            name = entry.get("question_id") or entry.get("id") or entry.get("question")
            if isinstance(name, str):
                keyed[name] = entry
        entries = keyed
    if not isinstance(entries, dict):
        raise DecisionFormatError(f"the payload carries no per-question answers: keys {sorted(payload)}")
    answers: dict[str, Any] = {}
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            answers[name] = entry
            continue
        for spelling in ("noul", "score", "choice", "answer", "value", "label", "output"):
            if spelling in entry:
                answers[name] = entry[spelling]
                break
        else:
            raise DecisionFormatError(f"the answer for question {name!r} carries no noul/score/choice/answer: {entry}")
    return answers


def answer_of(payload: dict[str, Any], question: str) -> Any:
    """The answer to one question, or :class:`DecisionFormatError` naming the ids the payload did carry."""
    answers = _answers(payload)
    if question not in answers:
        raise DecisionFormatError(f"the payload answers {sorted(answers)}, not {question!r}")
    return answers[question]


def _as_bool(answer: Any) -> bool:
    """A yes/no decision: a bool, a probability of *true* at the half-way mark, or the word itself."""
    if isinstance(answer, bool):
        return answer
    if isinstance(answer, int | float):
        probability = float(answer)
        if not 0.0 <= probability <= 1.0:
            raise DecisionFormatError(f"expected a probability, got {answer!r}")
        return probability >= 0.5
    text = str(answer).strip().lower()
    if text in {"true", "yes", "1", "keep", "kept"}:
        return True
    if text in {"false", "no", "0", "drop", "dropped", "discard"}:
        return False
    raise DecisionFormatError(f"expected a yes/no answer, got {answer!r}")


def _as_score(answer: Any) -> int:
    """A 0-based level, from a fractional score, an index, or a level's name.

    The API answers a ``score`` question as a fraction of the scale, so a 1.86 over three levels is level 2.
    """
    if isinstance(answer, bool):
        raise DecisionFormatError(f"expected a score, got {answer!r}")
    if isinstance(answer, int):
        return answer
    if isinstance(answer, float):
        return int(round(answer))
    text = str(answer).strip().lower()
    try:
        return int(round(float(text)))
    except ValueError:
        pass
    levels = {"low": 0, "medium": 1, "med": 1, "high": 2}
    if text in levels:
        return levels[text]
    raise DecisionFormatError(f"expected a score, got {answer!r}")


# ---------------------------------------------------------------------------
# Filtering a scraped document, and routing a task to a teacher tier
# ---------------------------------------------------------------------------

#: A document is kept at this signal density or above: 0 is a generic overview, 2 is concrete kernel math.
DEFAULT_MIN_SIGNAL_DENSITY = 1


@dataclass(frozen=True)
class DocVerdict:
    """What the gate decided about one scraped document."""

    keep: bool
    signal_density: int
    model: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"keep": self.keep, "signal_density": self.signal_density, "model": self.model, "reason": self.reason}


DOC_QUESTIONS: dict[str, Any] = {
    "keep_for_corpus": {
        "type": "noul",
        "instructions": (
            "Does this document contain concrete, actionable GPU/Triton/CUDA/PyTorch/Halo/LLM-training "
            "optimization techniques or code?"
        ),
        "criteria": {
            "true": "Contains real kernel patterns, memory or compute optimization details, or benchmarked wins.",
            "false": "Marketing, navigation chrome, unrelated chatter, or an empty page.",
        },
    },
    "signal_density": {
        "type": "score",
        "instructions": "How dense is the technical signal for training a systems and kernel optimization specialist?",
        "criteria": [
            "Low — a generic overview",
            "Medium — useful concepts or configuration detail",
            "High — code or kernel math",
        ],
    },
}


def filter_doc(
    text: str,
    *,
    model: str = DECISION_MODEL_FREE,
    min_signal_density: int = DEFAULT_MIN_SIGNAL_DENSITY,
    api_key: str | None = None,
    post: Callable[[str, dict[str, Any], dict[str, str], int], dict[str, Any]] = _post_json,
) -> DocVerdict:
    """Keep a document only when the free decision model rates it dense enough to be worth a teacher call."""
    payload = decide(text, DOC_QUESTIONS, model=model, api_key=api_key, post=post)
    keep = _as_bool(answer_of(payload, "keep_for_corpus"))
    density = _as_score(answer_of(payload, "signal_density"))
    kept = keep and density >= min_signal_density
    reason = "" if kept else f"{'declared low signal' if keep else 'declared off-corpus'} (density {density})"
    return DocVerdict(keep=kept, signal_density=density, model=model, reason=reason)


ROUTE_QUESTIONS: dict[str, Any] = {
    "teacher_tier": {
        "type": "choice",
        "instructions": "Select the cheapest teacher tier that can solve this task on the first attempt.",
        "criteria": {
            "standard": "A single-file code, kernel or data-pipeline change with a verifiable check.",
            "hard": "Multi-file refactoring, or subtle distributed, autograd or numerical reasoning.",
            "frontier": "Low-level Blackwell kernel fusion, backward-pass math, or a subtle numerical race.",
        },
    },
    "is_high_signal_training_task": {
        "type": "noul",
        "instructions": "Is this task concrete, self-contained and execution-verifiable for fine-tuning?",
        "criteria": {
            "true": "A clear problem with verifiable correctness.",
            "false": "Vague, trivial boilerplate, or impossible to verify objectively.",
        },
    },
}


@dataclass(frozen=True)
class TeacherRoute:
    """Where one task goes: its tier, the rung that serves it, and whether it is worth generating at all."""

    rung: LadderRung | None
    tier: str
    high_signal: bool
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "model": None if self.rung is None else self.rung.model,
            "high_signal": self.high_signal,
            "decided_by": self.model,
        }


def rung_for_tier(tier: str, ladder: Sequence[LadderRung] = TEACHER_LADDER) -> LadderRung | None:
    """The rung serving ``tier``, else the cheapest rung above it, else ``None``."""
    if tier not in TASK_TIERS:
        raise DecisionFormatError(f"tier {tier!r} is not one of {list(TASK_TIERS)}")
    wanted = TASK_TIERS.index(tier)
    for rung in ladder:
        if TASK_TIERS.index(rung.tier) >= wanted:
            return rung
    return None


def route_teacher(
    task_prompt: str,
    *,
    model: str = DECISION_MODEL_FREE,
    ladder: Sequence[LadderRung] = TEACHER_LADDER,
    api_key: str | None = None,
    post: Callable[[str, dict[str, Any], dict[str, str], int], dict[str, Any]] = _post_json,
) -> TeacherRoute:
    """Route one task to the cheapest rung that can solve it, or to no rung when it is not worth generating."""
    payload = decide(task_prompt, ROUTE_QUESTIONS, model=model, api_key=api_key, post=post)
    tier = str(answer_of(payload, "teacher_tier")).strip().lower()
    high_signal = _as_bool(answer_of(payload, "is_high_signal_training_task"))
    rung = rung_for_tier(tier, ladder) if high_signal else None
    return TeacherRoute(rung=rung, tier=tier, high_signal=high_signal, model=model)


# ---------------------------------------------------------------------------
# Prices, and the empirical teacher ladder
# ---------------------------------------------------------------------------


def parse_price(entry: dict[str, Any]) -> ModelPrice | None:
    """A model list entry's price per Mtok, or ``None`` when it states none this module can read.

    OpenRouter's list states dollars per token as text; a ``:free`` variant states ``0``.
    """
    pricing = entry.get("pricing")
    if not isinstance(pricing, dict):
        return None
    try:
        prompt = float(str(pricing.get("prompt")))
        completion = float(str(pricing.get("completion")))
    except (TypeError, ValueError):
        return None
    # The list quotes dollars per token; a per-Mtok figure is what a report reads.
    return ModelPrice(prompt * 1_000_000, completion * 1_000_000)


def fetch_prices(
    models: Iterable[str],
    *,
    api_key: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    open_url: Callable[[str, int], dict[str, Any]] | None = None,
) -> dict[str, ModelPrice]:
    """The price of each requested model, from OpenRouter's public model list; unknown ids are absent."""
    wanted = set(models)
    if not wanted:
        return {}
    if open_url is None:
        key = _api_key(api_key)
        request = urllib.request.Request(MODELS_URL, headers=_headers(key), method="GET")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                listed = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise DecisionError(f"OpenRouter answered {exc.code} for the model list") from exc
    else:
        listed = open_url(MODELS_URL, timeout)
    prices: dict[str, ModelPrice] = {}
    for entry in listed.get("data") or []:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "")
        if model_id in wanted:
            price = parse_price(entry)
            if price is not None:
                prices[model_id] = price
    return prices


@dataclass(frozen=True)
class Generation:
    """One teacher's answer to one task, with the tokens it billed."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class RungMeasurement:
    """One rung's measured sample: how many tasks it verified, and what each verified pass cost."""

    model: str
    tier: str
    attempted: int
    verified: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    price: ModelPrice | None = None

    @property
    def pass_rate(self) -> float:
        """Verified passes over attempted tasks; ``0.0`` when nothing was attempted."""
        return round(self.verified / self.attempted, 6) if self.attempted else 0.0

    @property
    def cost_usd(self) -> float | None:
        """The sample's dollars, or ``None`` when the rung's price is unknown."""
        if self.price is None:
            return None
        return round(self.price.cost(self.prompt_tokens, self.completion_tokens), 6)

    @property
    def cost_per_verified_pass(self) -> float | None:
        """``$/verified-pass@1``: the sample's dollars over the tasks it actually solved."""
        spend = self.cost_usd
        if spend is None or not self.verified:
            return None
        return round(spend / self.verified, 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "tier": self.tier,
            "attempted": self.attempted,
            "verified": self.verified,
            "pass_rate": self.pass_rate,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "cost_per_verified_pass": self.cost_per_verified_pass,
        }


@dataclass(frozen=True)
class LadderProbe:
    """The ladder after it was measured: every rung, the one selected, and why."""

    probe_size: int
    target_pass_rate: float
    measurements: tuple[RungMeasurement, ...]
    selected: str | None
    note: str = ""
    skipped: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def measurement_of(self, model: str) -> RungMeasurement | None:
        """One rung's measurement, or ``None`` when the ladder skipped it."""
        for measurement in self.measurements:
            if measurement.model == model:
                return measurement
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_size": self.probe_size,
            "target_pass_rate": self.target_pass_rate,
            "selected": self.selected,
            "note": self.note,
            "skipped": [{"model": model, "reason": reason} for model, reason in self.skipped],
            "measurements": [measurement.to_dict() for measurement in self.measurements],
        }


def probe_ladder(
    tasks: Sequence[Any],
    *,
    generate: Callable[[LadderRung, Any], Generation],
    verify: Callable[[Any, str], bool],
    ladder: Sequence[LadderRung] = TEACHER_LADDER,
    probe: int = 10,
    prices: dict[str, ModelPrice] | None = None,
    target_pass_rate: float = 0.8,
    refused: Callable[[str], str | None] | None = None,
) -> LadderProbe:
    """Measure ``$/verified-pass@1`` cheapest-first over ``probe`` tasks and select the rung to bulk-run.

    Each rung generates and verifies the first ``probe`` tasks, and the first rung reaching
    ``target_pass_rate`` is selected, because every rung above it costs more per token for a task that already
    passes. When no rung reaches the bar the most capable one is selected and the note says so.

    ``refused`` returns a reason for a model id this ladder may not run (the pipeline's DeepSeek denylist);
    such a rung is skipped and recorded with its reason instead of being measured.
    """
    if probe <= 0:
        raise ValueError(f"--probe must be a positive number of tasks, got {probe}")
    sample = list(tasks[:probe])
    if not sample:
        raise ValueError("the ladder probe needs at least one task")

    measurements: list[RungMeasurement] = []
    skipped: list[tuple[str, str]] = []
    for rung in ladder:
        reason = refused(rung.model) if refused is not None else None
        if reason:
            skipped.append((rung.model, reason))
            continue
        price = (prices or {}).get(rung.model)
        if price is None and rung.model.endswith(":free"):
            price = FREE_MODEL_PRICE
        prompt_tokens = completion_tokens = verified = 0
        for task in sample:
            generation = generate(rung, task)
            prompt_tokens += generation.prompt_tokens
            completion_tokens += generation.completion_tokens
            if verify(task, generation.text):
                verified += 1
        measurement = RungMeasurement(
            model=rung.model,
            tier=rung.tier,
            attempted=len(sample),
            verified=verified,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            price=price,
        )
        measurements.append(measurement)
        if measurement.pass_rate >= target_pass_rate:
            return LadderProbe(
                probe_size=len(sample),
                target_pass_rate=target_pass_rate,
                measurements=tuple(measurements),
                selected=rung.model,
                note=(
                    f"{rung.model} verified {verified}/{len(sample)} on the first {len(sample)} tasks at "
                    f"{measurement.pass_rate:.2f}, so the rungs above it are not bought"
                ),
                skipped=tuple(skipped),
            )

    if not measurements:
        raise ValueError(
            "every rung of the ladder was refused: " + "; ".join(f"{model}: {reason}" for model, reason in skipped)
        )
    selected = measurements[-1]
    return LadderProbe(
        probe_size=len(sample),
        target_pass_rate=target_pass_rate,
        measurements=tuple(measurements),
        selected=selected.model,
        note=(
            f"no rung reached {target_pass_rate:.2f}; {selected.model} is selected on the highest verified "
            f"rate ({selected.verified}/{len(sample)})"
        ),
        skipped=tuple(skipped),
    )


def chat_completion(
    model: str,
    prompt: str,
    *,
    api_key: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1400,
    timeout: int = DEFAULT_TIMEOUT,
    post: Callable[[str, dict[str, Any], dict[str, str], int], dict[str, Any]] = _post_json,
) -> Generation:
    """One OpenRouter chat completion, with the tokens it billed, for a ladder probe or a generation."""
    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": "You output strictly valid JSON."},
            {"role": "user", "content": prompt},
        ],
    }
    payload = post(CHAT_COMPLETIONS_URL, body, _headers(_api_key(api_key)), timeout)
    choices = payload.get("choices") or []
    if not choices:
        raise DecisionError(f"OpenRouter returned no choices for {model}")
    text = str((choices[0].get("message") or {}).get("content") or "").strip()
    if not text:
        raise DecisionError(f"OpenRouter returned an empty completion for {model}")
    usage = payload.get("usage") or {}
    return Generation(
        text=text,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
    )


def render_ladder_report(probe: LadderProbe) -> str:
    """The probe as a plain-text table an operator reads before the bulk run."""
    lines = [
        f"teacher ladder probe: {probe.probe_size} tasks per rung, target pass rate {probe.target_pass_rate:.2f}",
        f"{'rung':44} {'verified':>9} {'rate':>6} {'cost $':>9} {'$/verified pass':>16}",
    ]
    for measurement in probe.measurements:
        spend = "unknown" if measurement.cost_usd is None else f"{measurement.cost_usd:.4f}"
        per_pass = (
            "unknown" if measurement.cost_per_verified_pass is None else f"{measurement.cost_per_verified_pass:.6f}"
        )
        lines.append(
            f"{measurement.model:44} {measurement.verified:>4}/{measurement.attempted:<4} "
            f"{measurement.pass_rate:>6.2f} {spend:>9} {per_pass:>16}"
        )
    for model, reason in probe.skipped:
        lines.append(f"skipped {model}: {reason}")
    lines.append(f"selected: {probe.selected}")
    if probe.note:
        lines.append(probe.note)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The per-document gate both dataset builders run
# ---------------------------------------------------------------------------

#: ``off`` keeps every document, ``api`` asks the decision model, ``mock`` applies the local rules below and is
#: labelled as a stand-in: a dry run and a unit test call no service.
DECISION_MODES: tuple[str, ...] = ("off", "api", "mock")

#: What a document needs for the local stand-in to keep it: one implementation or measurement marker, or a code
#: block. Kernel vocabulary and training-stack vocabulary both count, because both surfaces read the corpus.
_MOCK_SIGNAL_MARKERS = (
    "cuda",
    "triton",
    "kernel",
    "occupancy",
    "shared memory",
    "hbm",
    "bandwidth",
    "backward",
    "checkpoint",
    "shard",
    "allreduce",
    "all-reduce",
    "matmul",
    "softmax",
    "tensor parallel",
    "pipeline",
    "vectorized",
    "sm100",
    "bf16",
    "fp8",
    "gpu",
    "memory",
    "throughput",
    "latency",
    "benchmark",
    "gradient",
    "optimizer",
    "quantization",
    "tokenizer",
    "adapter",
    "lora",
    "serving",
    "decoding",
    "endpoint",
    "container",
    "batch",
)
_MOCK_CODE_RE = re.compile(r"```[a-zA-Z]*\n.+?```", re.DOTALL)


@dataclass(frozen=True)
class DocumentDecision:
    """What the gate decided about one scraped document: keep it, and which rung generates from it."""

    keep: bool
    signal_density: int
    tier: str
    rung: LadderRung | None
    decision_model: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "keep": self.keep,
            "signal_density": self.signal_density,
            "tier": self.tier,
            "teacher": None if self.rung is None else self.rung.model,
            "decided_by": self.decision_model,
            "reason": self.reason,
        }


#: One call per document: keep it, how dense it is, and which rung can generate from it. The router's
#: high-signal question is not asked here: it judges a *task*, and asked of a document it drops a dense page.
GATE_QUESTIONS: dict[str, Any] = {**DOC_QUESTIONS, "teacher_tier": ROUTE_QUESTIONS["teacher_tier"]}


def document_text(doc: dict[str, Any]) -> str:
    """The text the gate reads: a document's title and its markdown or text body."""
    title = str(doc.get("title") or "")
    body = str(doc.get("markdown") or doc.get("text") or "")
    return f"{title}\n\n{body}".strip()


def mock_document_decision(
    text: str, *, min_signal_density: int = DEFAULT_MIN_SIGNAL_DENSITY, ladder: Sequence[LadderRung] = TEACHER_LADDER
) -> DocumentDecision:
    """The local stand-in for the decision model: kernel markers and code blocks, and nothing learned.

    Used by a dry run and by the unit tests, which must not open a connection. It is not a measurement of the
    decision models and it never decides anything a live run reports.
    """
    lowered = text.lower()
    markers = sum(1 for marker in _MOCK_SIGNAL_MARKERS if marker in lowered)
    code_blocks = len(_MOCK_CODE_RE.findall(text))
    density = 2 if code_blocks and markers >= 2 else (1 if markers else 0)
    tier = "standard" if density >= 2 else "hard"
    keep = density >= min_signal_density and bool(lowered.strip())
    rung = rung_for_tier(tier, ladder) if keep else None
    return DocumentDecision(
        keep=keep,
        signal_density=density,
        tier=tier,
        rung=rung,
        decision_model="mock-decider",
        reason="" if keep else f"local stand-in rated it {density} against {min_signal_density}",
    )


def api_document_decision(
    text: str,
    *,
    model: str = DECISION_MODEL_FREE,
    min_signal_density: int = DEFAULT_MIN_SIGNAL_DENSITY,
    ladder: Sequence[LadderRung] = TEACHER_LADDER,
    api_key: str | None = None,
    post: Callable[[str, dict[str, Any], dict[str, str], int], dict[str, Any]] = _post_json,
) -> DocumentDecision:
    """Ask the decision model about one document, in a single request covering both questions."""
    payload = decide(text, GATE_QUESTIONS, model=model, api_key=api_key, post=post)
    keep = _as_bool(answer_of(payload, "keep_for_corpus"))
    density = _as_score(answer_of(payload, "signal_density"))
    tier = str(answer_of(payload, "teacher_tier")).strip().lower()
    if tier not in TASK_TIERS:
        raise DecisionFormatError(f"tier {tier!r} is not one of {list(TASK_TIERS)}")
    kept = keep and density >= min_signal_density
    return DocumentDecision(
        keep=kept,
        signal_density=density,
        tier=tier,
        rung=rung_for_tier(tier, ladder) if kept else None,
        decision_model=model,
        reason="" if kept else f"keep={keep}, density {density} against {min_signal_density}",
    )


def decide_document(
    doc: dict[str, Any],
    *,
    mode: str = "off",
    model: str = DECISION_MODEL_FREE,
    min_signal_density: int = DEFAULT_MIN_SIGNAL_DENSITY,
    ladder: Sequence[LadderRung] = TEACHER_LADDER,
    api_key: str | None = None,
    post: Callable[[str, dict[str, Any], dict[str, str], int], dict[str, Any]] = _post_json,
) -> DocumentDecision:
    """Gate one document under ``mode``: ``api`` asks the decision model, ``mock`` the local rules, ``off`` keeps."""
    if mode not in DECISION_MODES:
        raise ValueError(f"decision mode {mode!r} is not one of {list(DECISION_MODES)}")
    text = document_text(doc)
    if mode == "off":
        return DocumentDecision(
            keep=True,
            signal_density=0,
            tier="standard",
            rung=rung_for_tier("standard", ladder),
            decision_model="off",
        )
    if mode == "mock":
        return mock_document_decision(text, min_signal_density=min_signal_density, ladder=ladder)
    return api_document_decision(
        text,
        model=model,
        min_signal_density=min_signal_density,
        ladder=ladder,
        api_key=api_key,
        post=post,
    )


def gate_documents(
    docs: Sequence[dict[str, Any]],
    *,
    mode: str = "off",
    model: str = DECISION_MODEL_FREE,
    min_signal_density: int = DEFAULT_MIN_SIGNAL_DENSITY,
    ladder: Sequence[LadderRung] = TEACHER_LADDER,
    api_key: str | None = None,
    post: Callable[[str, dict[str, Any], dict[str, str], int], dict[str, Any]] = _post_json,
) -> tuple[list[tuple[dict[str, Any], DocumentDecision]], dict[str, Any]]:
    """Keep the documents worth a teacher call and report what the gate did, per document.

    The report is what a run records: the mode, the model, the counts, and every dropped document with the
    density and reason that dropped it, so a thin corpus is visible instead of merely smaller.
    """
    kept: list[tuple[dict[str, Any], DocumentDecision]] = []
    dropped: list[dict[str, Any]] = []
    for doc in docs:
        decision = decide_document(
            doc,
            mode=mode,
            model=model,
            min_signal_density=min_signal_density,
            ladder=ladder,
            api_key=api_key,
            post=post,
        )
        if decision.keep:
            kept.append((doc, decision))
        else:
            dropped.append(
                {
                    "source_url": str(doc.get("source_url") or doc.get("url") or ""),
                    "title": str(doc.get("title") or ""),
                    **decision.to_dict(),
                }
            )
    report = {
        "mode": mode,
        "decision_model": "none" if mode == "off" else (model if mode == "api" else "mock-decider"),
        "documents_in": len(docs),
        "documents_kept": len(kept),
        "documents_dropped": len(dropped),
        "dropped": dropped,
        "teachers": sorted({decision.rung.model for _, decision in kept if decision.rung is not None}),
    }
    return kept, report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _superopt_verifier(task: Any, text: str) -> bool:
    """A generated superopt trace verifies when it parses into the builder's keys and carries a diff."""
    try:
        start, end = text.find("{"), text.rfind("}")
        parsed = json.loads(text[start : end + 1]) if start != -1 and end > start else {}
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed, dict):
        return False
    diff = str(parsed.get("diff") or "")
    return diff.startswith("--- ") and "+++ " in diff and bool(str(parsed.get("roofline") or "").strip())


def _run_verify_command(command: str, text: str, *, timeout: int) -> bool:
    """Whether a task's own verification command exits 0 on the generated text, read from its stdin."""
    try:
        completed = subprocess.run(
            command,
            shell=True,
            input=text,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return completed.returncode == 0


def main(argv: Sequence[str] | None = None) -> int:
    """Ask one decision, or measure the ladder, from the command line."""
    parser = argparse.ArgumentParser(description="OpenRouter Decisions gate and the cheapest-first teacher ladder.")
    parser.add_argument("--mode", choices=("doc", "route", "probe"), default="doc", help="what to run.")
    parser.add_argument("--file", default="-", help="input path, or '-' for stdin.")
    parser.add_argument(
        "--model",
        default=DECISION_MODEL_FREE,
        help=f"decision model (default: {DECISION_MODEL_FREE}, $0.00 per Mtok).",
    )
    parser.add_argument(
        "--min-signal-density",
        type=int,
        default=DEFAULT_MIN_SIGNAL_DENSITY,
        help="0-based density a document needs to be kept.",
    )
    parser.add_argument("--tasks", type=Path, default=None, help="JSONL tasks for --mode probe (`prompt` per row).")
    parser.add_argument("--probe", type=int, default=10, help="tasks to generate and verify per rung.")
    parser.add_argument("--target-pass-rate", type=float, default=0.8, help="pass rate that ends the ladder walk.")
    parser.add_argument("--verify-cmd", default=None, help="a command that exits 0 on a verified generation.")
    parser.add_argument("--price", nargs="*", default=None, help="model=prompt,completion per Mtok overrides.")
    parser.add_argument("--json", action="store_true", help="print the report as JSON.")
    args = parser.parse_args(argv)

    try:
        if args.mode == "probe":
            if args.tasks is None or not args.tasks.is_file():
                raise SystemExit("--mode probe needs --tasks with a JSONL of tasks")
            tasks = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()]
            prices = fetch_prices(rung.model for rung in TEACHER_LADDER)
            prices.update(_parse_price_overrides(args.price))
            verify = (
                (lambda task, text: _run_verify_command(str(task.get("verify") or args.verify_cmd), text, timeout=120))
                if args.verify_cmd or any(task.get("verify") for task in tasks)
                else _superopt_verifier
            )
            probe = probe_ladder(
                tasks,
                generate=lambda rung, task: chat_completion(rung.model, str(task.get("prompt") or task)),
                verify=verify,
                probe=args.probe,
                prices=prices,
                target_pass_rate=args.target_pass_rate,
            )
            print(json.dumps(probe.to_dict(), indent=2) if args.json else render_ladder_report(probe))  # noqa: T201
            return 0

        text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8", errors="replace")
        if args.mode == "doc":
            verdict = filter_doc(text, model=args.model, min_signal_density=args.min_signal_density)
            print(json.dumps(verdict.to_dict(), indent=2))  # noqa: T201
        else:
            route = route_teacher(text, model=args.model)
            print(json.dumps(route.to_dict(), indent=2))  # noqa: T201
        return 0
    except DecisionError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1


def _parse_price_overrides(specs: Sequence[str] | None) -> dict[str, ModelPrice]:
    """``model=prompt,completion`` (dollars per Mtok) pairs from the command line."""
    prices: dict[str, ModelPrice] = {}
    for spec in specs or ():
        model, _, amounts = str(spec).partition("=")
        prompt, _, completion = amounts.partition(",")
        try:
            prices[model.strip()] = ModelPrice(float(prompt), float(completion))
        except ValueError as exc:
            raise SystemExit(f"--price {spec!r} is not model=prompt,completion") from exc
    return prices


if __name__ == "__main__":
    raise SystemExit(main())
