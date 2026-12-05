"""The submission artefacts stay true to the manifest, to the repo and to each other.

The judges read three files: ``competition/submission.yaml``, ``competition/SUBMISSION.md`` and the two
HuggingFace cards the manifest points at. Nothing checks the manifest while the competition runs, so these
tests hold it to the template it must match: the key set and value types of the template at ``base_commit``,
with names of our own only inside ``extra``. A key added, removed or retyped makes the whole manifest
unreadable for the judges, which is why the key set is hardcoded here rather than read from the repo.

The path checks read a command's own tokens, so a command that names a file which is not in the repo fails
before a judge runs it. Generated data lives under ``data/`` and ``checkpoints/`` by convention and is not
committed, so a path under those roots is not required to exist.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.common.repo import REPO_ROOT

MANIFEST_PATH = REPO_ROOT / "competition" / "submission.yaml"
SUBMISSION_MD_PATH = REPO_ROOT / "competition" / "SUBMISSION.md"
MODEL_CARD_PATH = REPO_ROOT / "ft_inkling" / "MODEL_CARD.md"
DATASET_CARD_PATH = REPO_ROOT / "ft_inkling" / "DATASET_CARD.md"

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
TRACK = "ft-inkling"
PARTNER_TRACKS = frozenset({"modal", "baseten", "nebius", "firecrawl", "openrouter", "lovable", "white-circle"})
HARDWARE = frozenset({"H100", "H200", "B200", "B300", "RTX 6000 PRO"})

#: Roots the repository does not commit: a run writes them, so a command may name a path there that does not
#: exist yet.
GENERATED_ROOTS = ("data/", "checkpoints/", "outputs/", "runs/")
#: Suffixes of the files a command in this manifest names.
PATH_SUFFIXES = (".py", ".jsonl", ".json", ".yaml", ".yml", ".md", ".sh", ".txt", ".toml")
#: Command fields whose repo paths must exist, taken from the manifest itself.
COMMAND_FIELDS = ("run.command", "finetune.eval_command")


@dataclass(frozen=True)
class TemplateKey:
    """One leaf of the manifest template: its dotted path and the type of value the template gives it.

    ``"number"`` is a leaf the template leaves null and a participant fills with a number, so null and a
    number are both the template's type there. ``"empty"`` is a leaf that must stay unflagged until a run
    measures it, so null is the only accepted value.
    """

    path: str
    kind: str


# The template's leaf keys, from `git show db5cca3f2f529557a50dc9c76d116469dfbbdb32:competition/submission.yaml`.
TEMPLATE_KEYS: tuple[TemplateKey, ...] = (
    TemplateKey("schema", "int"),
    TemplateKey("track", "str"),
    TemplateKey("partner_tracks", "list"),
    TemplateKey("title", "str"),
    TemplateKey("description", "str"),
    TemplateKey("base_commit", "str"),
    TemplateKey("run.command", "str"),
    TemplateKey("run.config", "str"),
    TemplateKey("run.gpus", "int"),
    TemplateKey("run.hardware", "str"),
    TemplateKey("run.minutes", "number"),
    TemplateKey("result.metric", "str"),
    TemplateKey("result.unit", "str"),
    TemplateKey("result.baseline", "empty"),
    TemplateKey("result.value", "empty"),
    TemplateKey("result.repeats", "number"),
    TemplateKey("result.seed", "number"),
    TemplateKey("result.conditions", "str"),
    TemplateKey("result.points", "list"),
    TemplateKey("optimization.category", "str"),
    TemplateKey("optimization.dataset", "str"),
    TemplateKey("optimization.subset", "str"),
    TemplateKey("optimization.dataset_reason", "str"),
    TemplateKey("optimization.post", "str"),
    TemplateKey("finetune.checkpoint", "str"),
    TemplateKey("finetune.recipe", "str"),
    TemplateKey("finetune.command", "str"),
    TemplateKey("finetune.dataset", "str"),
    TemplateKey("finetune.dataset_code", "str"),
    TemplateKey("finetune.generated_with", "list"),
    TemplateKey("finetune.eval_command", "str"),
    TemplateKey("finetune.eval_data", "str"),
    TemplateKey("finetune.post", "str"),
    TemplateKey("partner.used", "str"),
    TemplateKey("partner.url", "str"),
    TemplateKey("partner.video", "str"),
    TemplateKey("final_review", "bool"),
    TemplateKey("trajectories", "list"),
    TemplateKey("builds_on", "list"),
    TemplateKey("writeup", "str"),
    TemplateKey("artifacts", "list"),
    TemplateKey("agents", "list"),
    TemplateKey("notes", "str"),
    TemplateKey("limitations", "str"),
    TemplateKey("extra", "dict"),
)

_TYPES = {"str": str, "int": int, "list": list, "bool": bool, "dict": dict}


def _flatten(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Every leaf of a nested manifest, keyed by its dotted path, exactly as the judges walk it.

    ``extra`` is the one section whose keys are a participant's own, so it stays a single leaf: a name added
    inside it is allowed, a name added beside it is not.
    """
    flat: dict[str, Any] = {}
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict) and value and key != "extra":
            flat.update(_flatten(value, f"{path}."))
        else:
            flat[path] = value
    return flat


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    """The submission manifest, parsed the way the judges parse it."""
    loaded = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), f"{MANIFEST_PATH} does not parse as a YAML mapping"
    return loaded


@pytest.fixture(scope="module")
def flat(manifest: dict[str, Any]) -> dict[str, Any]:
    """The manifest's leaves by dotted path."""
    return _flatten(manifest)


def _is_kind(value: Any, kind: str) -> bool:
    """Whether a value holds a template kind; ``bool`` is not an ``int`` here, which YAML alone would allow."""
    if kind == "empty":
        return value is None
    if kind == "number":
        return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))
    expected = _TYPES[kind]
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, expected)


def _command_paths(command: str) -> list[Path]:
    """The repo-relative source paths one command string names.

    ``python -m a.b.c`` names ``a/b/c.py``; a bare token with a known suffix names that file. Flags and their
    values stay in the token stream, and a token carrying a placeholder or an address is skipped.
    """
    paths: list[Path] = []
    tokens = shlex.split(command)
    for index, token in enumerate(tokens):
        if index and tokens[index - 1] == "-m":
            paths.append(REPO_ROOT.joinpath(*token.split(".")).with_suffix(".py"))
            continue
        if token.startswith("<") or "://" in token or Path(token).is_absolute():
            continue
        if not token.endswith(PATH_SUFFIXES) or token.startswith(GENERATED_ROOTS):
            continue
        paths.append(REPO_ROOT / token)
    return paths


# ---------------------------------------------------------------------------
# The manifest against the template
# ---------------------------------------------------------------------------


def test_manifest_parses_and_schema_is_one(manifest: dict[str, Any]) -> None:
    assert manifest["schema"] == 1
    assert not isinstance(manifest["schema"], bool), "YAML true would parse as 1"


def test_manifest_key_set_equals_template(flat: dict[str, Any]) -> None:
    template = {key.path for key in TEMPLATE_KEYS}
    ours = set(flat)
    assert not ours - template, f"keys the template does not have: {sorted(ours - template)}"
    assert not template - ours, f"keys the template has and we dropped: {sorted(template - ours)}"


def test_manifest_value_types_match_template(flat: dict[str, Any]) -> None:
    wrong = [
        f"{key.path}: {type(flat[key.path]).__name__} is not {key.kind}"
        for key in TEMPLATE_KEYS
        if not _is_kind(flat[key.path], key.kind)
    ]
    assert not wrong, "values that lost the template's type:\n" + "\n".join(wrong)


def test_manifest_names_the_inkling_track(manifest: dict[str, Any]) -> None:
    assert manifest["track"] == TRACK
    assert manifest["extra"]["model"] == BASE_MODEL, (
        "the Hub ID under extra names the model submissions are compared on"
    )


def test_partner_tracks_are_exactly_the_seven(manifest: dict[str, Any]) -> None:
    listed = manifest["partner_tracks"]
    assert isinstance(listed, list) and all(isinstance(entry, str) for entry in listed)
    assert set(listed) == PARTNER_TRACKS
    assert len(listed) == len(PARTNER_TRACKS), f"a partner track is listed twice: {listed}"


def test_extra_values_are_quoted_strings(manifest: dict[str, Any]) -> None:
    extra = manifest["extra"]
    assert extra, "extra names the model the work is on"
    wrong = {key: value for key, value in extra.items() if not isinstance(value, str)}
    assert not wrong, f"every extra value is a quoted string, these are not: {wrong}"


def test_result_carries_no_unmeasured_number(manifest: dict[str, Any]) -> None:
    result = manifest["result"]
    assert result["baseline"] is None, "no baseline score has been measured"
    assert result["value"] is None, "no trained score has been measured"
    assert isinstance(result["points"], list) and result["points"] == [], "no point has been measured"
    assert isinstance(result["repeats"], int) and not isinstance(result["repeats"], bool)
    assert result["repeats"] >= 3, "the rules require at least three repeats a side"


def test_run_hardware_is_a_listed_gpu(manifest: dict[str, Any]) -> None:
    assert manifest["run"]["hardware"] in HARDWARE


def test_optimization_section_is_left_empty_for_a_post_training_track(manifest: dict[str, Any]) -> None:
    optimization = manifest["optimization"]
    assert optimization["category"] == "", "an ft-* track fills section 5, not section 4"


def test_both_commands_are_the_one_seeded_scoring_command(manifest: dict[str, Any]) -> None:
    """The reproduce command and the eval command are one judge-runnable scoring command.

    A judge reruns ``run.command`` and compares it with the eval the manifest describes, so the two fields
    are the same string, score the three seeds the result block reports, and name the eval rows the
    generator writes.
    """
    reproduce = manifest["run"]["command"]
    assert reproduce == manifest["finetune"]["eval_command"], (
        "run.command and finetune.eval_command diverge, so the rereun and the reported eval are not the same run"
    )
    assert "--seeds 42 43 44" in reproduce, "the command scores the three seeds the manifest reports"
    eval_data = manifest["finetune"]["eval_data"]
    assert eval_data in reproduce, f"the command does not read the eval rows it names: {eval_data}"


def test_eval_rows_are_committed_or_written_by_the_generator(manifest: dict[str, Any]) -> None:
    """The eval rows are either a committed file or a path the pipeline writes, never a dangling reference."""
    eval_data = manifest["finetune"]["eval_data"]
    committed = (REPO_ROOT / eval_data).is_file()
    generated = eval_data.startswith(GENERATED_ROOTS)
    assert committed or generated, f"{eval_data} is neither in the repo nor under a generated root"


# ---------------------------------------------------------------------------
# Paths a command names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dotted",
    ("run.config", "finetune.recipe", "finetune.dataset_code"),
)
def test_config_fields_name_a_file_in_the_repo(flat: dict[str, Any], dotted: str) -> None:
    value = flat[dotted]
    assert value, f"{dotted} is empty"
    assert (REPO_ROOT / value).is_file(), f"{dotted} names {value}, which is not in the repo"


@pytest.mark.parametrize("dotted", COMMAND_FIELDS)
def test_command_names_only_paths_that_exist(flat: dict[str, Any], dotted: str) -> None:
    paths = _command_paths(flat[dotted])
    assert paths, f"{dotted} names no file of this repo: {flat[dotted]!r}"
    missing = [str(path.relative_to(REPO_ROOT)) for path in paths if not path.exists()]
    assert not missing, f"{dotted} names files that are not in the repo: {missing}"


def test_the_recipe_trains_the_inkling_model(flat: dict[str, Any]) -> None:
    recipe = yaml.safe_load((REPO_ROOT / flat["finetune.recipe"]).read_text(encoding="utf-8"))
    assert recipe["model_name_or_path"] == BASE_MODEL
    assert recipe["use_peft"] is True


# ---------------------------------------------------------------------------
# The description a person reads
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def submission_md() -> str:
    """The competition description, as text."""
    return SUBMISSION_MD_PATH.read_text(encoding="utf-8")


def test_submission_md_states_the_track(submission_md: str) -> None:
    assert TRACK in submission_md
    assert "opt-inkling" not in submission_md
    assert "sft-step-time" not in submission_md, "an optimization category does not belong to an ft-* track"


def test_submission_md_lists_the_partner_tracks_and_the_acknowledgment(submission_md: str) -> None:
    missing = sorted(track for track in PARTNER_TRACKS if track not in submission_md)
    assert not missing, f"partner tracks the manifest lists and the description omits: {missing}"
    assert "@riceharvest, 2026-12-01" in submission_md, "the acknowledgment line is kept as written"


def test_submission_md_fits_one_page(submission_md: str) -> None:
    lines = submission_md.splitlines()
    assert len(lines) <= 120, f"{SUBMISSION_MD_PATH} is {len(lines)} lines"


def test_submission_md_claims_no_unmeasured_result(submission_md: str, manifest: dict[str, Any]) -> None:
    assert not re.search(r"\d+(?:\.\d+)?\s*%", submission_md), "no measured percentage exists to quote"
    assert not re.search(r"[+-]\d+(?:\.\d+)?\s*(?:points?|pp)\b", submission_md)
    for field in ("baseline", "value"):
        assert manifest["result"][field] is None, "a number in the description has to be in the manifest first"


# ---------------------------------------------------------------------------
# The two HuggingFace cards
# ---------------------------------------------------------------------------


def _frontmatter(text: str) -> dict[str, Any]:
    """The YAML block a HuggingFace card opens with, parsed."""
    assert text.startswith("---\n"), "a card opens with YAML frontmatter"
    _, block, _ = text.split("---", 2)
    loaded = yaml.safe_load(block)
    assert isinstance(loaded, dict)
    return loaded


@pytest.fixture(scope="module")
def model_card() -> str:
    """The model card, as text."""
    return MODEL_CARD_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def dataset_card() -> str:
    """The dataset card, as text."""
    return DATASET_CARD_PATH.read_text(encoding="utf-8")


def test_model_card_names_its_base_model_and_library(model_card: str) -> None:
    front = _frontmatter(model_card)
    assert front["base_model"] == BASE_MODEL
    assert front["library_name"] == "peft"
    assert "license" in front, "the licence is a placeholder the participant replaces, not an omission"
    assert front["tags"], "tags route the card on the Hub"


def test_cards_state_the_competition_and_the_manifest_command(
    model_card: str, dataset_card: str, flat: dict[str, Any]
) -> None:
    assert "White Circle Halo Competition" in model_card
    assert "White Circle Halo Competition" in dataset_card
    assert flat["finetune.eval_command"] in model_card, "the card quotes the command the manifest runs"


def test_cards_hold_no_invented_number(model_card: str, dataset_card: str) -> None:
    for name, text in (("model card", model_card), ("dataset card", dataset_card)):
        found = re.findall(r"\d+(?:\.\d+)?\s*%", text)
        assert not found, f"the {name} states a percentage ({found}); no run produced one"
        gains = re.findall(r"[+-]\d+(?:\.\d+)?\s*(?:points?|pp)\b", text)
        assert not gains, f"the {name} states a gain ({gains}); no run produced one"


def test_cards_leave_unmeasured_values_as_placeholders(model_card: str, dataset_card: str) -> None:
    placeholder = re.compile(r"<[a-z][^<>\n]*>")
    assert placeholder.search(model_card), "the model card fills every unmeasured value with a placeholder"
    assert placeholder.search(dataset_card), "the dataset card fills every unmeasured value with a placeholder"
    for text in (model_card, dataset_card):
        assert "TODO" in text, "each card says what only the participant can fill in"


# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------

_SECRET_PATTERNS = (
    # A provider-shaped token.
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\b(?:ghp|gho|ghs|hf|shpat)_[A-Za-z0-9]{20,}"),
    # An assignment whose right-hand side is a literal 20 characters or longer. The terminator after the
    # literal is what separates a key from a call: ``api_key = resolve_key(...)`` ends on ``(`` and is not a
    # secret, while ``api_key = "..."``, ``api_key: ...`` and ``API_KEY=...`` end on a quote, space or line.
    re.compile(
        r"(?i)\b(?:api[_-]?key|access[_-]?token|secret|password)\b\s*[:=]\s*[\"']?([A-Za-z0-9_\-]{20,})[\"']?"
        r"(?=[\"'\s,}\]#]|$)",
        re.MULTILINE,
    ),
)


def _scanned_files() -> list[Path]:
    """Every text file the submission artefacts live among, without bytecode or the log convention."""
    roots = (REPO_ROOT / "ft_inkling", REPO_ROOT / "competition")
    files: list[Path] = []
    for root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".log"}:
                continue
            files.append(path)
    assert files, "the scan found no file to read, which would make it pass vacuously"
    return files


def test_no_artefact_file_holds_a_key_shaped_secret() -> None:
    hits: list[str] = []
    for path in _scanned_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in _SECRET_PATTERNS:
            for match in pattern.finditer(text):
                hits.append(f"{path.relative_to(REPO_ROOT)}: {match.group(0)[:24]}...")
    assert not hits, "key-shaped text in the submission artefacts:\n" + "\n".join(hits)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
