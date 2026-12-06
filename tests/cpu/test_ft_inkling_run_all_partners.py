"""The orchestrator covers all seven partner tracks, redacts every secret, and refuses DeepSeek teachers.

The dry run must stay verifiable on a CPU-only host: no key, no socket, no GPU. The live path is checked for
the two failure modes that cost a real run — a missing key and a denied teacher — before anything is fetched.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from ft_inkling import run_all_partners
from ft_inkling.run_all_partners import (
    LOVABLE_SHOWCASE_DIR,
    PARTNER_TRACKS,
    STAGE_CREDENTIALS,
    STAGE_PARTNER_TRACKS,
    STAGES,
    DeniedTeacherError,
    MissingCredentialError,
    PipelinePaths,
    PipelineReport,
    StageContext,
    StageRecord,
    SuperoptOptions,
    main,
    plan_command,
    redact_secrets,
    reject_denied_teacher,
    required_credentials,
    run_pipeline,
)

#: Every environment variable a live run reads, so a test can clear the whole set.
LIVE_KEY_VARS = (
    "FIRECRAWL_API_KEY",
    "NEBIUS_API_KEY",
    "OPENROUTER_API_KEY",
    "BASETEN_API_KEY",
    "WHITECIRCLE_API_KEY",
    "WHITECIRCLE_ENVIRONMENT_ID",
)


def _clear_live_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in LIVE_KEY_VARS:
        monkeypatch.delenv(name, raising=False)


def _run_paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "out_dir": tmp_path / "out",
        "export_dir": tmp_path / "showcase",
        "report_path": tmp_path / "report.json",
    }


def _run_dry(tmp_path: Path, **overrides) -> PipelineReport:
    return run_pipeline(dry_run=True, **_run_paths(tmp_path), **overrides)


# ---------------------------------------------------------------------------
# (a) the dry run reaches all seven tracks and exits 0
# ---------------------------------------------------------------------------


def test_dry_run_passes_every_stage_and_covers_all_seven_tracks(tmp_path: Path):
    report = _run_dry(tmp_path)

    assert report.exit_code == 0
    assert [record.stage for record in report.stages] == list(STAGES)
    assert [record.status for record in report.stages] == ["PASS"] * len(STAGES)
    assert report.covered_partner_tracks == PARTNER_TRACKS
    assert report.missing_partner_tracks == ()
    assert report.failed_stages == ()

    matrix = "\n".join(report.matrix_lines())
    for track in PARTNER_TRACKS:
        assert track in matrix
    assert "partner tracks covered: 7/7" in matrix
    assert "exit code: 0" in matrix

    written = json.loads(_run_paths(tmp_path)["report_path"].read_text(encoding="utf-8"))
    assert written["dry_run"] is True
    assert written["covered_partner_tracks"] == list(PARTNER_TRACKS)
    assert len(written["stages"]) == len(STAGES)
    for stage in written["stages"]:
        assert stage["command"]
        assert stage["partner_tracks"]
        assert stage["duration_s"] >= 0.0


def test_dry_run_cli_exits_zero_and_prints_the_matrix(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    paths = _run_paths(tmp_path)
    exit_code = main(
        [
            "--dry-run",
            "--out-dir",
            str(paths["out_dir"]),
            "--export-dir",
            str(paths["export_dir"]),
            "--report",
            str(paths["report_path"]),
        ]
    )

    assert exit_code == 0
    printed = capsys.readouterr().out
    for track in PARTNER_TRACKS:
        assert track in printed
    assert "7/7" in printed


def test_dry_run_opens_no_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def _forbidden(*args, **kwargs):
        raise AssertionError("a dry run opened a connection")

    monkeypatch.setattr(urllib.request, "urlopen", _forbidden)

    assert _run_dry(tmp_path).exit_code == 0


# ---------------------------------------------------------------------------
# (b) the stage-to-track mapping is the roster
# ---------------------------------------------------------------------------


def test_stage_to_track_mapping_covers_all_seven_tracks():
    assert tuple(STAGE_PARTNER_TRACKS) == STAGES
    assert tuple(STAGE_CREDENTIALS) == STAGES
    assert len(PARTNER_TRACKS) == 7
    covered = {track for tracks in STAGE_PARTNER_TRACKS.values() for track in tracks}
    assert covered == set(PARTNER_TRACKS)
    for stage, tracks in STAGE_PARTNER_TRACKS.items():
        assert tracks, f"{stage} names no partner track"
        assert set(tracks) <= set(PARTNER_TRACKS)
    assert STAGE_PARTNER_TRACKS["generate"] == ("nebius", "openrouter")
    assert STAGE_PARTNER_TRACKS["whitecircle"] == ("white-circle",)


def test_every_live_key_is_read_by_some_stage():
    declared = {name for names in STAGE_CREDENTIALS.values() for name in names}
    from_eval = set(required_credentials(("eval",), eval_provider="baseten"))
    assert declared | from_eval == set(LIVE_KEY_VARS)


def test_a_baseten_primary_teacher_requires_its_key_and_gets_the_worker_count():
    """Baseten is a primary-surface teacher like the others: its key is required, its workers are passed on."""
    generate = required_credentials(("generate",), eval_provider="baseten", superopt_provider="baseten")
    assert "BASETEN_API_KEY" in generate
    assert set(STAGE_CREDENTIALS["generate"]) <= set(generate)

    without_baseten = required_credentials(("generate",), eval_provider="baseten")
    assert "BASETEN_API_KEY" not in without_baseten

    ctx = StageContext(
        dry_run=False,
        paths=PipelinePaths(Path("out")),
        export_dir=Path("showcase"),
        seeds=(42,),
        eval_provider="baseten",
        eval_base_url="http://localhost:8000/v1",
        workers=24,
        superopt=SuperoptOptions(provider="baseten", model="openai/gpt-oss-120b"),
    )
    plan = plan_command("generate", ctx).splitlines()[0]
    assert "ft_inkling.build_1k_specs" in plan, "a live run with no specs file names the generator it runs"
    assert "ft_inkling.build_superopt_dataset" in plan
    assert "--workers 24" in plan
    assert "--provider baseten" in plan


# ---------------------------------------------------------------------------
# (c) a missing key fails loud, naming the variable, before any request
# ---------------------------------------------------------------------------


def test_live_run_names_the_missing_key_and_makes_no_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _clear_live_keys(monkeypatch)
    opened: list[tuple] = []

    def _record_and_refuse(*args, **kwargs):
        opened.append(args)
        raise AssertionError("a live run without keys opened a connection")

    monkeypatch.setattr(urllib.request, "urlopen", _record_and_refuse)
    paths = _run_paths(tmp_path)

    with pytest.raises(MissingCredentialError) as full_run:
        run_pipeline(dry_run=False, **paths)
    assert "FIRECRAWL_API_KEY" in str(full_run.value)

    with pytest.raises(MissingCredentialError) as generate_run:
        run_pipeline(stages=("generate",), dry_run=False, **paths)
    assert "NEBIUS_API_KEY" in str(generate_run.value)

    with pytest.raises(MissingCredentialError) as eval_run:
        run_pipeline(stages=("eval",), dry_run=False, eval_provider="baseten", **paths)
    assert "BASETEN_API_KEY" in str(eval_run.value)

    assert opened == []
    assert not paths["out_dir"].exists(), "the preflight must refuse before a stage creates a directory"
    assert not paths["report_path"].exists()


def test_one_exported_key_still_names_the_next_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _clear_live_keys(monkeypatch)
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-not-a-real-key-value")
    monkeypatch.setenv("NEBIUS_API_KEY", "not-a-real-key-value")

    with pytest.raises(MissingCredentialError) as raised:
        run_pipeline(stages=("generate",), dry_run=False, **_run_paths(tmp_path))

    assert "OPENROUTER_API_KEY" in str(raised.value)


def test_live_cli_names_the_missing_key_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    _clear_live_keys(monkeypatch)

    exit_code = main(["--live", "--out-dir", str(tmp_path / "out"), "--report", str(tmp_path / "report.json")])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "FIRECRAWL_API_KEY" in captured.err
    assert "Traceback" not in captured.err
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# (d) the DeepSeek denylist refuses every spelling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model",
    (
        "deepseek/deepseek-v3.2",
        "DeepSeek/deepseek-chat",
        "openrouter:deepseek/deepseek-r1",
        "x-ai/DeepSeek-V3.2:free",
        "deep-seek/chat",
        "Deep_Seek/v3",
        "deepseek-v3",
    ),
)
def test_denylist_rejects_deepseek_teachers(model: str):
    with pytest.raises(DeniedTeacherError, match="DeepSeek denylist"):
        reject_denied_teacher(model, provider="openrouter")


@pytest.mark.parametrize(
    "model",
    (
        "anthropic/claude-3.7-sonnet",
        "Qwen/Qwen3-235B-A22B-Instruct-2507",
        "meta-llama/llama-3.3-70b-versatile",
        "deepseekish/not-a-teacher",
    ),
)
def test_denylist_allows_non_deepseek_teachers(model: str):
    assert reject_denied_teacher(model, provider="openrouter") == model


def test_denylist_refuses_before_the_generator_is_reached(tmp_path: Path):
    with pytest.raises(DeniedTeacherError, match="DeepSeek denylist"):
        _run_dry(tmp_path, openrouter_model="deepseek/deepseek-v3.2")

    with pytest.raises(DeniedTeacherError, match="DeepSeek denylist"):
        _run_dry(tmp_path, nebius_model="DeepSeek/deepseek-chat")

    with pytest.raises(DeniedTeacherError, match="DeepSeek denylist"):
        _run_dry(tmp_path, superopt_provider="openrouter", superopt_model="deepseek/deepseek-r1")

    assert not _run_paths(tmp_path)["out_dir"].exists()


# ---------------------------------------------------------------------------
# the generate stage produces both surfaces, each split re-checked before the mix is written
# ---------------------------------------------------------------------------


def test_generate_writes_both_surfaces_and_the_training_mix(tmp_path: Path):
    report = _run_dry(tmp_path, stages=("firecrawl", "generate"), allow_partial_coverage=True)
    generate = next(record for record in report.stages if record.stage == "generate")
    out = _run_paths(tmp_path)["out_dir"]

    assert generate.status == "PASS", generate.detail
    for surface in ("superopt/train.jsonl", "superopt/eval.jsonl", "qa/train.jsonl", "qa/eval.jsonl"):
        rows = [json.loads(line) for line in (out / surface).read_text(encoding="utf-8").splitlines() if line.strip()]
        assert rows, f"{surface} is empty"
        roles = [message["role"] for message in rows[0]["messages"]]
        assert roles[:3] == ["system", "user", "assistant"], f"{surface} opens {roles}"
    for surface in ("superopt/train.jsonl", "superopt/eval.jsonl"):
        rows = [json.loads(line) for line in (out / surface).read_text(encoding="utf-8").splitlines() if line.strip()]
        assert rows[0]["tools"], f"{surface} carries no tool schemas for tools_field"

    superopt_train = len((out / "superopt/train.jsonl").read_text(encoding="utf-8").strip().splitlines())
    qa_train = len((out / "qa/train.jsonl").read_text(encoding="utf-8").strip().splitlines())
    mix = len((out / "train.jsonl").read_text(encoding="utf-8").strip().splitlines())
    assert mix == superopt_train + qa_train
    assert (out / "eval.jsonl").read_text(encoding="utf-8") == (out / "qa/eval.jsonl").read_text(encoding="utf-8")

    assert "primary surface" in generate.detail
    assert "secondary surface" in generate.detail
    assert "overlap gates clean" in generate.detail
    assert "build_superopt_dataset" in generate.command
    assert "generate_dataset" in generate.command


def test_generate_survives_holding_out_a_document_module(tmp_path: Path):
    first = tmp_path / "first"
    _run_dry(first, stages=("firecrawl", "generate"), allow_partial_coverage=True)
    manifest = json.loads(
        (_run_paths(first)["out_dir"] / "superopt" / "split_manifest.json").read_text(encoding="utf-8")
    )
    document_modules = [module for module in manifest["module_overlap"]["train_modules"] if module.startswith("doc.")]
    assert document_modules, "the default holdout left no document module in the training split"

    second = tmp_path / "second"
    report = _run_dry(
        second,
        stages=("firecrawl", "generate"),
        allow_partial_coverage=True,
        superopt_eval_modules=(document_modules[0],),
    )

    generate = report.stages[1]
    assert generate.status == "PASS", generate.detail
    assert document_modules[0] in generate.command


# ---------------------------------------------------------------------------
# (e) secret redaction holds for every key shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "secret",
    (
        "sk-or-v1-abcdefgh1234567890",
        "fc-abcdef0123456789",
        "hf_abcdefgh1234567890",
        "wc_live_abcdefgh1234567890",
        "Bearer abcdefgh1234567890",
    ),
)
def test_redaction_strips_each_key_shape(secret: str):
    redacted = redact_secrets(f"value {secret} end")
    assert secret not in redacted
    assert "[REDACTED]" in redacted


@pytest.mark.parametrize(
    "name",
    (
        "opt-hf-superopt",
        "halo/models/attention/layout.py",
        "hf_model",
        "data/ft_inkling/superopt/train.jsonl",
    ),
)
def test_redaction_leaves_repository_names_alone(name: str):
    assert redact_secrets(f"--branches {name}") == f"--branches {name}"


def test_redaction_keeps_the_variable_name(tmp_path: Path):
    assert redact_secrets("OPENROUTER_API_KEY=sk-or-v1-abcdefgh1234567890") == "OPENROUTER_API_KEY=[REDACTED]"

    leaky = "OPENROUTER_API_KEY=sk-or-v1-abcdefgh1234567890 fc-abcdef0123456789 Bearer abcdefgh1234567890"
    record = StageRecord(
        stage="generate",
        status="FAIL",
        partner_tracks=("openrouter",),
        command="OPENROUTER_API_KEY=sk-or-v1-abcdefgh1234567890 python -m ft_inkling.generate_dataset",
        duration_s=0.5,
        detail=leaky,
    )
    report = PipelineReport(dry_run=True, stages=(record,), report_path=str(tmp_path / "report.json"))
    payload = json.dumps(report.to_dict())

    for leak in ("sk-or-v1-abcdefgh1234567890", "fc-abcdef0123456789", "abcdefgh1234567890"):
        assert leak not in payload
    assert "[REDACTED]" in payload
    assert "OPENROUTER_API_KEY" in payload, "the variable name survives, its value does not"
    assert "sk-or-v1" not in "\n".join(report.matrix_lines())


# ---------------------------------------------------------------------------
# (f) --stages runs the subset, in dependency order
# ---------------------------------------------------------------------------


def test_stage_subset_runs_only_the_selected_stages(tmp_path: Path):
    report = _run_dry(tmp_path, stages=("export", "firecrawl"), allow_partial_coverage=True)

    assert [record.stage for record in report.stages] == ["firecrawl", "export"]
    ran = [record.stage for record in report.stages]
    for stage in ("generate", "whitecircle", "train", "eval"):
        assert stage not in ran
    assert report.exit_code == 0
    assert "modal" in report.missing_partner_tracks


def test_partial_coverage_only_exits_zero_when_it_is_accepted(tmp_path: Path):
    assert _run_dry(tmp_path, stages=("firecrawl",)).exit_code == 1
    assert _run_dry(tmp_path, stages=("firecrawl",), allow_partial_coverage=True).exit_code == 0


def test_unknown_stage_is_refused(tmp_path: Path):
    with pytest.raises(run_all_partners.PipelineError, match="unknown stage"):
        _run_dry(tmp_path, stages=("firecrawl", "not-a-stage"))


def test_print_plan_names_the_stages_and_runs_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    exit_code = main(["--dry-run", "--print-plan", "--out-dir", str(tmp_path / "out")])

    assert exit_code == 0
    printed = capsys.readouterr().out
    for stage in STAGES:
        assert stage in printed
    assert "FIRECRAWL_API_KEY" in printed
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# (g) the export stage writes into the requested directory and nowhere else
# ---------------------------------------------------------------------------


def test_export_writes_valid_json_into_the_target_dir_only(tmp_path: Path):
    showcase_before = (
        sorted(path.name for path in LOVABLE_SHOWCASE_DIR.iterdir()) if LOVABLE_SHOWCASE_DIR.is_dir() else []
    )
    paths = _run_paths(tmp_path)
    paths["export_dir"].mkdir(parents=True)
    unrelated = paths["export_dir"] / "index.html"
    unrelated.write_text("<html>the writeup</html>", encoding="utf-8")

    report = _run_dry(
        tmp_path, stages=("firecrawl", "generate", "whitecircle", "eval", "export"), allow_partial_coverage=True
    )

    assert report.exit_code == 0
    metrics = json.loads((paths["export_dir"] / "ft-inkling-metrics.json").read_text(encoding="utf-8"))
    assert metrics["dry_run"] is True
    assert metrics["model"] == "thinkingmachines/Inkling-2-Mini"
    assert "not the model" in metrics["note"], "a dry run must not present its score as a measurement"
    assert metrics["partner_tracks"] == list(PARTNER_TRACKS)
    assert set(metrics["eval"]["candidate"]) >= {"provider", "num_items", "mean_composite_score", "per_seed"}

    summary = (paths["export_dir"] / "ft-inkling-summary.md").read_text(encoding="utf-8")
    assert "Dry run" in summary
    for track in PARTNER_TRACKS:
        assert f"`{track}`" in summary

    assert unrelated.read_text(encoding="utf-8") == "<html>the writeup</html>"
    assert sorted(path.name for path in paths["export_dir"].iterdir()) == [
        "ft-inkling-metrics.json",
        "ft-inkling-summary.md",
        "index.html",
    ]
    showcase_after = (
        sorted(path.name for path in LOVABLE_SHOWCASE_DIR.iterdir()) if LOVABLE_SHOWCASE_DIR.is_dir() else []
    )
    assert showcase_after == showcase_before, "the test run wrote into the real showcase directory"


def test_skip_export_writes_nothing_into_the_showcase_dir(tmp_path: Path):
    report = _run_dry(tmp_path, skip_export=True, allow_partial_coverage=True)

    assert "export" not in [record.stage for record in report.stages]
    assert not _run_paths(tmp_path)["export_dir"].exists()


# ---------------------------------------------------------------------------
# the train stage names the documented Halo command and validates the recipe
# ---------------------------------------------------------------------------


def test_train_stage_records_the_documented_halo_command(tmp_path: Path):
    report = _run_dry(tmp_path, stages=("firecrawl", "generate", "whitecircle", "train"), allow_partial_coverage=True)
    train = next(record for record in report.stages if record.stage == "train")

    assert train.status == "PASS", train.detail
    assert train.partner_tracks == ("modal",)
    assert "python scripts/training/sft.py" in train.command
    assert "ft_inkling/configs/inkling2-mini-ft-sft.yaml" in train.command
    assert "--report_to=none" in train.command
    assert "max_length 32768" in train.detail
    assert "nothing was launched" in train.detail


def test_dependent_stage_failure_is_loud_and_stops_the_run(tmp_path: Path):
    report = _run_dry(tmp_path, stages=("whitecircle", "train"))

    assert [record.stage for record in report.stages] == ["whitecircle", "train"]
    assert report.stages[0].status == "FAIL"
    assert "generate stage first" in report.stages[0].detail
    assert report.stages[1].status == "SKIPPED"
    assert report.exit_code == 1


def test_keep_going_records_the_failure_and_carries_on(tmp_path: Path):
    report = _run_dry(tmp_path, stages=("whitecircle", "export"), keep_going=True)

    assert [record.status for record in report.stages] == ["FAIL", "PASS"]
    assert report.exit_code == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_the_dry_run_gates_its_documents_and_records_what_the_gate_did(tmp_path: Path):
    report = _run_dry(tmp_path, stages=("firecrawl", "generate"), allow_partial_coverage=True)
    generate = next(record for record in report.stages if record.stage == "generate")
    out = _run_paths(tmp_path)["out_dir"]

    assert "--decision-gate mock" in generate.command, "a dry run calls no decision service"
    assert "gate kept" in generate.detail
    gate = json.loads((out / "qa/decision_gate.json").read_text(encoding="utf-8"))
    assert gate["train"]["mode"] == "mock"
    assert gate["train"]["decision_model"] == "mock-decider"
    assert gate["train"]["documents_kept"] >= 1
    assert gate["train"]["documents_in"] == gate["train"]["documents_kept"] + gate["train"]["documents_dropped"]


def test_the_teacher_ladder_probe_runs_before_bulk_generation_and_records_each_rung(tmp_path: Path):
    report = run_pipeline(
        stages=("firecrawl", "generate"),
        dry_run=True,
        out_dir=tmp_path,
        export_dir=tmp_path / "showcase",
        report_path=tmp_path / "report.json",
        allow_partial_coverage=True,
        teacher_probe=2,
    )
    generate = next(record for record in report.stages if record.stage == "generate")
    probe_path = tmp_path / "teacher_ladder_probe.json"

    assert generate.status == "PASS", generate.detail
    assert "ladder probe" in generate.detail
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    assert probe["probe_size"] == 2
    assert probe["selected"], "a rung is always selected"
    ladder = ["deepseek/deepseek-v4.1-flash-1017", "anthropic/claude-haiku-5.5", "google/gemini-4-neon"]
    measured = [measurement["model"] for measurement in probe["measurements"]]
    refused = {entry["model"] for entry in probe["skipped"]}
    assert set(measured) | refused <= set(ladder)
    assert refused, "the DeepSeek rung is refused before it generates a row"
    assert all(entry["reason"] for entry in probe["skipped"]), "a skipped rung says why"
    selected = ladder.index(probe["selected"])
    assert not set(ladder[selected + 1 :]) & set(measured), "no rung above a passing one is bought"
    assert all(measurement["cost_usd"] is None for measurement in probe["measurements"]), (
        "a dry run states no price it did not read"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
