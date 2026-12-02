#!/usr/bin/env python
"""``scripts/benchmarks/opt_meta_bench.py`` without a device: the sweep's point list, the batch search's bounds and its
recorded probes, the JSON payload a judge diffs, and the two guard rails (``--plan`` answers on a CPU host, a real
measurement refuses one instead of reporting a CPU number).
"""

import json

import pytest
import torch

import scripts.benchmarks.opt_meta_bench as bench
from tests.common.repo import probe_findings

REQUIRED = (1024, 2048, 4096, 8192, 16384, 32768)


def _reading(arm: str, seq_len: int, batch: int, loss: float, peak_gib: float) -> dict:
    """One finished point, shaped as the sweep records it."""
    return {
        "arm": arm,
        "kind": "batch 1",
        "seq_len": seq_len,
        "batch": batch,
        "search": None,
        "fits": True,
        "step_ms": 100.0,
        "tokens_per_second": 10.0,
        "peak_allocated_gib": peak_gib,
        "peak_reserved_gib": peak_gib + 1.0,
        "loss": loss,
    }


def test_the_sweep_is_the_categories_twelve_points():
    points = bench.sweep_points()
    assert [length for length, _ in points] == [length for length in REQUIRED for _ in bench.BATCH_KINDS]
    assert {kind for _, kind in points} == set(bench.BATCH_KINDS)
    assert len(points) == 12, "the category asks for six sequence lengths at two batch shapes"


def test_the_long_context_points_stay_behind_their_flag():
    assert bench.sweep_points(long_context=True) == bench.sweep_points() + tuple(
        (length, kind) for length in bench.LONG_CONTEXT_LENGTHS for kind in bench.BATCH_KINDS
    )
    with pytest.raises(SystemExit):
        bench.parse_args(["--long-context"])


def test_the_search_finds_the_largest_batch_under_the_budget():
    """4 GiB a batch against a 20 GiB budget: the 5th row fits, the 6th does not."""
    probes = []

    def probe(batch: int) -> tuple[float, bool]:
        probes.append(batch)
        return 4.0 * batch, False

    found = bench.largest_fitting_batch(64, 20.0, probe)
    assert found["batch"] == 5
    assert [entry["batch"] for entry in found["probes"]] == probes
    assert len(probes) <= 7, f"a bisection over 64 batches takes 6 probes, took {probes}"
    assert all(entry["fits"] == (entry["batch"] <= 5) for entry in found["probes"])


def test_an_out_of_memory_probe_does_not_fit_and_reports_no_peak():
    def probe(batch: int) -> tuple[float, bool]:
        return (0.0, True) if batch > 3 else (2.0 * batch, False)

    found = bench.largest_fitting_batch(16, 100.0, probe)
    assert found["batch"] == 3, "the allocator's refusal is the answer at the edge, not the budget"
    refused = [entry["peak_allocated_gib"] for entry in found["probes"] if entry["out_of_memory"]]
    assert refused and set(refused) == {None}, "a refused probe measured no peak, so it reports none"


def test_nothing_fitting_reports_no_batch_rather_than_zero():
    def probe(batch: int) -> tuple[float, bool]:
        return 1000.0, False

    found = bench.largest_fitting_batch(8, 80.0, probe)
    assert found["batch"] is None
    assert [entry["batch"] for entry in found["probes"]] == [4, 2, 1]


def test_the_json_round_trips_and_writes_the_same_bytes_twice(tmp_path):
    readings = [_reading("unfused", 1024, 1, 10.0, 30.0), _reading("fused", 1024, 1, 10.0 + 5e-6, 12.0)]
    report = bench.build_report(
        settings={"mode": "sweep_all", "arms": ["unfused", "fused"]},
        device={"name": "stand-in", "total_gib": 180.0},
        readings=readings,
        parameters={"parameters": 6_000_000_000},
    )
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    bench.write_json(str(first), report)
    bench.write_json(str(second), report)
    assert first.read_text() == second.read_text(), "a judge diffs two runs of the same command"
    assert json.loads(first.read_text()) == report
    assert list(json.loads(first.read_text())) == sorted(report), "the keys are written sorted"
    assert json.loads(first.read_text())["loss_delta"] == {"worst": 5e-06, "tolerance": 1e-04, "verdict": "OK"}


def test_a_loss_delta_over_tolerance_is_reported_as_a_mismatch():
    report = bench.build_report(
        settings={},
        device={},
        readings=[_reading("unfused", 1024, 1, 10.0, 30.0), _reading("fused", 1024, 1, 10.01, 12.0)],
        parameters={},
    )
    assert report["loss_delta"]["verdict"] == "MISMATCH"


def test_the_table_marks_a_point_no_batch_fits_and_keeps_one_row_per_point():
    readings = [
        _reading("unfused", 1024, 1, 10.0, 30.0),
        {"arm": "unfused", "kind": "largest batch", "seq_len": 1024, "batch": None, "fits": False, "search": None},
    ]
    table = bench.render_table(readings)
    assert len(table.splitlines()) == len(readings) + 1, "one header line and one row per point"
    assert table.splitlines()[-1].split()[:2] == ["unfused", "1024"]


def test_plan_answers_on_a_host_with_no_device(capsys):
    """The honest check this CPU-only host can make: the point list, and a zero status."""
    assert bench.main(["--sweep-all", "--plan"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("largest batch") == len(REQUIRED)
    assert printed.count("batch 1") == len(REQUIRED)
    assert "--sweep-all, 12 points per arm" in printed


def test_a_measurement_without_cuda_exits_non_zero_without_a_traceback(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert bench.main(["--sweep-all"]) == 2
    captured = capsys.readouterr()
    assert "no CUDA device" in captured.err
    assert "Traceback" not in captured.err + captured.out


def test_the_single_point_flags_still_define_one_run():
    args = bench.parse_args(["--max-length", "4096", "--batch-size", "2"])
    assert (args.sweep_all, args.max_length, args.batch_size) == (False, 4096, 2)
    assert bench.doubling_lengths(args.max_length) == [1024, 2048, 4096]
    assert bench.doubling_lengths(bench.parse_args([]).max_length) == list(REQUIRED), "the default still reaches 32k"


def test_the_arms_are_one_or_both():
    assert bench.parse_args([]).arms == ["unfused", "fused"]
    assert bench.parse_args(["--fused"]).arms == ["fused"]
    assert bench.parse_args(["--unfused"]).arms == ["unfused"]
    with pytest.raises(SystemExit):
        bench.parse_args(["--fused", "--unfused"])


def test_the_base_arm_runs_the_loss_kernel_base_commit_installs():
    """``base_commit`` resolves Muse Glimmer to ``cross_entropy`` and no fused loss, so the cell over the materialised
    plane is Liger's. A subprocess: the patch rebinds process-global state, which no later test should inherit."""
    findings = probe_findings(
        """
import halo.model_loading.liger.cross_entropy as cross_entropy
import scripts.benchmarks.opt_meta_bench as bench
from transformers.loss import loss_utils

findings = []
if loss_utils.nn.functional.cross_entropy is cross_entropy.liger_cross_entropy:
    findings.append("already patched before the base arm asked for it")
bench.install_base_arm_loss_kernel()
if loss_utils.nn.functional.cross_entropy is not cross_entropy.liger_cross_entropy:
    findings.append("the base arm keeps torch's cross-entropy, one full-size tensor above what base_commit runs")
print("FINDINGS:" + "|".join(findings))
""",
        "FINDINGS:",
    )
    assert findings == []


def test_the_probe_is_bound_to_the_shape_that_built_it(monkeypatch):
    """``largest_fitting_batch`` varies only the batch, so the sequence length must come from the call that made the
    probe rather than from whatever the sweep's loop holds when the probe finally runs."""
    seen = []

    def fake_probe(model, fused, batch_size, seq_len):
        seen.append((model, fused, batch_size, seq_len))
        return 1.0, False

    monkeypatch.setattr(bench, "probe_peak", fake_probe)
    probe = bench.shape_probe("model", True, 4096)
    assert probe(7) == (1.0, False)
    assert seen == [("model", True, 7, 4096)]


def test_the_sweep_refuses_the_single_point_flags_it_would_ignore():
    with pytest.raises(SystemExit):
        bench.parse_args(["--sweep-all", "--max-length", "4096"])
    with pytest.raises(SystemExit):
        bench.parse_args(["--sweep-all", "--batch-size", "2"])


def test_the_search_controls_hold_their_bounds():
    assert bench.parse_args(["--sweep-all", "--max-batches", "8", "--memory-fraction", "0.5"]).max_batches == 8
    with pytest.raises(SystemExit):
        bench.parse_args(["--sweep-all", "--max-batches", "0"])
    with pytest.raises(SystemExit):
        bench.parse_args(["--sweep-all", "--memory-fraction", "1.5"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
