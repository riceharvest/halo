"""Static superopt kernel config table: lookup, fallback, warm-up invariance, and zero-sync checks."""

import json

import pytest
import torch

from halo.kernels.superopt_configs import (
    SUPEROPT_CONFIG_TABLE,
    SuperoptLaunchConfig,
    lookup_superopt_config,
    route_sort_shape_bucket,
    triton_launch_kwargs,
)
from tests.common.repo import load_script_module


def test_blackwell_and_hopper_entries_populate_table():
    assert ("10.0", "moe_route_sort", "default") in SUPEROPT_CONFIG_TABLE
    assert ("10.3", "moe_route_sort", "default") in SUPEROPT_CONFIG_TABLE
    assert ("9.0", "moe_route_sort", "default") in SUPEROPT_CONFIG_TABLE
    for key, cfg in SUPEROPT_CONFIG_TABLE.items():
        assert isinstance(cfg, SuperoptLaunchConfig), key
        assert cfg.num_warps in (1, 2, 4, 8, 16)
        assert cfg.num_stages >= 1


def test_lookup_falls_back_to_default_and_handles_cpu():
    cfg = lookup_superopt_config("moe_route_sort", "unseen_bucket", sm_major_minor="10.0")
    assert cfg == SUPEROPT_CONFIG_TABLE[("10.0", "moe_route_sort", "default")]
    assert triton_launch_kwargs("moe_route_sort", "default", device=torch.device("cpu")) == {}
    assert lookup_superopt_config("unknown_kernel", sm_major_minor="10.0") is None


def test_route_sort_launch_kwargs_stay_invariant_across_row_counts():
    """``warm_route_sort_kernels`` warms ``n_rows=1``; varying ``num_warps`` or ``num_stages`` across ``n_rows``
    buckets on the same SM would recompile mid-step."""
    for sm in ("9.0", "10.0", "10.3"):
        configs = {
            tuple(
                sorted(
                    triton_launch_kwargs(
                        "moe_route_sort", route_sort_shape_bucket(n_rows, experts), sm_major_minor=sm
                    ).items()
                )
            )
            for n_rows in (1, 16, 512, 4096, 32768)
            for experts in (4, 32, 128, 256)
        }
        assert len(configs) == 1, f"sm={sm} varied launch kwargs across row counts: {configs}"


def test_b200_calibration_script_dry_run_writes_valid_replay_jsonl(tmp_path):
    cal = load_script_module("scripts/benchmarks/calibrate_superopt_b200.py")
    rc = cal.main(["--dry-run", "--inbox-dir", str(tmp_path), "--out-name", "smoke.jsonl"])
    assert rc == 0
    out_file = tmp_path / "smoke.jsonl"
    assert out_file.is_file()
    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(cal.ROUTE_SORT_CANDIDATES) + len(cal.DEQUANT_CANDIDATES)
    records = [json.loads(line) for line in lines]
    assert {r["kernel"] for r in records} == {"moe_route_sort", "fp8_dequant"}
    assert all("config_hash" in r and "latency_ms" in r and r["is_valid"] for r in records)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
