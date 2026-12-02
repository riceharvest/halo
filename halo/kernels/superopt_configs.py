"""Static SM-indexed superopt launch configuration table seeded from Blackwell Surrogate Hall-of-Fame records.

Zero runtime search overhead: O(1) dictionary lookup by ``(sm_major_minor, kernel_name, shape_bucket)`` with clean
fallback defaults when a device or shape bucket is unlisted."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch


@dataclass(frozen=True)
class SuperoptLaunchConfig:
    """Immutable Triton launch parameters plus provenance from the superopt Hall of Fame."""

    num_warps: int
    num_stages: int
    block_params: tuple[tuple[str, int], ...] = ()
    speedup_vs_stock: float = 1.0
    source: str = "surrogate_hof"

    def triton_kwargs(self) -> dict[str, int]:
        """Only ``num_warps`` and ``num_stages`` for direct splatting into a Triton kernel launch."""
        return {"num_warps": self.num_warps, "num_stages": self.num_stages}

    def all_params(self) -> dict[str, int]:
        """Full parameter dict including tile constants and Triton launch metadata."""
        out = dict(self.block_params)
        out["num_warps"] = self.num_warps
        out["num_stages"] = self.num_stages
        return out


# Seeded from /home/dario/halo-comp/superopt-fleet/SCOREBOARD.json (round 18)
# and /home/dario/halo-comp/blackwell-surrogate/hall_of_fame/best_*.json (round 22).
_BLACKWELL_TABLE: dict[tuple[str, str], SuperoptLaunchConfig] = {
    # moe_route_sort: 2-sort elimination + sortnet; route_sort_tile=256 from best_grouped_mm_moe.json (2.912x).
    ("moe_route_sort", "default"): SuperoptLaunchConfig(
        num_warps=4,
        num_stages=3,
        block_params=(("block_slots", 256),),
        speedup_vs_stock=2.912,
        source="grouped_mm_moe_hof_r22",
    ),
    ("moe_route_sort", "small"): SuperoptLaunchConfig(
        num_warps=4,
        num_stages=3,
        block_params=(("block_slots", 256),),
        speedup_vs_stock=2.853,
        source="grouped_mm_moe_hof_r22",
    ),
    ("moe_route_sort", "large"): SuperoptLaunchConfig(
        num_warps=4,
        num_stages=3,
        block_params=(("block_slots", 256),),
        speedup_vs_stock=4.454,
        source="grouped_mm_moe_hof_r22",
    ),
    # dequant_triton / fp8_dequant: best_fp8_dequant.json (2.828x) & dequant_triton B200 measurement (3.15x).
    ("dequant_triton", "default"): SuperoptLaunchConfig(
        num_warps=2,
        num_stages=2,
        block_params=(("BLOCK_K", 256), ("ROWS", 8)),
        speedup_vs_stock=3.150,
        source="fp8_dequant_hof_r22",
    ),
    ("dequant_triton", "large"): SuperoptLaunchConfig(
        num_warps=8,
        num_stages=4,
        block_params=(("BLOCK_SIZE", 1024), ("ring_depth", 4)),
        speedup_vs_stock=2.828,
        source="fp8_dequant_hof_r22",
    ),
    # grouped_mm_moe: best_grouped_mm_moe.json (2.912x observed, 4.454x predicted E=128).
    ("grouped_mm_moe", "default"): SuperoptLaunchConfig(
        num_warps=8,
        num_stages=3,
        block_params=(("BLOCK_M", 128), ("BLOCK_N", 128), ("BLOCK_K", 64), ("GROUP_M", 4), ("route_sort_tile", 256)),
        speedup_vs_stock=2.912,
        source="grouped_mm_moe_hof_r22",
    ),
    # fused_glu: best_fused_glu_lora.json (3.854x observed).
    ("fused_glu", "default"): SuperoptLaunchConfig(
        num_warps=8,
        num_stages=3,
        block_params=(("BLOCK_T", 16), ("BLOCK_I", 256), ("vec_width", 8), ("fuse_residual", 1)),
        speedup_vs_stock=3.854,
        source="fused_glu_lora_hof_r22",
    ),
    # inkling_flex: real modal_b200 record (1.615x) + surrogate top-predicted.
    ("inkling_flex", "near"): SuperoptLaunchConfig(
        num_warps=8,
        num_stages=3,
        block_params=(("BLOCK_M", 64), ("BLOCK_N", 64)),
        speedup_vs_stock=1.615,
        source="modal_b200_r01",
    ),
    ("inkling_flex", "far"): SuperoptLaunchConfig(
        num_warps=16,
        num_stages=2,
        block_params=(("BLOCK_M", 64), ("BLOCK_N", 32)),
        speedup_vs_stock=1.516,
        source="inkling_flex_hof_r22",
    ),
    # softcap_flce: best_softcap_flce.json (41.715x vs unchunked).
    ("softcap_flce", "default"): SuperoptLaunchConfig(
        num_warps=8,
        num_stages=4,
        block_params=(("BLOCK_T", 128), ("BLOCK_V", 256), ("chunk_mem_const", 128)),
        speedup_vs_stock=41.715,
        source="softcap_flce_hof_r22",
    ),
    # mamba2_ssd: best_mamba2_ssd.json (2.097x observed).
    ("mamba2_ssd", "default"): SuperoptLaunchConfig(
        num_warps=8,
        num_stages=4,
        block_params=(("BLOCK_M", 64), ("BLOCK_N", 64), ("BLOCK_K", 64), ("BLOCK_DSTATE", 128)),
        speedup_vs_stock=2.097,
        source="mamba2_ssd_hof_r22",
    ),
}

_HOPPER_TABLE: dict[tuple[str, str], SuperoptLaunchConfig] = {
    ("moe_route_sort", "default"): SuperoptLaunchConfig(
        num_warps=4,
        num_stages=2,
        block_params=(("block_slots", 256),),
        speedup_vs_stock=2.400,
        source="hopper_fallback",
    ),
    ("dequant_triton", "default"): SuperoptLaunchConfig(
        num_warps=4,
        num_stages=2,
        block_params=(("BLOCK_K", 256), ("ROWS", 8)),
        speedup_vs_stock=2.200,
        source="hopper_fallback",
    ),
}

SUPEROPT_CONFIG_TABLE: dict[tuple[str, str, str], SuperoptLaunchConfig] = {
    **{("10.0", k, b): v for (k, b), v in _BLACKWELL_TABLE.items()},
    **{("10.3", k, b): v for (k, b), v in _BLACKWELL_TABLE.items()},
    **{("9.0", k, b): v for (k, b), v in _HOPPER_TABLE.items()},
}


@lru_cache(maxsize=16)
def device_sm_major_minor(device_index: int | None = None) -> str:
    """Return ``'<major>.<minor>'`` for a CUDA device without host sync, or ``'cpu'`` off CUDA."""
    if not torch.cuda.is_available():
        return "cpu"
    major, minor = torch.cuda.get_device_capability(device_index)
    return f"{major}.{minor}"


def route_sort_shape_bucket(n_rows: int, num_local_experts: int) -> str:
    """Map dynamic routing dimensions into one of three static compile-friendly buckets."""
    if n_rows <= 512 and num_local_experts <= 32:
        return "small"
    if num_local_experts >= 128 or n_rows >= 4096:
        return "large"
    return "default"


def lookup_superopt_config(
    kernel_name: str,
    shape_bucket: str = "default",
    *,
    sm_major_minor: str | None = None,
    device: torch.device | None = None,
) -> SuperoptLaunchConfig | None:
    """O(1) static lookup of ``(sm_major_minor, kernel_name, shape_bucket)``; falls back to ``'default'`` bucket."""
    if sm_major_minor is None:
        if device is not None and device.type != "cuda":
            return None
        sm_major_minor = device_sm_major_minor(device.index if device is not None else None)
    cfg = SUPEROPT_CONFIG_TABLE.get((sm_major_minor, kernel_name, shape_bucket))
    if cfg is not None:
        return cfg
    if shape_bucket != "default":
        return SUPEROPT_CONFIG_TABLE.get((sm_major_minor, kernel_name, "default"))
    return None


def triton_launch_kwargs(
    kernel_name: str,
    shape_bucket: str = "default",
    *,
    sm_major_minor: str | None = None,
    device: torch.device | None = None,
) -> dict[str, int]:
    """Return ``{'num_warps': ..., 'num_stages': ...}`` when a static superopt entry applies, else ``{}``."""
    cfg = lookup_superopt_config(kernel_name, shape_bucket, sm_major_minor=sm_major_minor, device=device)
    return cfg.triton_kwargs() if cfg is not None else {}
