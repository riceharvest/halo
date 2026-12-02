"""On-the-fly streaming FP8 -> BF16/FP32 dequantization for Halo's lazy safetensors loader.

Supports both:
- Static per-tensor and per-expert FP8 (e.g. ``mistralai/Mistral-Small-4-119B-2603``: ``fp8-e4m3`` weights with
  co-located ``<name>_scale_inv`` scalars or 1-D per-expert scales for 3-D fused expert banks), and
- Block-scaled FP8 (2-D or 3-D weights with ``weight_block_size`` and per-block ``<name>_scale_inv`` grids).

Eliminates the offline FP8 -> BF16 disk conversion (~19 min / ~450 GiB for Mistral Small 4 119B) and, on CUDA,
overlaps CPU safetensors reads into pinned host memory with asynchronous H2D transfers and GPU-side dequantization.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch

from halo.env import env_flag, parse_flag
from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX

FP8_SCALE_SUFFIX = SCALE_SUFFIX
FP8_SIDECAR_SUFFIXES = (FP8_SCALE_SUFFIX, "_activation_scale", ".activation_scale")
FP8_SIDECAR_IGNORE_PATTERNS = (r"_scale_inv$", r"_activation_scale$", r"\.activation_scale$")


def is_fp8_sidecar_key(key: str) -> bool:
    """Whether ``key`` is an FP8 quantization sidecar (weight scale or static activation scale)."""
    return key.endswith(FP8_SIDECAR_SUFFIXES)


def is_fp8_tensor(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is a 1-byte floating-point (FP8) tensor."""
    return tensor.is_floating_point() and tensor.element_size() == 1


def streaming_fp8_env_override() -> bool | None:
    """Explicit ``HALO_STREAMING_FP8_LOAD`` boolean override, or ``None`` when unset."""
    raw = os.environ.get("HALO_STREAMING_FP8_LOAD")
    if raw is None or not raw.strip():
        return None
    return parse_flag(raw)


def streaming_fp8_enabled(*, default: bool = True) -> bool:
    """Whether streaming FP8 dequantization is enabled (controlled by ``HALO_STREAMING_FP8_LOAD``)."""
    return env_flag("HALO_STREAMING_FP8_LOAD", default=default)


def async_h2d_enabled() -> bool:
    """Whether CUDA pinned-memory async H2D prefetching is enabled for streaming weight loads."""
    return env_flag("HALO_STREAMING_FP8_ASYNC_H2D", default=True)


def extract_fp8_quant_config(config: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return the FP8 ``quantization_config`` dict from a raw ``config.json`` (root or ``text_config``), or ``None``."""
    if not isinstance(config, dict):
        return None
    for container in (config, config.get("text_config")):
        if not isinstance(container, dict):
            continue
        quant = container.get("quantization_config")
        if isinstance(quant, dict) and quant.get("quant_method") == "fp8" and quant.get("fmt", "e4m3") == "e4m3":
            return quant
    return None


def parse_fp8_block_size(quant_config: dict[str, Any] | None) -> tuple[int, int] | None:
    """Parse ``weight_block_size: [rows, cols]`` from an FP8 ``quantization_config``, or ``None`` for static FP8."""
    if not isinstance(quant_config, dict):
        return None
    block = quant_config.get("weight_block_size")
    if block is None:
        return None
    if len(block) != 2:
        raise ValueError(f"Unsupported FP8 weight_block_size={block!r}; expected a 2-element [rows, cols] grid.")
    block_rows, block_cols = int(block[0]), int(block[1])
    if block_rows <= 0 or block_cols <= 0:
        raise ValueError(f"Invalid FP8 weight_block_size={block!r}; block dimensions must be positive.")
    return block_rows, block_cols


def _dequantize_block_2d(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_shape: tuple[int, int],
    name: str,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    rows, cols = weight.shape
    block_rows, block_cols = block_shape
    grid_rows = math.ceil(rows / block_rows)
    grid_cols = math.ceil(cols / block_cols)
    if tuple(scale_inv.shape) != (grid_rows, grid_cols):
        raise ValueError(
            f"{name}: FP8 scale grid {tuple(scale_inv.shape)} does not match "
            f"ceil({rows}/{block_rows}) x ceil({cols}/{block_cols}) = {(grid_rows, grid_cols)}"
        )
    if rows % block_rows == 0 and cols % block_cols == 0:
        # Exact divisible fast path: broadcast without allocating an expanded [rows, cols] scale buffer.
        # IEEE-754 elementwise fp32 multiply + cast is bit-identical to repeat_interleave.
        dequant = weight.float().view(grid_rows, block_rows, grid_cols, block_cols) * scale_inv.float()[:, None, :, None]
        return dequant.reshape(rows, cols).to(out_dtype)
    scales = scale_inv.float().repeat_interleave(block_rows, dim=0)[:rows]
    scales = scales.repeat_interleave(block_cols, dim=1)[:, :cols]
    return (weight.float() * scales).to(out_dtype)


def _dequantize_block_3d(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_shape: tuple[int, int],
    name: str,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    experts, rows, cols = weight.shape
    block_rows, block_cols = block_shape
    grid_rows = math.ceil(rows / block_rows)
    grid_cols = math.ceil(cols / block_cols)
    if tuple(scale_inv.shape) != (experts, grid_rows, grid_cols):
        raise ValueError(
            f"{name}: 3-D FP8 scale grid {tuple(scale_inv.shape)} does not match "
            f"({experts}, ceil({rows}/{block_rows}), ceil({cols}/{block_cols})) = {(experts, grid_rows, grid_cols)}"
        )
    if rows % block_rows == 0 and cols % block_cols == 0:
        dequant = (
            weight.float().view(experts, grid_rows, block_rows, grid_cols, block_cols)
            * scale_inv.float()[:, :, None, :, None]
        )
        return dequant.reshape(experts, rows, cols).to(out_dtype)
    scales = scale_inv.float().repeat_interleave(block_rows, dim=1)[:, :rows, :]
    scales = scales.repeat_interleave(block_cols, dim=2)[:, :, :cols]
    return (weight.float() * scales).to(out_dtype)


def _infer_block_size(rows: int, cols: int, grid_rows: int, grid_cols: int) -> tuple[int, int] | None:
    """Infer exact block size when ``weight_block_size`` was not passed explicitly and dims divide evenly."""
    if grid_rows <= 0 or grid_cols <= 0:
        return None
    if rows % grid_rows == 0 and cols % grid_cols == 0:
        return rows // grid_rows, cols // grid_cols
    return None


def dequantize_fp8_tensor(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: tuple[int, int] | None = None,
    name: str = "",
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize an FP8-E4M3 weight tensor with its ``_scale_inv`` tensor in fp32, rounding once to ``out_dtype``.

    Produces output bit-identical to :mod:`halo.checkpoint.tools.fp8_dequant` for:
    - per-tensor scalar scale (any weight rank),
    - per-expert 1-D scale on a 3-D fused expert bank ``[E, ...]``,
    - 2-D block-scaled weights ``[R, C]`` with ``[ceil(R/br), ceil(C/bc)]`` scales,
    - 3-D block-scaled expert banks ``[E, R, C]`` with ``[E, ceil(R/br), ceil(C/bc)]`` scales.
    """
    if scale_inv.numel() == 1:
        return (weight.float() * scale_inv.squeeze().float()).to(out_dtype)

    if weight.dim() == 3:
        squeezed = scale_inv.squeeze()
        if squeezed.dim() == 1 and squeezed.shape[0] == weight.shape[0]:
            return (weight.float() * squeezed.float().view(-1, 1, 1)).to(out_dtype)
        if scale_inv.dim() == 3 and scale_inv.shape[0] == weight.shape[0]:
            resolved_block = block_size or _infer_block_size(
                weight.shape[1], weight.shape[2], scale_inv.shape[1], scale_inv.shape[2]
            )
            if resolved_block is not None:
                return _dequantize_block_3d(weight, scale_inv, resolved_block, name, out_dtype)

    if weight.dim() == 2 and scale_inv.dim() == 2:
        resolved_block = block_size or _infer_block_size(
            weight.shape[0], weight.shape[1], scale_inv.shape[0], scale_inv.shape[1]
        )
        if resolved_block is not None:
            return _dequantize_block_2d(weight, scale_inv, resolved_block, name, out_dtype)

    raise ValueError(
        f"Unsupported FP8 scale layout for {name or '<tensor>'}: "
        f"weight={tuple(weight.shape)}, scale={tuple(scale_inv.shape)}, block_size={block_size}"
    )


def slice_scale_for_expert_shard(
    scale_slice: Any,
    scale_key: str,
    *,
    shard_dim: int,
    shard_start: int,
    shard_end: int,
    shard_total: int,
) -> torch.Tensor:
    """Read an FP8 ``_scale_inv`` slice matching an ``EXPERT_SHARD`` weight read.

    A scalar scale (1 element) applies to the whole expert bank and is read whole; a per-expert scale whose
    ``shard_dim`` spans the global expert count is sliced to ``[shard_start:shard_end]``.
    """
    shape = tuple(scale_slice.get_shape())
    if math.prod(shape) == 1:
        return scale_slice[...]
    if shard_dim < len(shape) and (not shard_total or shape[shard_dim] == shard_total):
        idx = [slice(None)] * len(shape)
        idx[shard_dim] = slice(shard_start, shard_end)
        return scale_slice[tuple(idx)]
    raise RuntimeError(
        f"Lazy load: FP8 scale key {scale_key!r} has shape {shape}, which is neither a scalar nor "
        f"aligned with shard_dim={shard_dim} (expected {shard_total} experts)."
    )


class AsyncPinnedPrefetcher:
    """Single-worker double-buffered CPU safetensors prefetcher with pinned host staging for CUDA H2D overlap."""

    def __init__(self, pin_memory: bool = True) -> None:
        self._pin_memory = pin_memory
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="halo-fp8-prefetch")

    def submit(self, fn: Callable[[], tuple[torch.Tensor, torch.Tensor | None]]) -> Future:
        def _load_and_pin() -> tuple[torch.Tensor, torch.Tensor | None]:
            weight, scale = fn()
            if self._pin_memory:
                if weight.device.type == "cpu":
                    weight = weight.pin_memory()
                if scale is not None and scale.device.type == "cpu":
                    scale = scale.pin_memory()
            return weight, scale

        return self._pool.submit(_load_and_pin)

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def __enter__(self) -> AsyncPinnedPrefetcher:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
