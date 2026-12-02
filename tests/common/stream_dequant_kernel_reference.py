"""The streaming FP8-E4M3 dequant kernels (``dequantize_stream_triton`` and the two kernels behind it) as Triton's
interpreter runs them on CPU, against the eager path the loader rounds with, written out. Imported only by a process
that set ``TRITON_INTERPRET=1`` before Triton loaded."""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp import dequant_triton
from halo.kernels.lowp.dequant_triton import BlockScale, RowScale
from halo.model_loading.lazy_safetensors.fp8_streaming import dequantize_fp8_tensor


@triton.jit
def _multiply(a, b):
    """``mul_rn`` without its inline PTX, which the interpreter cannot run; on normal fp32 values they agree."""
    return (a * b).to(tl.float32)


def _truncated(exact: torch.Tensor) -> torch.Tensor:
    """``exact`` fp32 as the bf16 bits of its high half, which is how the interpreter's store narrows: the kernel's
    arithmetic is what this compares, not the rounding mode a GPU store adds."""
    return (exact.contiguous().view(torch.int32) >> 16).to(torch.int16)


def _weight(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=generator) * 8).to(torch.float8_e4m3fn)


def interpreted_stream_findings() -> list[str]:
    """Empty when both kernels decode every case — a per-tensor scalar and a per-expert vector at an even and at a
    masked column count, a 2-D block grid over a tail, and a 3-D one — to the eager path's arithmetic, and a scale
    read from the wrong place changes the result."""
    dequant_triton.mul_rn = _multiply
    findings = []

    scalar_cases = ((6, 1024, 0.375), (6, 1000, 1.5))
    for seed, (rows, cols, factor) in enumerate(scalar_cases):
        weight = _weight((rows, cols), seed)
        scale = torch.tensor(factor, dtype=torch.float32)
        decoded = dequant_triton.dequantize_stream_triton(weight, scale, RowScale(rows, cols, rows))
        expected = _truncated(dequantize_fp8_tensor(weight, scale, out_dtype=torch.float32))
        differing = int((decoded.view(torch.int16) != expected).sum())
        if differing:
            findings.append(f"scalar {rows}x{cols}: {differing} elements differ")
        shifted = dequant_triton.dequantize_stream_triton(weight, scale * 2, RowScale(rows, cols, rows))
        if torch.equal(shifted.view(torch.int16), expected):
            findings.append(f"control: {rows}x{cols} decodes alike with its scale doubled")

    experts, rows, cols = 3, 4, 1024
    weight = _weight((experts, rows, cols), 7)
    scale = torch.tensor([0.375, 1.5, 0.25], dtype=torch.float32)
    decoded = dequant_triton.dequantize_stream_triton(weight, scale, RowScale(experts * rows, cols, rows))
    expected = _truncated(dequantize_fp8_tensor(weight, scale, out_dtype=torch.float32))
    differing = int((decoded.view(torch.int16) != expected.view(torch.int16)).sum())
    if differing:
        findings.append(f"per-expert {experts}x{rows}x{cols}: {differing} elements differ")
    first_only = _truncated(dequantize_fp8_tensor(weight, scale[:1], out_dtype=torch.float32))
    if torch.equal(decoded.view(torch.int16), first_only.view(torch.int16)):
        findings.append("control: every expert decodes alike from the first expert's scale")

    for shape, block, seed in (((200, 1000), (128, 128), 3), ((2, 130, 1024), (128, 128), 4)):
        weight = _weight(shape, seed)
        blocks = tuple(-(-extent // size) for extent, size in zip(shape[-2:], block, strict=True))
        grid = blocks if len(shape) == 2 else (shape[0], *blocks)
        generator = torch.Generator().manual_seed(seed)
        scale = torch.rand(grid, generator=generator) + 0.25
        experts = 1 if len(shape) == 2 else shape[0]
        rows_per_expert = shape[-2]
        layout = BlockScale(
            experts * rows_per_expert,
            shape[-1],
            rows_per_expert,
            blocks[0],
            blocks[1],
            block[0],
            block[1],
        )
        decoded = dequant_triton.dequantize_stream_triton(weight, scale, layout)
        expected = _truncated(dequantize_fp8_tensor(weight, scale, block_size=block, out_dtype=torch.float32))
        differing = int((decoded.view(torch.int16) != expected.view(torch.int16)).sum())
        if differing:
            findings.append(f"block {list(shape)} at {list(block)}: {differing} elements differ")
        rotated = torch.roll(scale, 1, dims=-1)
        if torch.equal(
            dequant_triton.dequantize_stream_triton(weight, rotated, layout).view(torch.int16),
            decoded.view(torch.int16),
        ):
            findings.append(f"control: {list(shape)} decodes alike with its block scales rotated")

    return findings
