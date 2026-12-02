"""Fused Triton dequantization to bf16, bit-identical to the eager path it replaces: one kernel reads the packed
weights and the scales they belong to once and writes the bf16 weights. The block-scaled expert banks (NVFP4 or
MXFP8) go through :func:`~halo.kernels.lowp.quantization.dequantize`, and the streaming loader's FP8-E4M3 weights,
scaled per tensor, per expert or per block, through
:func:`~halo.model_loading.lazy_safetensors.fp8_streaming.dequantize_fp8_tensor`."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

# Output elements per program: a multiple of both formats' block sizes (16, 32) that divides 2304 and 4608.
FUSED_DEQUANT_BLOCK = 256
# Column segments per program of the streaming kernels, a multiple of the 128-column block Halo's FP8 checkpoints scale
# in and wide enough for one cuDNN-free row segment to hide the scale load behind.
STREAM_DEQUANT_BLOCK = 1024
# A kernel reads a module-level value only as a constexpr.
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)


@triton.jit
def _e2m1(code):
    """fp32 value of each e2m1 code (bit 3 the sign): 0, 0.5, 1, 1.5, 2, 3, 4, 6."""
    magnitude = code & 7
    exponent = magnitude >> 1
    mantissa = (magnitude & 1).to(tl.float32)
    value = tl.where(exponent == 0, mantissa * 0.5, (1.0 + mantissa * 0.5) * pow2(exponent - 1))
    # A multiply by the sign, as eager applies it: code 8 is -0.
    return value * tl.where(code >= 8, -1.0, 1.0)


# One binary per ``K``: a one-expert slice hands in a 1-row count or a global scale off 16-byte alignment, and
# neither compiles another.
@triton.jit(do_not_specialize=["rows_per_scale"], do_not_specialize_on_alignment=["global_ptr"])
def _nvfp4_bank_kernel(
    data_ptr, scales_ptr, global_ptr, out_ptr, rows_per_scale, K: tl.constexpr, BLOCK_K: tl.constexpr
):
    """Row ``row`` of ``[E * N, K]``, columns ``[col0, col0 + BLOCK_K)``: low nibble first, a fp8 scale per 16
    elements times the fp32 global scale of the row's group (``rows_per_scale`` rows each, contiguous ``[E, G]``),
    as eager multiplies them."""
    row = tl.program_id(0).to(tl.int64)
    col0 = tl.program_id(1) * BLOCK_K
    packed = tl.load(data_ptr + row * (K // 2) + col0 // 2 + tl.arange(0, BLOCK_K // 2)).to(tl.int32)
    elements = tl.reshape(tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)), [BLOCK_K // 16, 16])
    scales = tl.load(scales_ptr + row * (K // 16) + col0 // 16 + tl.arange(0, BLOCK_K // 16)).to(tl.float32)
    scales = mul_rn(scales, tl.load(global_ptr + row // rows_per_scale))
    out = tl.reshape(mul_rn(elements, scales[:, None]), [BLOCK_K])
    tl.store(out_ptr + row * K + col0 + tl.arange(0, BLOCK_K), out.to(tl.bfloat16))


# A one-expert slice's scales start at a multiple of 8 bytes, off 16-byte alignment at an odd row count.
@triton.jit(do_not_specialize_on_alignment=["scales_ptr"])
def _mxfp8_bank_kernel(data_ptr, scales_ptr, out_ptr, K: tl.constexpr, BLOCK_K: tl.constexpr):
    """Row ``row`` of ``[E * N, K]``: e4m3 elements times an e8m0 power-of-two scale per 32, NaN for code 255."""
    row = tl.program_id(0).to(tl.int64)
    col0 = tl.program_id(1) * BLOCK_K
    elements = tl.load(data_ptr + row * K + col0 + tl.arange(0, BLOCK_K)).to(tl.float32)
    codes = tl.load(scales_ptr + row * (K // 32) + col0 // 32 + tl.arange(0, BLOCK_K // 32)).to(tl.int32)
    scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
    out = tl.reshape(mul_rn(tl.reshape(elements, [BLOCK_K // 32, 32]), scales[:, None]), [BLOCK_K])
    tl.store(out_ptr + row * K + col0 + tl.arange(0, BLOCK_K), out.to(tl.bfloat16))


def supports_fused_dequant(data: torch.Tensor, in_features: int) -> bool:
    """Whether :func:`dequantize_bank_triton` takes a bank of packed ``data`` and ``in_features`` (``K``) columns:
    on CUDA, at ``K`` a multiple of :data:`FUSED_DEQUANT_BLOCK`."""
    return data.is_cuda and in_features % FUSED_DEQUANT_BLOCK == 0


def dequantize_bank_triton(
    data: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor | None, quant_format: str
) -> torch.Tensor:
    """bf16 ``[E, N, K]`` of a bank's contiguous CUDA ``data`` (``[E, N, K/2]`` nibbles or ``[E, N, K]`` e4m3) and
    ``scales`` (one per block along ``K``); NVFP4 takes its ``global_scale``, ``[E]`` or ``[E, G]`` over ``G`` equal
    row groups. Raises off :func:`supports_fused_dequant`."""
    num_experts, rows_per_expert = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if not supports_fused_dequant(data, in_features):
        raise ValueError(
            f"the fused dequant takes a CUDA bank at K a multiple of {FUSED_DEQUANT_BLOCK}, got K={in_features} on "
            f"{data.device}"
        )
    out = torch.empty((num_experts, rows_per_expert, in_features), dtype=torch.bfloat16, device=data.device)
    grid = (num_experts * rows_per_expert, in_features // FUSED_DEQUANT_BLOCK)
    if quant_format == "nvfp4":
        scale_groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        _nvfp4_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous(),
            out,
            rows_per_expert // scale_groups,
            K=in_features,
            BLOCK_K=FUSED_DEQUANT_BLOCK,
        )
    else:
        _mxfp8_bank_kernel[grid](
            data.contiguous(), scales.contiguous(), out, K=in_features, BLOCK_K=FUSED_DEQUANT_BLOCK
        )
    return out


@dataclass(frozen=True)
class RowScale:
    """One fp32 scale shared by ``rows_per_scale`` consecutive rows of a ``[rows, cols]`` FP8 weight: a per-tensor
    scalar (``rows_per_scale == rows``) or a per-expert scale over a fused expert bank."""

    rows: int
    cols: int
    rows_per_scale: int


@dataclass(frozen=True)
class BlockScale:
    """The scale of every element of a ``[rows, cols]`` FP8 weight: ``experts`` banks of ``rows_per_expert`` rows, each
    covered by a ``row_blocks`` x ``col_blocks`` grid of ``block_h`` x ``block_w`` blocks, in that order."""

    rows: int
    cols: int
    rows_per_expert: int
    row_blocks: int
    col_blocks: int
    block_h: int
    block_w: int


# ``cols`` and the row-group sizes are runtime arguments, not constexprs: a checkpoint's weights are many widths, and a
# binary per width is a compile inside a load. A scale slice starts where its expert does, which is not a 16-byte
# boundary at an odd grid size.
@triton.jit(do_not_specialize=["rows_per_scale", "COLS"], do_not_specialize_on_alignment=["scale_ptr"])
def _fp8_row_scale_kernel(
    data_ptr, scale_ptr, out_ptr, rows_per_scale, COLS, BLOCK_C: tl.constexpr, EVEN: tl.constexpr
):
    """Row ``row`` of ``[rows, COLS]``, columns ``[col0, col0 + BLOCK_C)``: its e4m3 byte widened to fp32 and times the
    one scale its row shares, rounded once to bf16."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    offsets = row * COLS + cols
    scale = tl.load(scale_ptr + row // rows_per_scale)
    if EVEN:
        out = mul_rn(tl.load(data_ptr + offsets).to(tl.float32), scale)
        tl.store(out_ptr + offsets, out.to(tl.bfloat16))
    else:
        mask = cols < COLS
        out = mul_rn(tl.load(data_ptr + offsets, mask=mask).to(tl.float32), scale)
        tl.store(out_ptr + offsets, out.to(tl.bfloat16), mask=mask)


@triton.jit(
    do_not_specialize=["rows_per_expert", "row_blocks", "col_blocks", "block_h", "block_w", "COLS"],
    do_not_specialize_on_alignment=["scale_ptr"],
)
def _fp8_block_scale_kernel(
    data_ptr,
    scale_ptr,
    out_ptr,
    rows_per_expert,
    row_blocks,
    col_blocks,
    block_h,
    block_w,
    COLS,
    BLOCK_C: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Row ``row`` of ``[rows, COLS]``, columns ``[col0, col0 + BLOCK_C)``: each element's e4m3 byte times the scale of
    its block of its expert's ``row_blocks`` x ``col_blocks`` grid, rounded once to bf16."""
    row = tl.program_id(0).to(tl.int64)
    # Truncating division: ``row // rows_per_expert`` is the expert bank, the remainder the row inside it.
    within = row % rows_per_expert
    scale_rows = scale_ptr + (row // rows_per_expert) * (row_blocks * col_blocks) + (within // block_h) * col_blocks
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    offsets = row * COLS + cols
    if EVEN:
        out = mul_rn(tl.load(data_ptr + offsets).to(tl.float32), tl.load(scale_rows + cols // block_w))
        tl.store(out_ptr + offsets, out.to(tl.bfloat16))
    else:
        mask = cols < COLS
        scales = tl.load(scale_rows + cols // block_w, mask=mask)
        out = mul_rn(tl.load(data_ptr + offsets, mask=mask).to(tl.float32), scales)
        tl.store(out_ptr + offsets, out.to(tl.bfloat16), mask=mask)


def dequantize_stream_triton(
    weight: torch.Tensor,
    scale: torch.Tensor,
    layout: RowScale | BlockScale,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """bf16 ``weight.shape`` of a contiguous CUDA FP8-E4M3 weight scaled by ``layout``, in one pass that reads each
    byte and the fp32 scale it belongs to and writes the result.

    Bit-identical to widening the weight to fp32, multiplying and rounding once to bf16, as
    :func:`~halo.model_loading.lazy_safetensors.fp8_streaming.dequantize_fp8_tensor` does: the product is IEEE fp32
    (``mul_rn``, subnormals kept) and the narrowing rounds to nearest even.
    """
    if out_dtype != torch.bfloat16:
        raise ValueError(f"the streaming dequant kernel writes bf16, not {out_dtype}")
    if scale.dtype != torch.float32:
        raise ValueError(f"the streaming dequant kernel takes an fp32 scale, not {scale.dtype}")
    if not weight.is_contiguous() or weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"the streaming dequant kernel takes a contiguous e4m3 weight, not {weight.dtype}")
    flat = weight.view(layout.rows, layout.cols)
    out = torch.empty((layout.rows, layout.cols), dtype=out_dtype, device=weight.device)
    grid = (layout.rows, triton.cdiv(layout.cols, STREAM_DEQUANT_BLOCK))
    even = layout.cols % STREAM_DEQUANT_BLOCK == 0
    if isinstance(layout, RowScale):
        _fp8_row_scale_kernel[grid](
            flat,
            scale,
            out,
            layout.rows_per_scale,
            layout.cols,
            BLOCK_C=STREAM_DEQUANT_BLOCK,
            EVEN=even,
        )
    else:
        _fp8_block_scale_kernel[grid](
            flat,
            scale,
            out,
            layout.rows_per_expert,
            layout.row_blocks,
            layout.col_blocks,
            layout.block_h,
            layout.block_w,
            layout.cols,
            BLOCK_C=STREAM_DEQUANT_BLOCK,
            EVEN=even,
        )
    return out.view(weight.shape)


def warm_stream_dequant(device: torch.device | str) -> None:
    """Launch both streaming kernels, once at an even and once at a masked column count, as a kernel's first launch
    compiles it. Called before a load's pipeline rather than from inside it, so no launch in the load compiles."""
    rows, cols = 2, STREAM_DEQUANT_BLOCK
    for width in (cols, cols - 8):
        data = torch.zeros((rows, width), dtype=torch.float8_e4m3fn, device=device)
        dequantize_stream_triton(
            data, torch.ones((1,), dtype=torch.float32, device=device), RowScale(rows, width, rows)
        )
        dequantize_stream_triton(
            data,
            torch.ones((1,), dtype=torch.float32, device=device),
            BlockScale(rows, width, rows, 1, 1, rows, width),
        )
