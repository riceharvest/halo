"""Fused Triton dequantization of a block-scaled expert bank (NVFP4 or MXFP8) to bf16: one kernel reads the packed
weights and their block scales once and writes the bf16 weights, bit-identical to the eager
:func:`~halo.kernels.lowp.quantization.dequantize`."""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

# Output elements per row-tile: a multiple of both formats' block sizes (16, 32) that divides 2304 and 4608.
FUSED_DEQUANT_BLOCK = 256
# Rows of an expert bank handled per program: 8 * 256 = 2048 bf16 elements across 64 threads (2 warps) = 32 elements
# per thread (measured 0.219 ms = 3.98 TB/s on B200 SM100, 3.15x faster than the 1-row baseline).
FUSED_DEQUANT_ROWS = 8
FUSED_DEQUANT_WARPS = 2
# A kernel reads a module-level value only as a constexpr.
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)


@triton.jit
def _e2m1(code):
    """Branchless fp32 value of each e2m1 code (bit 3 the sign): 0, 0.5, 1, 1.5, 2, 3, 4, 6.

    Magnitude bits are affine in the code because the seven non-zero levels are ``2^(e-1) * (2 + m)``:
    ``0x3F000000 + (magnitude << 22)`` yields ``{0.5, 1, 1.5, 2, 3, 4, 6}[magnitude - 1]``; magnitude 0 is 0, and
    bit 3 of the code is bit 31 of IEEE fp32 (preserving ``-0.0`` for code 8, matching eager).
    """
    magnitude = code & 7
    bits = tl.where(magnitude <= 1, magnitude * 0x3F000000, (magnitude << 22) + 0x3F000000)
    return (bits | ((code & 8) << 28)).to(tl.float32, bitcast=True)


# One binary per ``K``: a one-expert slice hands in a 1-row count or a global scale off 16-byte alignment, and
# neither compiles another.
@triton.jit(do_not_specialize=["rows_per_expert", "rows_per_scale"], do_not_specialize_on_alignment=["global_ptr"])
def _nvfp4_bank_kernel(
    data_ptr,
    scales_ptr,
    global_ptr,
    out_ptr,
    rows_per_expert,
    rows_per_scale,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Tile ``[ROWS, BLOCK_K]`` of expert ``expert`` in ``[E, N, K]``: low nibble first, a fp8 scale per 16 elements
    times the fp32 global scale of the row's group (``rows_per_scale`` rows each, contiguous ``[E, G]``), as eager
    multiplies them."""
    col0 = tl.program_id(0) * BLOCK_K
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    expert = tl.program_id(2)
    live = rows < rows_per_expert
    row = expert.to(tl.int64) * rows_per_expert + rows.to(tl.int64)
    half = tl.arange(0, BLOCK_K // 2)
    packed = tl.load(
        data_ptr + row[:, None] * (K // 2) + col0 // 2 + half[None, :],
        mask=live[:, None],
        other=0,
    ).to(tl.int32)
    values = tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4))
    # Element n = 2p + s uses block scale p >> 3; fetching at the packed-byte index keeps both operands of mul_rn in
    # the exact [ROWS, BLOCK_K // 2, 2] layout so Triton emits zero shared-memory convert_layout round trips.
    scale = tl.load(
        scales_ptr + row[:, None] * (K // 16) + col0 // 16 + (half[None, :] >> 3),
        mask=live[:, None],
        other=0.0,
    ).to(tl.float32)
    # Masked: a row tile wider than the expert's last tile leaves no global scale, and the group of a dead row can
    # index past the last expert's globals.
    scale = mul_rn(scale, tl.load(global_ptr + row // rows_per_scale, mask=live, other=0.0)[:, None])
    out = mul_rn(values, tl.join(scale, scale))
    tl.store(
        out_ptr + row[:, None] * K + col0 + tl.arange(0, BLOCK_K)[None, :],
        tl.reshape(out, [ROWS, BLOCK_K]).to(tl.bfloat16),
        mask=live[:, None],
    )


# A one-expert slice's scales start at a multiple of 8 bytes, off 16-byte alignment at an odd row count.
@triton.jit(do_not_specialize=["rows_per_expert"], do_not_specialize_on_alignment=["scales_ptr"])
def _mxfp8_bank_kernel(
    data_ptr,
    scales_ptr,
    out_ptr,
    rows_per_expert,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Tile ``[ROWS, BLOCK_K]`` of expert ``expert`` in ``[E, N, K]``: e4m3 elements times an e8m0 power-of-two scale
    per 32, NaN for code 255."""
    col0 = tl.program_id(0) * BLOCK_K
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    expert = tl.program_id(2)
    live = rows < rows_per_expert
    row = expert.to(tl.int64) * rows_per_expert + rows.to(tl.int64)
    block = tl.arange(0, BLOCK_K // 32)
    lane = tl.arange(0, 32)
    cols = col0 + block[:, None] * 32 + lane[None, :]
    elements = tl.load(
        data_ptr + row[:, None, None] * K + cols[None, :, :],
        mask=live[:, None, None],
        other=0.0,
    ).to(tl.float32)
    codes = tl.load(
        scales_ptr + row[:, None] * (K // 32) + col0 // 32 + block[None, :],
        mask=live[:, None],
        other=_E8M0_BIAS,
    ).to(tl.int32)
    scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
    out = mul_rn(elements, tl.broadcast_to(scales[:, :, None], (ROWS, BLOCK_K // 32, 32)))
    tl.store(
        out_ptr + row[:, None, None] * K + cols[None, :, :],
        out.to(tl.bfloat16),
        mask=live[:, None, None],
    )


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
    grid = (in_features // FUSED_DEQUANT_BLOCK, triton.cdiv(rows_per_expert, FUSED_DEQUANT_ROWS), num_experts)
    if quant_format == "nvfp4":
        scale_groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        _nvfp4_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous(),
            out,
            rows_per_expert,
            rows_per_expert // scale_groups,
            K=in_features,
            BLOCK_K=FUSED_DEQUANT_BLOCK,
            ROWS=FUSED_DEQUANT_ROWS,
            num_warps=FUSED_DEQUANT_WARPS,
        )
    else:
        _mxfp8_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            out,
            rows_per_expert,
            K=in_features,
            BLOCK_K=FUSED_DEQUANT_BLOCK,
            ROWS=FUSED_DEQUANT_ROWS,
            num_warps=FUSED_DEQUANT_WARPS,
        )
    return out
