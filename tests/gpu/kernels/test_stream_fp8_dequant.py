#!/usr/bin/env python
"""The streaming loader's fused FP8-E4M3 dequant equals ``dequantize_fp8_tensor`` bit for bit on a device: a per-tensor
scalar, a per-expert vector and a 2-D and a 3-D block grid, at an even and at a masked column count and on the fp8 edge
values; expert ranges of a bank take the same kernel with their own rows of scales; the gate opens on a device weight
and the warm-up leaves no binary to compile inside a load; and it times the eager chain against the fused kernel."""

import torch

from halo.kernels.lowp.dequant_triton import (
    STREAM_DEQUANT_BLOCK,
    BlockScale,
    RowScale,
    _fp8_block_scale_kernel,
    _fp8_row_scale_kernel,
    dequantize_stream_triton,
    warm_stream_dequant,
)
from halo.model_loading.lazy_safetensors.fp8_streaming import dequantize_fp8_tensor, dequantize_fp8_weight
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# A fused gate/up bank [E, 2M, H] and its down projection [E, H, M], at 4096 columns, and a bank whose last block of
# columns is partial.
BANK = (8192, 4096)
DOWN = (4096, 2048)
MASKED_COLUMNS = (6, 4096 - 8)
# Block sizes Halo's FP8 checkpoints scale in.
BLOCK = (128, 128)


def _edge_weight(rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
    """Random e4m3 with the first bytes set to the format's edges: zero, both signed zeros, the smallest and largest
    magnitudes, a subnormal and NaN."""
    values = torch.randn((rows, cols), device=DEV, generator=generator) * 100
    weight = values.clamp(-448, 448).to(torch.float8_e4m3fn)
    edges = torch.tensor(
        [0.0, -0.0, 2.0**-9, 448.0, -448.0, 2.0**-6, float("nan"), 1.0],
        dtype=torch.float32,
        device=DEV,
    ).to(torch.float8_e4m3fn)
    weight.view(-1)[: edges.numel()] = edges
    return weight


def _bitwise_difference(actual: torch.Tensor, expected: torch.Tensor) -> int:
    assert actual.shape == expected.shape, f"shape {list(actual.shape)} against {list(expected.shape)}"
    return int((actual.view(torch.int16).flatten() != expected.view(torch.int16).flatten()).sum())


def _cases():
    """The four layouts, as a weight, its scale and the layout that should cover it."""
    generator = torch.Generator(device=DEV).manual_seed(0)
    for rows, cols in MASKED_COLUMNS:
        weight = _edge_weight(rows, cols, generator)
        yield f"scalar {rows}x{cols}", weight, torch.tensor(0.375, device=DEV), RowScale(rows, cols, rows)
        grid = (-(-rows // BLOCK[0]), -(-cols // BLOCK[1]))
        scale = (torch.rand(grid, device=DEV, generator=generator) + 0.25).float()
        yield (
            f"block 2-D {rows}x{cols}",
            weight,
            scale,
            BlockScale(rows, cols, rows, grid[0], grid[1], *BLOCK),
        )
    experts, rows, cols = 3, 129, 4096
    bank = _edge_weight(experts * rows, cols, generator).view(experts, rows, cols)
    per_expert = torch.tensor([0.375, 1.5, 2.0**-8], device=DEV)
    yield f"per-expert {experts}x{rows}x{cols}", bank, per_expert, RowScale(experts * rows, cols, rows)
    grid = (-(-rows // BLOCK[0]), -(-cols // BLOCK[1]))
    scale = (torch.rand((experts, *grid), device=DEV, generator=generator) + 0.25).float()
    yield (
        f"block 3-D {experts}x{rows}x{cols}",
        bank,
        scale,
        BlockScale(experts * rows, cols, rows, grid[0], grid[1], *BLOCK),
    )


def check_bitwise() -> None:
    """Every layout the loader accepts, on the fp8 edges and at a masked column count, is bit-identical to the eager
    chain a CPU load runs; a scale moved to another row changes the result, so the comparison is not blind."""
    for name, weight, scale, layout in _cases():
        fused = dequantize_stream_triton(weight, scale, layout)
        eager = dequantize_fp8_tensor(weight, scale, out_dtype=torch.bfloat16)
        differing = _bitwise_difference(fused, eager)
        assert differing == 0, f"{name}: {differing} of {fused.numel()} elements differ from the eager chain"
        control = dequantize_stream_triton(weight, scale * 2, layout)
        assert _bitwise_difference(control, eager) > 0, f"control: {name} decodes alike with its scale doubled"
        log(f"  {name}: bit-identical to eager")


def check_expert_ranges() -> None:
    """The rows one rank owns dequantize against their own scales: an expert range of a bank, taken from a 3-D grid and
    from a per-expert vector, equals the eager chain on exactly those rows."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    experts, rows, cols = 5, 128, 4096
    bank = _edge_weight(experts * rows, cols, generator).view(experts, rows, cols)
    grid = (-(-rows // BLOCK[0]), -(-cols // BLOCK[1]))
    per_expert = (torch.rand(experts, device=DEV, generator=generator) + 0.25).float()
    block = (torch.rand((experts, *grid), device=DEV, generator=generator) + 0.25).float()
    for start, end in ((0, experts), (1, 4), (3, experts), (2, 3), (experts - 1, experts)):
        slices = bank[start:end]
        for name, scale, layout, eager_scale in (
            (
                "per-expert",
                per_expert[start:end],
                RowScale((end - start) * rows, cols, rows),
                per_expert[start:end],
            ),
            (
                "block 3-D",
                block[start:end],
                BlockScale((end - start) * rows, cols, rows, grid[0], grid[1], *BLOCK),
                block[start:end],
            ),
        ):
            fused = dequantize_stream_triton(slices, scale, layout)
            eager = dequantize_fp8_tensor(slices, eager_scale, block_size=None, out_dtype=torch.bfloat16)
            differing = _bitwise_difference(fused, eager)
            assert differing == 0, f"{name} experts [{start}, {end}): {differing} elements differ"
        log(f"  experts [{start}, {end}): bit-identical to eager, both scale layouts")


def check_weight_dispatch() -> None:
    """`dequantize_fp8_weight`, the call the loader makes, takes the fused kernel on a device bf16 weight and returns the
    same bits as the eager chain; a host weight stays on the host path."""
    generator = torch.Generator(device=DEV).manual_seed(2)
    rows, cols = 64, 4096
    weight = _edge_weight(rows, cols, generator)
    scale = torch.tensor(0.375, device=DEV)
    fused = dequantize_fp8_weight(weight, scale, name="proj.weight")
    eager = dequantize_fp8_tensor(weight, scale, name="proj.weight")
    assert _bitwise_difference(fused, eager) == 0, "the device dispatch is not the eager chain's arithmetic"
    grid = (-(-rows // BLOCK[0]), -(-cols // BLOCK[1]))
    block = (torch.rand(grid, device=DEV, generator=generator) + 0.25).float()
    fused = dequantize_fp8_weight(weight, block, block_size=BLOCK, name="proj.weight")
    eager = dequantize_fp8_tensor(weight, block, block_size=BLOCK, name="proj.weight")
    assert _bitwise_difference(fused, eager) == 0, "the block grid on a device is not the eager chain's arithmetic"
    host = dequantize_fp8_weight(weight.to("cpu"), scale.to("cpu"), name="proj.weight")
    host_eager = dequantize_fp8_tensor(weight.to("cpu"), scale.to("cpu"), name="proj.weight")
    assert _bitwise_difference(host, host_eager) == 0, "the host fallback moved"
    log("  dequantize_fp8_weight: device, block grid and host fallback all bit-identical to eager")


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in (_fp8_row_scale_kernel, _fp8_block_scale_kernel))


def check_warm_up_leaves_no_compile() -> None:
    """`warm_stream_dequant` launches both kernels at an even and a masked column count; a load at any width after it
    compiles nothing, which is what keeps a kernel out of a timed pipeline."""
    for kernel in (_fp8_row_scale_kernel, _fp8_block_scale_kernel):
        kernel.device_caches.clear()
    warm_stream_dequant(DEV)
    warmed = _compiled_binaries()
    assert warmed == 4, f"{warmed} binaries after the warm-up, expected one per kernel and column-count kind"
    generator = torch.Generator(device=DEV).manual_seed(3)
    for rows, cols in ((8, STREAM_DEQUANT_BLOCK), (8, STREAM_DEQUANT_BLOCK - 8), (129, 4096), (7, 1000)):
        weight = _edge_weight(rows, cols, generator)
        dequantize_stream_triton(weight, torch.tensor(0.5, device=DEV), RowScale(rows, cols, rows))
        grid = (1, -(-cols // BLOCK[1]))
        dequantize_stream_triton(
            weight,
            torch.rand(grid, device=DEV, generator=generator) + 0.25,
            BlockScale(rows, cols, rows, 1, grid[1], rows, BLOCK[1]),
        )
    after = _compiled_binaries()
    log(f"  [warm-up] {warmed} binaries, {after} after four more widths")
    assert after == warmed, f"{after - warmed} binaries compiled after the warm-up"


def check_speed() -> None:
    """A fused bank at the release's widths: the eager chain (widen to fp32, scale in place, narrow) against the fused
    kernel, one launch, 3 bytes per element where the chain moves 19."""
    generator = torch.Generator(device=DEV).manual_seed(4)
    rows, cols = BANK
    weight = _edge_weight(rows, cols, generator)
    scale = torch.tensor(0.375, device=DEV)

    def eager():
        dequantize_fp8_tensor(weight, scale, out_dtype=torch.bfloat16)

    def fused():
        dequantize_stream_triton(weight, scale, RowScale(rows, cols, rows))

    times = {}
    for name, fn in (("eager", eager), ("fused", fused)):
        assert _bitwise_difference(fused(), eager()) == 0, "the timed sides disagree"
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            fn()
        end.record()
        end.synchronize()
        times[name] = start.elapsed_time(end) / 5
    effective = rows * cols * 3 / 1e9  # one byte read and two written per element
    log(
        f"  [{rows}, {cols}] scalar scale: eager {times['eager']:.2f} ms, fused {times['fused']:.2f} ms "
        f"({effective / times['fused'] * 1e3:.0f} GB/s at 3 bytes per element)"
    )
    assert times["fused"] < times["eager"], "the fused dequant is slower than the eager chain"


@gpu_test_main(exact_world_size=1, prefix="stream_fp8_dequant", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bitwise", check_bitwise)
    record_check(checks, "expert_ranges", check_expert_ranges)
    record_check(checks, "weight_dispatch", check_weight_dispatch)
    record_check(checks, "warm_up_leaves_no_compile", check_warm_up_leaves_no_compile)
    record_check(checks, "speed", check_speed)
    return {"checks": checks}


if __name__ == "__main__":
    run()
