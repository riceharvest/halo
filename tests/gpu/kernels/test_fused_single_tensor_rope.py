#!/usr/bin/env python
"""The single-tensor RoPE kernel matches eager on a GPU, forward and backward.

``halo/kernels/fused_rope.py`` serves the families whose rotary takes one tensor at a
time (Gemma 4's ``apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim)``); Triton's
interpreter, running the CPU suite, stands in for bf16 there. This test is the GPU
measurement: parity against the eager definition and the cost of one fused launch
against the five eager kernels per call.
"""

import time

import torch

from halo.kernels.fused_rope import fused_rope_apply, rope_decline_reason
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

SEED = 7
# Gemma 4 26B A4B attention-adjacent: 8 heads of 64.
BATCH, SEQ, HEADS, HEAD_DIM = 2, 512, 8, 64
# bf16 storage rounding against the fp32 rotation; budget one ulp-class of the range.
TOL_BF16 = 5e-2
TOL_FP32 = 1e-4


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def eager(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.unsqueeze(2)) + (rotate_half(x) * sin.unsqueeze(2))


def _planes(dtype):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(SEED)
    x = torch.randn(BATCH, SEQ, HEADS, HEAD_DIM, generator=generator, device=device, dtype=dtype)
    cos = torch.randn(BATCH, SEQ, HEAD_DIM, generator=generator, device=device, dtype=dtype)
    sin = torch.randn(BATCH, SEQ, HEAD_DIM, generator=generator, device=device, dtype=dtype)
    return x, cos, sin


def _check_matches_eager(dtype, tol) -> None:
    x, cos, sin = _planes(dtype)
    assert rope_decline_reason(x, cos, sin, 2) is None, "the fused path declines its own production shape"
    eager_x = x.detach().to(torch.float32).requires_grad_(True)
    eager_out = eager(eager_x, cos.detach().float(), sin.detach().float())
    upstream = torch.randn_like(eager_out)
    eager_dx = torch.autograd.grad(eager_out, eager_x, upstream)[0]

    fused_x = x.detach().requires_grad_(True)
    fused_out = fused_rope_apply(fused_x, cos, sin, 2)
    fused_dx = torch.autograd.grad(fused_out, fused_x, upstream.to(dtype))[0]

    fwd, bwd = max_abs_rel_err(fused_out, eager_out), max_abs_rel_err(fused_dx, eager_dx)
    log(f"  dtype={dtype} fwd={fwd:.1e} bwd={bwd:.1e}")
    assert fwd < tol and bwd < tol, f"fused RoPE exceeds {tol:.0e} in {dtype} (fwd={fwd:.1e} bwd={bwd:.1e})"


def _check_cost(dtype) -> None:
    x, cos, sin = _planes(dtype)

    def bench(fn) -> float:
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(100):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / 100 * 1e3

    eager_ms = bench(lambda: eager(x, cos, sin))
    fused_ms = bench(lambda: fused_rope_apply(x, cos, sin, 2))
    log(f"  dtype={dtype} eager={eager_ms:.3f}ms fused={fused_ms:.3f}ms speedup={eager_ms / fused_ms:.2f}x")
    assert fused_ms < eager_ms, f"the fused launch is not cheaper than eager ({fused_ms:.3f}ms vs {eager_ms:.3f}ms)"


@gpu_test_main(min_world_size=1, prefix="test_fused_single_tensor_rope")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    log("\n--- fused single-tensor RoPE vs eager ---")
    record_check(checks, "fp32_matches_eager", lambda: _check_matches_eager(torch.float32, TOL_FP32))
    record_check(checks, "bf16_matches_eager", lambda: _check_matches_eager(torch.bfloat16, TOL_BF16))
    record_check(checks, "fused_cheaper_than_eager", lambda: _check_cost(torch.bfloat16))
    return {"checks": checks}


if __name__ == "__main__":
    run()
