#!/usr/bin/env python
"""The wide-head causal kernel on the GPU: its forward and every gradient against PyTorch's attention at Gemma 4's
global geometry and at a GQA ratio of eight, on a causal and a document-masked call, and that the load-time warm-up
leaves a later length nothing to compile.
"""

import torch

from halo.kernels.flash_d512 import (
    compiled_variants,
    warm_wide_head_causal_kernels,
    wide_head_causal_attention,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# (query heads, K/V heads, head width): Gemma 4 26B-A4B's global layer, that ratio at half the width, and a narrow one.
LAYOUTS = ((16, 2, 512), (8, 1, 256), (4, 2, 64))
# A row over one query tile and one off the tile edge, so the loop's second pass and the masked rows both run.
TOKENS = (256, 517)
# bf16 operands with the probabilities stored at that width for P@V, as FlashAttention stores them.
OUTPUT_TOLERANCE = 3e-2
GRADIENT_TOLERANCE = 6e-2


def document_mask(tokens: int, device: torch.device) -> torch.Tensor:
    """``[1, 1, tokens, tokens]``: two documents per row, each a causal prefix of itself."""
    half = tokens // 2
    positions = torch.arange(tokens, device=device)
    document = positions >= half
    causal = positions[None, :] <= positions[:, None]
    return (causal & (document[None, :] == document[:, None]))[None, None]


def operands(heads: int, kv_heads: int, tokens: int, head_dim: int, *, masked: bool, seed: int = 0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shapes = ((1, heads, tokens, head_dim), (1, kv_heads, tokens, head_dim))
    query, key, value = (
        torch.randn(shape, generator=generator).to(device="cuda", dtype=torch.bfloat16)
        for shape in (shapes[0], *shapes)
    )
    mask = document_mask(tokens, query.device) if masked else None
    for tensor in (query, key, value):
        tensor.requires_grad_(True)
    return query, key, value, mask


def reference_attention(query, key, value, mask, scale) -> torch.Tensor:
    """PyTorch's attention over the same operands upcast to fp64, so the comparison is the kernel's own error."""
    group = query.shape[1] // key.shape[1]
    repeated = [t.double().repeat_interleave(group, dim=1) for t in (key, value)]
    kwargs = {} if mask is None else {"attn_mask": mask}
    return torch.nn.functional.scaled_dot_product_attention(
        query.double(), repeated[0], repeated[1], is_causal=mask is None, scale=scale, **kwargs
    )


def check_layout(heads: int, kv_heads: int, head_dim: int, tokens: int, *, masked: bool) -> None:
    scale = head_dim**-0.5
    name = f"heads={heads} kv_heads={kv_heads} head_dim={head_dim} tokens={tokens} masked={masked}"
    query, key, value, mask = operands(heads, kv_heads, tokens, head_dim, masked=masked)
    out = wide_head_causal_attention(query, key, value, mask, scale)
    expected = reference_attention(query, key, value, mask, scale)
    output_error = fro_rel_err(out.transpose(1, 2), expected)
    assert output_error < OUTPUT_TOLERANCE, f"{name}: the output is {output_error:.2e} off fp64's"
    upstream = torch.linspace(-1.0, 1.0, out.numel(), device=out.device, dtype=out.dtype).reshape(out.shape)
    grads = torch.autograd.grad(out, (query, key, value), upstream)
    expected_grads = torch.autograd.grad(expected, (query, key, value), upstream.double().transpose(1, 2))
    for label, actual, wanted in zip(("dQ", "dK", "dV"), grads, expected_grads, strict=True):
        error = fro_rel_err(actual, wanted)
        assert error < GRADIENT_TOLERANCE, f"{name}: {label} is {error:.2e} off fp64's"


def test_every_layout_matches_pytorch_attention():
    for heads, kv_heads, head_dim in LAYOUTS:
        for tokens in TOKENS:
            for masked in (False, True):
                check_layout(heads, kv_heads, head_dim, tokens, masked=masked)


def test_the_warm_up_leaves_a_later_row_nothing_to_compile():
    """A length never selects a binary, so a warm-up at one row covers the next: a compile here would stall every peer
    at the next collective in a real run."""
    heads, kv_heads, head_dim = LAYOUTS[0]
    warm_wide_head_causal_kernels(torch.device("cuda"), torch.bfloat16, heads, kv_heads, head_dim)
    warmed = compiled_variants()
    for tokens in TOKENS:
        for masked in (False, True):
            query, key, value, mask = operands(heads, kv_heads, tokens, head_dim, masked=masked)
            wide_head_causal_attention(query, key, value, mask, head_dim**-0.5).sum().backward()
    assert compiled_variants() == warmed, "a call past the warm-up compiled a variant of its own"


def test_a_second_backward_returns_the_same_key_and_value_gradients():
    """The key pass owns a key tile's dK and dV outright, so two backwards over the same operands agree bit for bit.
    An fp32 atomic into a shared dK or dV -- which is what the pass did while one program per query tile added its
    share -- leaves the last bit to whichever program arrived last, and `full_determinism` no replay to stand on."""
    heads, kv_heads, head_dim = LAYOUTS[0]
    for tokens in TOKENS:
        for masked in (False, True):
            query, key, value, mask = operands(heads, kv_heads, tokens, head_dim, masked=masked)
            upstream = torch.linspace(-1.0, 1.0, query.numel(), device="cuda", dtype=torch.bfloat16)
            upstream = upstream.reshape(1, tokens, heads, head_dim)
            grads = []
            for _ in range(2):
                again = wide_head_causal_attention(query, key, value, mask, head_dim**-0.5)
                grads.append(torch.autograd.grad(again, (query, key, value), upstream))
            for label, first, second in zip(("dQ", "dK", "dV"), grads[0], grads[1], strict=True):
                assert torch.equal(first, second), (
                    f"heads={heads} kv_heads={kv_heads} tokens={tokens} masked={masked}: {label} is not the same "
                    f"tensor twice, so the backward is not repeatable"
                )


@gpu_test_main()
def run(_ctx):
    checks: dict[str, bool] = {}
    record_check(checks, "attention_and_gradients", test_every_layout_matches_pytorch_attention)
    record_check(checks, "backward_is_repeatable", test_a_second_backward_returns_the_same_key_and_value_gradients)
    record_check(checks, "warm_up_covers_later_rows", test_the_warm_up_leaves_a_later_row_nothing_to_compile)
    return {"checks": checks}


if __name__ == "__main__":
    run()
