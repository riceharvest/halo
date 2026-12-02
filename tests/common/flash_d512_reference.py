"""The wide-head causal kernel's oracle: its own tile schedule replayed in fp64, against PyTorch's attention and the
gradients autograd gives it. The kernel itself runs under Triton's interpreter in a fresh process, which a launch
rebinds process-global state for."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.flash_d512 import chunk_width, wide_head_causal_attention

# This Triton's interpreter turns a ``range()`` bound into an ``int()`` of a 1-element array, which numpy 2 refuses; the
# shim restores that conversion, so a runtime loop bound runs here as it does in the image's build.
INTERPRETER_SHIM = """
import numpy as np
from triton.runtime import interpreter as _interpreter
_original_patch_lang_tensor = _interpreter._patch_lang_tensor
def _patch_lang_tensor(tensor, scope):
    _original_patch_lang_tensor(tensor, scope)
    scope.set_attr(tensor, "__index__", lambda self: int(np.asarray(self.handle.data).reshape(-1)[0]))
_interpreter._patch_lang_tensor = _patch_lang_tensor
"""

# (batch, heads, kv heads, tokens, head dim, scale, masked, dtype). fp32 throughout: this host's interpreter feeds a
# bf16 tile through numpy, which has no such dtype, and a plain bf16 ``tl.dot`` comes back at 1e10. fp32 is the stricter
# comparison anyway, its bound being the tighter one; the bf16 path differs only in the dtype P@V is cast to, which the
# GPU leg under ``tests/gpu`` and the run itself cover.
CASES = (
    (1, 1, 1, 40, 64, 0.125, False, torch.float32),
    (1, 1, 1, 40, 64, 0.125, True, torch.float32),
    (1, 1, 1, 33, 64, 0.25, False, torch.float32),
)
# The same two calls over eight query heads to one K/V head, Gemma 4's ratio: one program per query head, which an
# interpreter that mis-addresses a masked head-strided tile cannot run (``head_stride_findings`` says so).
GQA_CASES = (
    (1, 8, 1, 40, 64, 0.125, False, torch.float32),
    (1, 8, 1, 40, 64, 0.125, True, torch.float32),
)


def _case_tensors(case, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    batch, heads, kv_heads, tokens, dim, _scale, masked, dtype = case
    generator = torch.Generator().manual_seed(seed)
    query = torch.randn(batch, heads, tokens, dim, generator=generator, dtype=torch.float64).to(dtype)
    key = torch.randn(batch, kv_heads, tokens, dim, generator=generator, dtype=torch.float64).to(dtype)
    value = torch.randn(batch, kv_heads, tokens, dim, generator=generator, dtype=torch.float64).to(dtype)
    return query, key, value, documents(batch, tokens) if masked else None


def documents(batch: int, tokens: int) -> torch.Tensor:
    """A ``[batch, 1, tokens, tokens]`` bool mask: two documents per row, each a causal prefix of itself."""
    half = tokens // 2
    positions = torch.arange(tokens)
    document = positions >= half
    causal = positions[None, :] <= positions[:, None]
    mask = causal & (document[None, :] == document[:, None])
    return mask[None, None].expand(batch, 1, tokens, tokens).contiguous()


def pytorch_attention(query, key, value, mask, scale) -> torch.Tensor:
    """``[batch, heads, tokens, dim]`` from PyTorch's own attention, with the K/V heads repeated over the query groups."""
    group = query.shape[1] // key.shape[1]
    repeated_key, repeated_value = (t.repeat_interleave(group, dim=1) for t in (key, value))
    kwargs = {} if mask is None else {"attn_mask": mask}
    return torch.nn.functional.scaled_dot_product_attention(
        query, repeated_key, repeated_value, is_causal=mask is None, scale=scale, **kwargs
    )


def chunked_output(query, key, value, mask, scale, rows: int, keys: int) -> torch.Tensor:
    """The kernel's schedule in fp64, tile for tile: ``QK^T`` accumulates one ``rows x keys`` tile over the head's
    chunks, the softmax runs online, and ``P@V`` accumulates one ``rows x chunk`` tile per chunk. A causal call ends at
    its own last row; a masked one walks every key tile."""
    batch, heads, tokens, dim = query.shape
    group = heads // key.shape[1]
    chunk = chunk_width(dim)
    output = torch.zeros(batch, heads, tokens, dim, dtype=torch.float64)
    for batch_index in range(batch):
        for head in range(heads):
            kv_head = head // group
            for block in range(-(-tokens // rows)):
                tile_rows = torch.arange(block * rows, (block + 1) * rows)
                in_rows = tile_rows < tokens
                running_max = torch.full((rows,), -1.0e30, dtype=torch.float64)
                running_sum = torch.zeros(rows, dtype=torch.float64)
                accumulators = [torch.zeros(rows, chunk, dtype=torch.float64) for _ in range(dim // chunk)]
                end = tokens if mask is not None else (block + 1) * rows
                for start in range(0, end, keys):
                    tile_keys = torch.arange(start, start + keys)
                    in_keys = tile_keys < tokens
                    if mask is not None:
                        allowed = mask[batch_index, 0][tile_rows.clamp(max=tokens - 1)][
                            :, tile_keys.clamp(max=tokens - 1)
                        ]
                        allowed = allowed & in_keys[None, :] & in_rows[:, None]
                    else:
                        allowed = in_keys[None, :] & (tile_keys[None, :] <= tile_rows[:, None]) & in_rows[:, None]
                    scores = torch.zeros(rows, keys, dtype=torch.float64)
                    for part in range(dim // chunk):
                        dims = torch.arange(part * chunk, (part + 1) * chunk)
                        query_tile = query[batch_index, head][tile_rows.clamp(max=tokens - 1)][:, dims].double()
                        key_tile = key[batch_index, kv_head][tile_keys.clamp(max=tokens - 1)][:, dims].double()
                        query_tile = query_tile * in_rows[:, None]
                        key_tile = key_tile * in_keys[:, None]
                        scores = scores + query_tile @ key_tile.T
                    scaled = scores * scale
                    masked_scores = torch.where(allowed, scaled, torch.full_like(scaled, -1.0e30))
                    new_max = torch.maximum(running_max, masked_scores.max(1).values)
                    decay = torch.exp(running_max - new_max)
                    probabilities = torch.where(allowed, torch.exp(scaled - new_max[:, None]), torch.zeros(()))
                    running_sum = running_sum * decay + probabilities.sum(1)
                    for part in range(dim // chunk):
                        dims = torch.arange(part * chunk, (part + 1) * chunk)
                        value_tile = value[batch_index, kv_head][tile_keys.clamp(max=tokens - 1)][:, dims].double()
                        value_tile = value_tile * in_keys[:, None]
                        accumulators[part] = accumulators[part] * decay[:, None] + probabilities @ value_tile
                    running_max = new_max
                normalizer = running_sum.clamp(min=1.0e-20)
                for part, accumulator in enumerate(accumulators):
                    dims = torch.arange(part * chunk, (part + 1) * chunk)
                    output[batch_index, head][tile_rows[in_rows][:, None], dims[None, :]] = (
                        accumulator / normalizer[:, None]
                    )[in_rows]
    return output


def _relative(actual: torch.Tensor, reference: torch.Tensor) -> float:
    reference = reference.double()
    return float((actual.double() - reference).norm() / reference.norm())


def kernel_findings(*, gqa: bool = False) -> list[str]:
    """The shipped kernel's forward and its dQ/dK/dV against autograd of PyTorch's attention, per case."""
    findings = []
    for case in CASES + GQA_CASES if gqa else CASES:
        batch, heads, kv_heads, tokens, dim, scale, masked, dtype = case
        name = f"{tokens}x{dim} {str(dtype).removeprefix('torch.')}{' masked' if masked else ''}"
        query, key, value, mask = _case_tensors(case)
        for tensor in (query, key, value):
            tensor.requires_grad_(True)
        out = wide_head_causal_attention(query, key, value, mask, scale)
        # The kernel writes ``[batch, tokens, heads, dim]``, the layout the layer reshapes out of; PyTorch's attention
        # keeps the heads first, so the same upstream gradient reaches each in its own layout.
        upstream = torch.linspace(-1.0, 1.0, out.numel(), dtype=dtype).reshape(out.shape)
        (grad_query, grad_key, grad_value) = torch.autograd.grad(out, (query, key, value), upstream)
        reference = pytorch_attention(query, key, value, mask, scale)
        reference_grads = torch.autograd.grad(reference, (query, key, value), upstream.transpose(1, 2))
        # The probabilities are stored at the input's width for P@V, as FlashAttention stores them, so a half-precision
        # call gets that dtype's mantissa as its bound.
        bound = 1e-5 if dtype == torch.float32 else 5e-2
        for label, actual, expected in (
            ("dQ", grad_query, reference_grads[0]),
            ("dK", grad_key, reference_grads[1]),
            ("dV", grad_value, reference_grads[2]),
            ("O", out.transpose(1, 2), reference),
        ):
            error = _relative(actual, expected)
            if not error < bound:
                findings.append(f"{name}: {label} is {error:.2e} off PyTorch's, over the {bound:.1e} bound")
    return findings


def head_stride_findings() -> list[str]:
    """Whether this interpreter reads a masked tile correctly once two programs share the head axis, which the GQA leg
    needs. A fifteen-line copy says so without the kernel: on a build whose interpreter converts a one-element array
    through numpy, the second head comes back holding another tile's values."""

    @triton.jit
    def _copy(Q, OUT, qsb, qsh, qss, osb, osh, oss, n, D: tl.constexpr):
        head, batch = tl.program_id(1), tl.program_id(2)
        rows, lane = tl.arange(0, 8), tl.arange(0, D)
        in_rows = rows < n
        values = tl.load(
            Q + batch * qsb + head * qsh + rows[:, None] * qss + lane[None, :], mask=in_rows[:, None], other=0.0
        )
        tl.store(OUT + batch * osb + head * osh + rows[:, None] * oss + lane[None, :], values, mask=in_rows[:, None])

    heads, tokens, dim = 2, 12, 16
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(1, heads, tokens, dim, generator=generator)
    out = torch.zeros(1, tokens, heads, dim)
    _copy[(1, heads, 1)](query, out, *query.stride()[:3], *out.stride()[:3], tokens, D=dim)
    if torch.equal(out, query.transpose(1, 2)):
        return []
    return [f"this Triton's interpreter returns another tile's values for the second of {heads} head programs"]
