#!/usr/bin/env python
"""The wide-head causal kernel (``halo/kernels/flash_d512.py``): the call it admits, its forward and its dQ/dK/dV
against PyTorch's attention under Triton's interpreter, and the tile schedule of a GQA call against the same reference
in fp64."""

import logging

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels.flash_d512 import (
    chunk_width,
    wide_head_flash_decline_reason,
    wide_head_geometry_reason,
)
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import wide_head_calls
from tests.common.attention_stubs import causal_attention
from tests.common.fake_cuda import CudaLike
from tests.common.flash_d512_reference import (
    INTERPRETER_SHIM,
    chunked_output,
    documents,
    pytorch_attention,
)
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.repo import probe_findings

_MARKER = "FLASH_D512_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
{shim}
from tests.common.flash_d512_reference import kernel_findings, head_stride_findings
print({marker!r} + "|".join({check}))
"""


def _probe(check: str) -> list[str]:
    return probe_findings(_PROBE.format(shim=INTERPRETER_SHIM, check=check, marker=_MARKER), _MARKER)


def _query_key_value(heads: int, kv_heads: int, tokens: int, head_dim: int, dtype=torch.float32):
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(1, heads, tokens, head_dim, generator=generator, dtype=dtype)
    key = torch.randn(1, kv_heads, tokens, head_dim, generator=generator, dtype=dtype)
    return query, key, key.clone()


def test_the_gate_admits_a_head_flash_attention_has_no_kernel_for():
    """Gemma 4's global layer: 16 query heads over 2 K/V heads at 512 lanes, which splits into four 128-lane chunks."""
    query, key, value = _query_key_value(16, 2, 64, 512)
    assert chunk_width(512) == 128
    assert wide_head_flash_decline_reason(query, key, value, None, causal=True) is None
    mask = torch.ones(1, 1, 64, 64, dtype=torch.bool).tril()
    assert wide_head_flash_decline_reason(query, key, value, mask, causal=True) is None


def _declines(query, key, value, mask=None, *, causal=True) -> str:
    reason = wide_head_flash_decline_reason(query, key, value, mask, causal=causal)
    assert reason is not None, "premise: the gate admits this call"
    return reason


def test_the_gate_declines_what_the_kernel_cannot_run():
    """Every reason the caller keeps SDPA instead, so no fallback is silent."""
    mask = torch.ones(1, 1, 64, 64, dtype=torch.bool)
    query, key, value = _query_key_value(4, 2, 64, 512)
    assert "not a causal call" in _declines(query, key, value, mask, causal=False)
    assert "is not [batch, heads, tokens, head_dim]" in _declines(query[0], key, value)
    query_half = query.to(torch.bfloat16)
    assert "one dtype for Q/K/V" in _declines(query_half, key, value)
    assert "dtype torch.float64" in _declines(*_query_key_value(4, 2, 64, 512, torch.float64))
    assert "does not split into 4 chunks" in _declines(*_query_key_value(4, 2, 64, 328))
    assert "do not group over" in _declines(*_query_key_value(4, 3, 64, 512))
    # K/V shorter than the query is not the self-attention this kernel runs.
    short_key, short_value = (t[:, :, :32] for t in (key, value))
    assert "self-attention only" in _declines(query, short_key.contiguous(), short_value.contiguous())
    assert "float32 mask" in _declines(query, key, value, torch.ones(1, 1, 64, 64))
    assert "against a (1, 1, 64, 64) call" in _declines(query, key, value, torch.ones(1, 1, 32, 64, dtype=torch.bool))


def test_the_kernel_matches_pytorch_attention_and_its_gradients():
    """The shipped kernel, interpreted: forward, dQ, dK and dV against autograd of PyTorch's own attention, causal and
    masked. One program per head, which is what this Triton's interpreter addresses correctly."""
    assert _probe("kernel_findings()") == []


def test_the_kernel_matches_over_eight_query_heads_per_kv_head():
    """Gemma 4's GQA ratio, one program per query head. Skipped where the interpreter mis-addresses a strided tile
    once two programs share the head axis; the GPU leg covers that geometry either way."""
    findings = _probe("head_stride_findings()")
    if findings:
        pytest.skip(findings[0])
    assert _probe("kernel_findings(gqa=True)") == []


@pytest.mark.parametrize(("rows", "keys"), [(32, 32), (16, 8), (64, 32)])
@pytest.mark.parametrize("masked", [False, True], ids=["causal", "masked"])
def test_the_chunk_schedule_is_the_same_attention_over_gqa(rows, keys, masked):
    """The kernel's own tile schedule in fp64 — QK^T accumulated over four head chunks, an online softmax, P@V into one
    accumulator per chunk — against PyTorch's attention, over 8 query heads per K/V head."""
    batch, heads, kv_heads, tokens, head_dim, scale = 1, 8, 1, 96, 64, 0.125
    generator = torch.Generator().manual_seed(1)
    query = torch.randn(batch, heads, tokens, head_dim, generator=generator, dtype=torch.float64)
    key = torch.randn(batch, kv_heads, tokens, head_dim, generator=generator, dtype=torch.float64)
    value = torch.randn(batch, kv_heads, tokens, head_dim, generator=generator, dtype=torch.float64)
    mask = documents(batch, tokens) if masked else None
    expected = pytorch_attention(query, key, value, mask, scale)
    found = chunked_output(query, key, value, mask, scale, rows, keys)
    assert fro_rel_err(found, expected) < 1e-12


def test_the_schedule_reads_each_group_of_query_heads_off_its_own_kv_head():
    """A K/V head's tile must reach exactly its group's query heads: a schedule that indexed K by query head would mix
    two documents' key tiles into one group's rows."""
    batch, heads, kv_heads, tokens, head_dim, scale = 1, 4, 2, 40, 32, 0.25
    generator = torch.Generator().manual_seed(2)
    query = torch.randn(batch, heads, tokens, head_dim, generator=generator, dtype=torch.float64)
    key = torch.randn(batch, kv_heads, tokens, head_dim, generator=generator, dtype=torch.float64)
    value = torch.randn(batch, kv_heads, tokens, head_dim, generator=generator, dtype=torch.float64)
    found = chunked_output(query, key, value, None, scale, 16, 16)
    expected = pytorch_attention(query, key, value, None, scale)
    assert fro_rel_err(found, expected) < 1e-12
    # The K/V heads differ, so a schedule that read the first one for every group would land far outside that bound.
    one_head = pytorch_attention(query, key[:, :1], value[:, :1], None, scale)
    assert fro_rel_err(found, one_head) > 1e-2


def test_a_wide_head_causal_call_is_handed_to_the_kernel(monkeypatch):
    """The dispatch keys on the call's geometry, not on the family: a head wider than FlashAttention's, causal, without a
    window, on CUDA. It runs ahead of the matmul path, which would materialise an S x S score matrix for the backward."""
    handed = []

    def record(query, key, value, attention_mask, scale):
        handed.append((tuple(query.shape), attention_mask, scale))
        return query

    monkeypatch.setattr(sdpa_flex_sliding, "wide_head_causal_attention", record)
    query = torch.zeros(1, 16, 64, 512).as_subclass(CudaLike)
    key = torch.zeros(1, 2, 64, 512).as_subclass(CudaLike)
    module = causal_attention(heads=16, kv_heads=2, head_dim=512)
    out = sdpa_flex_sliding.flex_sliding_attention(module, query, key, key, None)
    assert out[0] is query
    assert handed == [((1, 16, 64, 512), None, 512**-0.5)]


def test_a_declined_wide_head_call_keeps_sdpa_and_says_why_once(monkeypatch, caplog):
    """A head the kernel cannot split keeps the mem-efficient path, and the reason reaches the log exactly once, so a
    fallback is never silent."""
    monkeypatch.setattr(sdpa_flex_sliding, "wide_head_causal_attention", pytest.fail)
    query = torch.zeros(1, 4, 64, 328).as_subclass(CudaLike)
    key = torch.zeros(1, 2, 64, 328).as_subclass(CudaLike)
    module = causal_attention(heads=4, kv_heads=2, head_dim=328)
    monkeypatch.setattr(sdpa_flex_sliding, "_warned_wide_head", set())
    with caplog.at_level(logging.WARNING, logger=sdpa_flex_sliding.logger.name):
        for _ in range(2):
            sdpa_flex_sliding.flex_sliding_attention(module, query, key, key, None)
    warned = [r for r in caplog.records if "does not split into 4 chunks" in r.getMessage()]
    assert len(warned) == 1


def test_the_matmul_budget_path_still_takes_a_narrow_head(monkeypatch):
    """A head FlashAttention runs keeps the mem-efficient kernel it always did; the wide path is not consulted."""
    monkeypatch.setattr(sdpa_flex_sliding, "wide_head_causal_attention", pytest.fail)
    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: False)
    monkeypatch.setattr(sdpa_flex_sliding, "_matmul_global_attention", lambda *args: args[0])
    query = torch.zeros(1, 4, 64, 128).as_subclass(CudaLike)
    key = torch.zeros(1, 2, 64, 128).as_subclass(CudaLike)
    module = causal_attention(heads=4, kv_heads=2, head_dim=128)
    assert sdpa_flex_sliding.flex_sliding_attention(module, query, key, key, None)[0] is query


def test_the_warm_up_covers_the_calls_a_wide_head_model_makes():
    """A Gemma 4 whose global layers are 512 wide warms that call and not the 256-wide sliding one, which
    FlexAttention serves."""
    config = Gemma4TextConfig(
        **{
            **TINY_GEMMA4_WIDE_HEAD_CONFIG,
            "num_hidden_layers": 4,
            "head_dim": 256,
            "global_head_dim": 512,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "full_attention"],
        }
    )
    model = Gemma4ForCausalLM(config)
    calls = wide_head_calls(model)
    assert {(call.heads, call.kv_heads, call.head_dim) for call in calls} == {(4, 2, 512)}
    assert wide_head_geometry_reason(16, 2, 512) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
