"""Unit and bit-identity parity tests for streaming on-the-fly FP8 -> BF16 weight loading.

Verifies:
- Static per-tensor and per-expert FP8 dequantization matches ``halo.checkpoint.tools.fp8_dequant`` bit-for-bit.
- Block-scaled 2-D and 3-D FP8 dequantization (exact divisible and non-divisible tail blocks) matches
  ``dequantize_block_fp8`` bit-for-bit.
- End-to-end ``SafetensorsWeightLoader`` streaming load produces the exact same SHA-256 tensor digests as
  offline ``run_dequant_conversion`` (``static_fp8_rules`` and ``block_fp8_rules``) followed by BF16 load,
  both replicated and EP-sharded across ranks.
- Every rank of an EP split is SHA-256 identical to the same slice of the offline BF16 checkpoint in all three
  scale layouts, and the byte accounting behind that slice is the raw FP8 width: one byte per parameter moved
  where the BF16 baseline moves two, with the scale sidecars counted at their own width.
- ``lazy_load_blocker`` / ``is_native_fp8`` gate behavior for Mistral 4 (default-on), ``HALO_STREAMING_FP8_LOAD=0``
  opt-out, ``HALO_STREAMING_FP8_LOAD=1`` opt-in, and non-Mistral default refusal.
- Safety guards: unscaled FP8 tensors and mismatched scale grids are refused.
- SM100 ``moe_route_sort`` 256-slot tile configuration.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import struct
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from halo.checkpoint.reading import header_nbytes, resolve_checkpoint_weights
from halo.checkpoint.tools.fp8_dequant import (
    _dequantize_static_fp8,
    block_fp8_rules,
    dequantize_block_fp8,
    run_dequant_conversion,
    static_fp8_rules,
)
from halo.kernels import moe_route_sort
from halo.kernels.lowp.dequant_triton import BlockScale
from halo.model_loading.lazy_safetensors.conversion import Concat
from halo.model_loading.lazy_safetensors.fp8_streaming import (
    FP8_SIDECAR_IGNORE_PATTERNS,
    READ_THREADS,
    STAGE_SLOTS,
    AsyncPinnedPrefetcher,
    PinnedRing,
    PinnedSlot,
    StagedRead,
    _block_layout,
    dequantize_fp8_tensor,
    dequantize_fp8_weight,
    extract_fp8_quant_config,
    fused_dequant_layout,
    is_fp8_sidecar_key,
    parse_fp8_block_size,
    read_order,
    shard_data_offsets,
    shard_spans,
    staging_slots,
    staging_threads,
)
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction, WeightPlan
from halo.model_loading.parallel.lazy_plan import LAZY_QUANTIZED, WeightPlanner, is_native_fp8, lazy_load_blocker
from tests.common.repo import probe_findings


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    return torch.equal(a, b)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _quantize_static_fp8(tensor: torch.Tensor, *, per_expert: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    max_fp8 = torch.finfo(torch.float8_e4m3fn).max
    if per_expert:
        amax = tensor.float().abs().amax(dim=(1, 2)).clamp(min=1e-12)
        scale_inv = (amax / max_fp8).to(torch.float32)
        q = (tensor.float() / scale_inv.view(-1, 1, 1)).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
        return q, scale_inv
    amax = tensor.float().abs().amax().clamp(min=1e-12)
    scale_inv = (amax / max_fp8).to(torch.float32)
    q = (tensor.float() / scale_inv).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
    return q, scale_inv


def _quantize_block_fp8_2d(tensor: torch.Tensor, block_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = tensor.shape
    br, bc = block_size
    max_fp8 = torch.finfo(torch.float8_e4m3fn).max
    gr = (rows + br - 1) // br
    gc = (cols + bc - 1) // bc
    scale_inv = torch.empty((gr, gc), dtype=torch.float32)
    q = torch.empty_like(tensor, dtype=torch.float8_e4m3fn)
    for r in range(gr):
        r0, r1 = r * br, min((r + 1) * br, rows)
        for c in range(gc):
            c0, c1 = c * bc, min((c + 1) * bc, cols)
            patch = tensor[r0:r1, c0:c1].float()
            s = (patch.abs().amax().clamp(min=1e-12) / max_fp8).item()
            scale_inv[r, c] = s
            q[r0:r1, c0:c1] = (patch / s).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
    return q, scale_inv


class _TinyMistralMoE(nn.Module):
    """Minimal model matching Mistral Small 4 tensor shapes (2-D linear + 3-D fused expert banks + norm)."""

    def __init__(self, num_experts: int = 8, hidden: int = 64, inter: int = 32):
        super().__init__()
        self.attn_q = nn.Linear(hidden, hidden, bias=False)
        self.norm_weight = nn.Parameter(torch.ones(hidden))
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * inter, hidden))
        self.experts.down_proj = nn.Parameter(torch.empty(num_experts, hidden, inter))


class _TinyBlockFp8Model(nn.Module):
    def __init__(self, rows_a: int = 256, cols_a: int = 128, rows_b: int = 192, cols_b: int = 160):
        super().__init__()
        self.proj_a = nn.Linear(cols_a, rows_a, bias=False)
        self.proj_b = nn.Linear(cols_b, rows_b, bias=False)
        self.norm = nn.Parameter(torch.ones(cols_a))


def _stored_nbytes(
    model_path: str | Path, weight_map: dict[str, str], key: str, *, experts: slice | None = None, dim: int = 0
) -> int:
    """Bytes ``key`` occupies in ``model_path`` as stored, narrowed to ``experts`` on ``dim``: the width of one plan's
    read, off the safetensors header, so a test pins the wire arithmetic without moving a byte."""
    with safe_open(os.path.join(str(model_path), weight_map[key]), framework="pt") as handle:
        header = handle.get_slice(key)
        shape = list(header.get_shape())
        itemsize = header_nbytes(header) // math.prod(shape)
        if experts is not None:
            shape[dim] = experts.stop - experts.start
        return math.prod(shape) * itemsize


# ----------------------------------------------------------------------------------------- fused dequant kernels

_STREAM_KERNEL_MARKER = "STREAM_DEQUANT_MISMATCHES:"
_STREAM_KERNEL_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.stream_dequant_kernel_reference import interpreted_stream_findings
print({_STREAM_KERNEL_MARKER!r} + "|".join(interpreted_stream_findings()))
"""


def test_the_fused_stream_kernels_match_the_eager_dequant_under_the_interpreter():
    """Both kernels, and the launcher's grid and scale indexing with them, under Triton's interpreter in a fresh
    process: a per-tensor scalar at an even and at a masked column count, a per-expert vector, and a 2-D and a 3-D
    block grid over a tail, against the eager path the loader rounds with."""
    assert probe_findings(_STREAM_KERNEL_PROBE, _STREAM_KERNEL_MARKER) == []


@pytest.mark.parametrize("layout", ["scalar", "expert", "block2d", "block3d"])
def test_fused_stream_layout_names_why_a_host_weight_takes_the_eager_path(layout):
    """A host weight is never handed to a kernel that needs a device, and the reason says so rather than leaving a call
    site to guess; a CUDA weight whose scale grid neither kernel indexes says that too."""
    torch.manual_seed(5)
    weight = torch.randn(4, 8)
    if layout == "scalar":
        scale, block_size = torch.tensor(0.5), None
    elif layout == "expert":
        weight = torch.randn(2, 4, 8)
        scale, block_size = torch.rand(2), None
    elif layout == "block2d":
        scale, block_size = torch.rand(1, 2), (4, 4)
    else:
        weight = torch.randn(2, 4, 8)
        scale, block_size = torch.rand(2, 1, 2), (4, 4)
    weight = weight.to(torch.float8_e4m3fn)
    fused, reason = fused_dequant_layout(weight, scale, block_size=block_size)
    assert fused is None
    assert reason is not None and "host" in reason, reason


def test_block_layout_refuses_a_grid_that_does_not_tile_the_weight():
    """A scale grid the weight does not tile is ``None``, so the call falls back to the eager path that raises with the
    grid it expected, instead of a kernel indexing a block that is not there."""
    shape, block = (200, 1000), (128, 128)
    layout = _block_layout(shape, (2, 8), block, experts=1)
    assert layout == BlockScale(
        rows=200, cols=1000, rows_per_expert=200, row_blocks=2, col_blocks=8, block_h=128, block_w=128
    )
    assert _block_layout(shape, (2, 7), block, experts=1) is None
    assert _block_layout(shape, (2, 8), (0, 128), experts=1) is None
    assert _block_layout((2, 130, 1024), (2, 2, 8), block, experts=2) is not None
    assert _block_layout((2, 130, 1024), (3, 2, 8), block, experts=2) is None


# ------------------------------------------------------------------------------------------ reads off the header


def test_shard_spans_types_every_key_at_the_width_the_shard_stores(tmp_path):
    """Each key's span carries the dtype and shape its header declares, at the byte offset its bytes start at, so a
    reader can copy one run without asking safetensors for a copy of it first."""
    torch.manual_seed(11)
    tensors = {
        "a.weight": torch.randn(8, 4).to(torch.float8_e4m3fn),
        "a.weight_scale_inv": torch.tensor(0.5),
        "b.weight": torch.randn(16).to(torch.bfloat16),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    spans = shard_spans(str(tmp_path), ["model.safetensors"])
    raw = (tmp_path / "model.safetensors").read_bytes()
    assert sorted(spans) == sorted(tensors)
    for key, tensor in tensors.items():
        span = spans[key]
        assert (span.dtype, span.shape, span.nbytes) == (tensor.dtype, tuple(tensor.shape), tensor.nbytes)
        assert span.shard_file == "model.safetensors"
        stored = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        assert raw[span.offset : span.offset + span.nbytes] == stored, key
    assert spans["a.weight"].dtype.itemsize == 1, "an FP8 weight is one byte per parameter"


def test_shard_spans_leaves_a_dtype_it_cannot_type_to_the_materializer(tmp_path):
    """A packed 4-bit key has no torch dtype, so it takes no span and safetensors reads it instead; a key whose dtype
    this loader knows keeps its span beside it."""
    blob = bytes(32)
    header = {
        "packed": {"dtype": "F4", "shape": [32], "data_offsets": [0, 16]},
        "typed": {"dtype": "F8_E4M3", "shape": [16], "data_offsets": [16, 32]},
    }
    payload = json.dumps(header).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(payload)) + payload + blob)
    spans = shard_spans(str(tmp_path), ["model.safetensors"])
    assert sorted(spans) == ["typed"]
    assert spans["typed"].dtype == torch.float8_e4m3fn


def test_a_span_of_rows_is_the_slice_the_materializer_reads(tmp_path):
    """Rows ``[start, end)`` of a span land on the bytes the materializer's ranged safetensors read returns, which is
    what makes a straight read into the slot the same tensor as the copy it replaces."""
    torch.manual_seed(12)
    bank = torch.randn(6, 4, 8).to(torch.float8_e4m3fn)
    save_file({"bank": bank}, str(tmp_path / "model.safetensors"))
    span = shard_spans(str(tmp_path), ["model.safetensors"])["bank"]
    rows = span.rows(1, 4)
    with safe_open(str(tmp_path / "model.safetensors"), framework="pt") as handle:
        expected = handle.get_slice("bank")[1:4]
    assert (rows.shape, rows.nbytes) == (tuple(expected.shape), expected.nbytes)
    with open(tmp_path / "model.safetensors", "rb") as handle:
        handle.seek(rows.offset)
        assert handle.read(rows.nbytes) == expected.contiguous().view(torch.uint8).numpy().tobytes()


def test_spans_fill_the_slot_with_the_bytes_safetensors_returns(tmp_path):
    """A weight and its scale read straight into a pinned slot carry the same bytes as the safetensors read they
    replace, at the same two offsets, and an expert-sliced span matches the ranged read."""
    torch.manual_seed(13)
    weight, scale = _quantize_static_fp8(torch.randn(64, 4, 32), per_expert=True)
    save_file({"w": weight, "w_scale_inv": scale}, str(tmp_path / "model.safetensors"))
    spans = shard_spans(str(tmp_path), ["model.safetensors"])
    with safe_open(str(tmp_path / "model.safetensors"), framework="pt") as handle:
        whole = handle.get_slice("w")[...]
        whole_scale = handle.get_slice("w_scale_inv")[...]
        sliced = handle.get_slice("w")[2:5]
    for read, expected_weight, expected_scale in (
        (StagedRead.spans(str(tmp_path), spans["w"], spans["w_scale_inv"]), whole, whole_scale),
        (StagedRead.spans(str(tmp_path), spans["w"].rows(2, 5), spans["w_scale_inv"].rows(2, 5)), sliced, scale[2:5]),
        (StagedRead.spans(str(tmp_path), spans["w"].rows(0, 64), spans["w_scale_inv"]), whole, whole_scale),
    ):
        slot = PinnedSlot(0)
        staged_weight, staged_scale = read.fill(slot)
        assert read.nbytes == slot.nbytes
        assert _tensor_sha256(staged_weight) == _tensor_sha256(expected_weight)
        assert _tensor_sha256(staged_scale) == _tensor_sha256(expected_scale)
        assert staged_scale.data_ptr() > staged_weight.data_ptr(), "the scale sits at the slot's next aligned offset"


def test_direct_read_takes_a_plain_plan_and_defers_the_rest(tmp_path):
    """The pinned reader serves the plans whose bytes are one contiguous run per key — a replicated bank, its scale, an
    expert range on the leading dim — and answers ``None`` for a fan-in, a missing key and a slice off the leading dim,
    which the materializer reads with the message that names what is wrong."""
    torch.manual_seed(14)
    bank, scale = _quantize_static_fp8(torch.randn(EP_EXPERTS, 16, 32), per_expert=True)
    save_file(
        {"experts.down_proj": bank, "experts.down_proj_scale_inv": scale, "plain.weight": torch.randn(8, 8)},
        str(tmp_path / "model.safetensors"),
    )
    keys = ("experts.down_proj", "experts.down_proj_scale_inv", "plain.weight")
    weight_map = dict.fromkeys(keys, "model.safetensors")
    loader = SafetensorsWeightLoader(str(tmp_path), weight_map, device="cpu")
    spans = shard_spans(str(tmp_path), ["model.safetensors"])

    def plan(action, key, **kw):
        return WeightPlan(action, "model.safetensors", key, key, **kw)

    whole = plan(WeightAction.REPLICATE, "experts.down_proj")
    sharded = plan(
        WeightAction.EXPERT_SHARD, "experts.down_proj", shard_dim=0, shard_start=2, shard_end=4, shard_total=EP_EXPERTS
    )
    off_axis = plan(
        WeightAction.EXPERT_SHARD, "experts.down_proj", shard_dim=1, shard_start=0, shard_end=8, shard_total=16
    )
    fan_in = WeightPlan(
        WeightAction.REPLICATE,
        "model.safetensors",
        "plain.weight",
        "fused.weight",
        ops=(Concat(0, ("experts.down_proj",)),),
    )
    ghost = plan(WeightAction.REPLICATE, "absent.weight")

    assert loader._direct_read(whole, spans) is not None
    for deferred in (off_axis, fan_in, ghost):
        assert loader._direct_read(deferred, spans) is None

    direct = loader._direct_read(sharded, spans)
    staged_weight, staged_scale = direct.fill(PinnedSlot(0))
    with safe_open(str(tmp_path / "model.safetensors"), framework="pt") as handle:
        expected_weight = handle.get_slice("experts.down_proj")[2:4]
    assert _tensor_sha256(staged_weight) == _tensor_sha256(expected_weight)
    assert _tensor_sha256(staged_scale) == _tensor_sha256(scale[2:4])
    assert tuple(staged_scale.shape) == (2,), "one rank reads its own experts' scales, not the whole bank's"


# ------------------------------------------------------------------------------------ dequantize_fp8_tensor parity


def test_static_per_tensor_fp8_matches_reference_bit_for_bit():
    torch.manual_seed(0)
    w, s = _quantize_static_fp8(torch.randn(128, 256))
    got = dequantize_fp8_tensor(w, s, name="proj.weight")
    ref = _dequantize_static_fp8(w, s, "proj.weight")
    assert _same_bits(got, ref)
    assert _same_bits(dequantize_fp8_tensor(w, s.reshape(1, 1), name="proj.weight"), ref)


@pytest.mark.parametrize("scale_shape", [(8,), (8, 1, 1), (1,)])
def test_static_3d_expert_bank_matches_reference_bit_for_bit(scale_shape):
    torch.manual_seed(1)
    per_expert = scale_shape[0] == 8
    w, s = _quantize_static_fp8(torch.randn(8, 64, 32), per_expert=per_expert)
    s = s.reshape(scale_shape)
    got = dequantize_fp8_tensor(w, s, name="experts.gate_up_proj")
    ref = _dequantize_static_fp8(w, s, "experts.gate_up_proj")
    assert _same_bits(got, ref)


@pytest.mark.parametrize(
    ("shape", "block_size"),
    [
        ((256, 256), (128, 128)),  # exact divisible fast path
        ((128, 64), (64, 32)),  # exact divisible rectangular blocks
        ((300, 200), (128, 128)),  # tail blocks on both axes
        ((128, 190), (128, 128)),  # tail block on cols only
    ],
)
def test_block_scaled_2d_fp8_matches_reference_bit_for_bit(shape, block_size):
    torch.manual_seed(2)
    w, s = _quantize_block_fp8_2d(torch.randn(shape), block_size)
    got = dequantize_fp8_tensor(w, s, block_size=block_size, name="linear.weight")
    ref = dequantize_block_fp8(w, s, block_size, "linear.weight")
    assert _same_bits(got, ref)
    if shape[0] % block_size[0] == 0 and shape[1] % block_size[1] == 0:
        # Divisible shapes can also infer block_size when omitted.
        assert _same_bits(dequantize_fp8_tensor(w, s, name="linear.weight"), ref)


@pytest.mark.parametrize(("rows", "cols", "block_size"), [(64, 64, (32, 32)), (70, 50, (32, 32))])
def test_block_scaled_3d_expert_bank_matches_per_expert_2d_reference(rows, cols, block_size):
    torch.manual_seed(3)
    experts = 4
    w_list, s_list, ref_list = [], [], []
    for _ in range(experts):
        w, s = _quantize_block_fp8_2d(torch.randn(rows, cols), block_size)
        w_list.append(w)
        s_list.append(s)
        ref_list.append(dequantize_block_fp8(w, s, block_size, "expert"))
    w_bank = torch.stack(w_list, dim=0)
    s_bank = torch.stack(s_list, dim=0)
    ref_bank = torch.stack(ref_list, dim=0)
    got = dequantize_fp8_tensor(w_bank, s_bank, block_size=block_size, name="experts.gate_up_proj")
    assert _same_bits(got, ref_bank)


def test_block_scaled_fp8_accepts_a_non_contiguous_weight_bit_for_bit():
    """A conversion op can leave the weight transposed, and the scale grid rode along with it."""
    torch.manual_seed(4)
    block_size = (128, 128)

    w, s = _quantize_block_fp8_2d(torch.randn(256, 512), block_size)
    transposed, transposed_scale = w.t(), s.t()
    assert not transposed.is_contiguous()
    got = dequantize_fp8_tensor(transposed, transposed_scale, block_size=block_size, name="linear.weight")
    ref = dequantize_block_fp8(transposed.contiguous(), transposed_scale, block_size, "linear.weight")
    assert _same_bits(got, ref)

    bank = torch.stack([w, w.flip(0)]).transpose(1, 2)
    bank_scale = torch.stack([s, s.flip(0)]).transpose(1, 2)
    assert not bank.is_contiguous()
    got_bank = dequantize_fp8_tensor(bank, bank_scale, block_size=block_size, name="experts.gate_up_proj")
    ref_bank = torch.stack(
        [dequantize_block_fp8(bank[i].contiguous(), bank_scale[i], block_size, "expert") for i in range(bank.shape[0])]
    )
    assert _same_bits(got_bank, ref_bank)


def test_dequantization_never_scales_the_checkpoint_tensor_in_place():
    """The fp32 widening is a copy, and the scale is applied to that copy.

    Scaling the source would write through the loader's read of the checkpoint: the tensor is a view into the
    shard the next key is read from, so the weight a streaming load returns would be the one it started with,
    multiplied twice.
    """
    torch.manual_seed(5)
    block_size = (128, 128)
    w, s = _quantize_block_fp8_2d(torch.randn(256, 256), block_size)
    before = w.view(torch.uint8).clone()
    got = dequantize_fp8_tensor(w, s, block_size=block_size, name="linear.weight")
    assert got.data_ptr() != w.data_ptr()
    assert torch.equal(w.view(torch.uint8), before), "the FP8 checkpoint tensor was modified in place"

    static, static_scale = _quantize_static_fp8(torch.randn(8, 64, 32), per_expert=True)
    static_before = static.view(torch.uint8).clone()
    dequantize_fp8_tensor(static, static_scale, name="experts.gate_up_proj")
    assert torch.equal(static.view(torch.uint8), static_before), "the per-expert FP8 bank was modified in place"

    # An fp32 tensor is not this function's job, but ``float()`` would hand back the same object and the scale would
    # then land in the caller's tensor instead of the result.
    already_wide, wide_scale = torch.randn(16, 32), torch.tensor(0.5)
    wide_before = already_wide.clone()
    wide = dequantize_fp8_tensor(already_wide, wide_scale, name="linear.weight")
    assert torch.equal(already_wide, wide_before), "an fp32 input tensor was modified in place"
    assert wide.data_ptr() != already_wide.data_ptr()


def test_dequant_scratch_is_reused_but_never_returned():
    """The loader widens each weight into one fp32 buffer per shape, and the load keeps what the dequant returned.

    ``copy_`` is the same FP8 -> fp32 conversion ``.to`` performs and the multiply is element-wise, so a reused buffer
    changes no bit; the result is a fresh tensor of ``out_dtype``, so the next weight may overwrite the buffer.
    """
    torch.manual_seed(6)
    w, s = _quantize_static_fp8(torch.randn(8, 64, 32), per_expert=True)
    scratch = torch.empty(w.shape, dtype=torch.float32)
    got = dequantize_fp8_tensor(w, s, name="experts.gate_up_proj", scratch=scratch)
    assert _same_bits(got, _dequantize_static_fp8(w, s, "experts.gate_up_proj"))
    assert got.data_ptr() != scratch.data_ptr()

    w2, s2 = _quantize_static_fp8(torch.randn(8, 64, 32), per_expert=True)
    got2 = dequantize_fp8_tensor(w2, s2, name="experts.gate_up_proj", scratch=scratch)
    assert _same_bits(got2, _dequantize_static_fp8(w2, s2, "experts.gate_up_proj"))
    assert _same_bits(got, _dequantize_static_fp8(w, s, "experts.gate_up_proj")), "reusing the buffer rewrote a load"

    bw, bs = _quantize_block_fp8_2d(torch.randn(64, 64), (32, 32))
    block_scratch = torch.empty(bw.shape, dtype=torch.float32)
    got_block = dequantize_fp8_tensor(bw, bs, block_size=(32, 32), name="linear.weight", scratch=block_scratch)
    assert _same_bits(got_block, dequantize_block_fp8(bw, bs, (32, 32), "linear.weight"))

    with pytest.raises(ValueError, match="scratch"):
        dequantize_fp8_tensor(w, s, name="experts.gate_up_proj", scratch=torch.empty(3, 3, dtype=torch.float32))


def test_mismatched_scale_layout_raises():
    w = torch.zeros(64, 64, dtype=torch.float8_e4m3fn)
    bad_scale = torch.ones(3, 3, dtype=torch.float32)
    with pytest.raises(ValueError, match="scale grid"):
        dequantize_fp8_tensor(w, bad_scale, block_size=(32, 32), name="bad.weight")
    with pytest.raises(ValueError, match="Unsupported FP8 scale layout"):
        dequantize_fp8_tensor(w, torch.ones(5, dtype=torch.float32), name="bad.weight")


@pytest.mark.parametrize("layout", ["per_tensor", "per_expert", "block_scaled"])
def test_dequantize_fp8_weight_without_a_stream_keeps_the_reference_arithmetic(layout):
    """Dequantizing with no stream is the CPU path the offline conversion matches: one fp32 multiply against the
    ``_scale_inv`` then a single rounding to bf16, bit for bit, in each of the three scale layouts. The CUDA path's
    scheduling may not move a bit of it."""
    torch.manual_seed(4)
    if layout == "per_tensor":
        name = "proj.weight"
        w, s = _quantize_static_fp8(torch.randn(128, 256))
        reference = _dequantize_static_fp8(w, s, name)
        block_size = None
    elif layout == "per_expert":
        name = "experts.gate_up_proj"
        w, s = _quantize_static_fp8(torch.randn(8, 64, 32), per_expert=True)
        reference = _dequantize_static_fp8(w, s, name)
        block_size = None
    else:
        name = "linear.weight"
        block_size = (128, 128)
        w, s = _quantize_block_fp8_2d(torch.randn(300, 200), block_size)  # tail blocks on both axes
        reference = dequantize_block_fp8(w, s, block_size, name)

    plain = dequantize_fp8_weight(w, s, block_size=block_size, name=name)
    assert _same_bits(plain, reference)
    assert _same_bits(dequantize_fp8_weight(w, s, block_size=block_size, name=name, stream=None), reference)
    assert _same_bits(dequantize_fp8_tensor(w, s, block_size=block_size, name=name), reference)


# ------------------------------------------------------------------------------------ End-to-end streaming vs offline


def test_end_to_end_static_fp8_streaming_matches_offline_conversion_sha256(tmp_path):
    """Streaming FP8 load matches offline ``convert_mistral4_bf16`` (``static_fp8_rules``) + BF16 load bit-for-bit."""
    torch.manual_seed(7)
    fp8_dir = tmp_path / "mistral4_fp8"
    bf16_dir = tmp_path / "mistral4_bf16"
    fp8_dir.mkdir()

    q_w, q_s = _quantize_static_fp8(torch.randn(64, 64))
    gu_w, gu_s = _quantize_static_fp8(torch.randn(8, 64, 64), per_expert=True)
    dn_w, dn_s = _quantize_static_fp8(torch.randn(8, 64, 32), per_expert=False)
    norm_w = torch.randn(64, dtype=torch.bfloat16)

    tensors = {
        "attn_q.weight": q_w,
        "attn_q.weight_scale_inv": q_s,
        "attn_q.activation_scale": torch.tensor(1.0, dtype=torch.float32),
        "norm_weight": norm_w,
        "experts.gate_up_proj": gu_w,
        "experts.gate_up_proj_scale_inv": gu_s,
        "experts.down_proj": dn_w,
        "experts.down_proj_scale_inv": dn_s,
        "experts.down_proj_activation_scale": torch.tensor(0.5, dtype=torch.float32),
    }
    save_file(tensors, str(fp8_dir / "model.safetensors"))
    (fp8_dir / "config.json").write_text(
        json.dumps({"model_type": "mistral4", "quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}})
    )

    # 1. Baseline: offline conversion + BF16 SafetensorsWeightLoader.
    run_dequant_conversion(str(fp8_dir), str(bf16_dir), tool="test_static_fp8", rules=static_fp8_rules)
    bf16_wmap = resolve_checkpoint_weights(str(bf16_dir)).weight_map
    with torch.device("meta"):
        baseline_model = _TinyMistralMoE()
    model_keys = set(baseline_model.state_dict().keys())
    baseline_plans = [WeightPlan(WeightAction.REPLICATE, bf16_wmap[k], k, k) for k in sorted(model_keys)]
    SafetensorsWeightLoader(str(bf16_dir), bf16_wmap, device="cpu").load_into_model(
        baseline_model, baseline_plans, dtype=torch.bfloat16
    )

    # 2. Streaming: load directly from the FP8 checkpoint without offline conversion.
    fp8_wmap = resolve_checkpoint_weights(str(fp8_dir)).weight_map
    with torch.device("meta"):
        stream_model = _TinyMistralMoE()
    stream_plans = WeightPlanner(None).build(
        fp8_wmap,
        {k: k for k in fp8_wmap},
        model_keys,
        ignore_unexpected=FP8_SIDECAR_IGNORE_PATTERNS,
    )
    SafetensorsWeightLoader(str(fp8_dir), fp8_wmap, device="cpu").load_into_model(
        stream_model, stream_plans, dtype=torch.bfloat16
    )

    for key in sorted(model_keys):
        base_t = baseline_model.state_dict()[key]
        stream_t = stream_model.state_dict()[key]
        assert stream_t.dtype == torch.bfloat16
        assert _tensor_sha256(stream_t) == _tensor_sha256(base_t), f"SHA-256 mismatch on {key}"

    # 3. EP-sharded streaming (rank 1 of 2: experts [4:8]) matches the corresponding slice of baseline.
    with torch.device("meta"):
        ep_model = _TinyMistralMoE()
    ep_plans = [
        WeightPlan(WeightAction.REPLICATE, fp8_wmap["attn_q.weight"], "attn_q.weight", "attn_q.weight"),
        WeightPlan(WeightAction.REPLICATE, fp8_wmap["norm_weight"], "norm_weight", "norm_weight"),
        WeightPlan(
            WeightAction.EXPERT_SHARD,
            fp8_wmap["experts.gate_up_proj"],
            "experts.gate_up_proj",
            "experts.gate_up_proj",
            shard_dim=0,
            shard_start=4,
            shard_end=8,
            shard_total=8,
        ),
        WeightPlan(
            WeightAction.EXPERT_SHARD,
            fp8_wmap["experts.down_proj"],
            "experts.down_proj",
            "experts.down_proj",
            shard_dim=0,
            shard_start=4,
            shard_end=8,
            shard_total=8,
        ),
    ]
    SafetensorsWeightLoader(str(fp8_dir), fp8_wmap, device="cpu").load_into_model(
        ep_model, ep_plans, dtype=torch.bfloat16
    )
    assert _tensor_sha256(ep_model.experts.gate_up_proj) == _tensor_sha256(baseline_model.experts.gate_up_proj[4:8])
    assert _tensor_sha256(ep_model.experts.down_proj) == _tensor_sha256(baseline_model.experts.down_proj[4:8])


def test_end_to_end_block_fp8_streaming_matches_offline_conversion_sha256(tmp_path):
    """Block-scaled FP8 streaming load matches offline ``block_fp8_rules`` conversion + BF16 load bit-for-bit."""
    torch.manual_seed(11)
    block_size = (128, 128)
    fp8_dir = tmp_path / "block_fp8"
    bf16_dir = tmp_path / "block_bf16"
    fp8_dir.mkdir()

    wa, sa = _quantize_block_fp8_2d(torch.randn(256, 128), block_size)
    wb, sb = _quantize_block_fp8_2d(torch.randn(192, 160), block_size)  # non-divisible tail blocks
    norm = torch.randn(128, dtype=torch.bfloat16)

    save_file(
        {
            "proj_a.weight": wa,
            "proj_a.weight_scale_inv": sa,
            "proj_b.weight": wb,
            "proj_b.weight_scale_inv": sb,
            "norm": norm,
        },
        str(fp8_dir / "model.safetensors"),
    )
    (fp8_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "glm4_moe",
                "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]},
            }
        )
    )

    run_dequant_conversion(str(fp8_dir), str(bf16_dir), tool="test_block_fp8", rules=block_fp8_rules)
    bf16_wmap = resolve_checkpoint_weights(str(bf16_dir)).weight_map
    with torch.device("meta"):
        baseline_model = _TinyBlockFp8Model()
    model_keys = set(baseline_model.state_dict().keys())
    baseline_plans = [WeightPlan(WeightAction.REPLICATE, bf16_wmap[k], k, k) for k in sorted(model_keys)]
    SafetensorsWeightLoader(str(bf16_dir), bf16_wmap, device="cpu").load_into_model(
        baseline_model, baseline_plans, dtype=torch.bfloat16
    )

    fp8_wmap = resolve_checkpoint_weights(str(fp8_dir)).weight_map
    with torch.device("meta"):
        stream_model = _TinyBlockFp8Model()
    stream_plans = [WeightPlan(WeightAction.REPLICATE, fp8_wmap[k], k, k) for k in sorted(model_keys)]
    SafetensorsWeightLoader(str(fp8_dir), fp8_wmap, device="cpu", fp8_block_size=block_size).load_into_model(
        stream_model, stream_plans, dtype=torch.bfloat16
    )

    for key in sorted(model_keys):
        assert _tensor_sha256(stream_model.state_dict()[key]) == _tensor_sha256(baseline_model.state_dict()[key])


# ------------------------------------------------------------------------------------ EP-sliced load vs offline BF16

EP_RANKS = 4
EP_EXPERTS = 8


def _write_ep_fp8_checkpoint(
    dest: Path, mode: str, *, hidden: int, inter: int, experts: int, block_size: tuple[int, int]
) -> dict[str, torch.Tensor]:
    """Write a one-shard FP8 checkpoint whose fused expert banks carry ``mode``'s scale layout; returns its tensors."""
    tensors: dict[str, torch.Tensor] = {"norm_weight": torch.randn(hidden, dtype=torch.bfloat16)}
    quantization = {"quant_method": "fp8", "fmt": "e4m3"}
    if mode == "block_128":
        model_type = "glm4_moe"
        quantization["weight_block_size"] = list(block_size)
        q, s = _quantize_block_fp8_2d(torch.randn(hidden, hidden), block_size)
        tensors["attn_q.weight"], tensors["attn_q.weight_scale_inv"] = q, s
        for key, shape in (("experts.gate_up_proj", (2 * inter, hidden)), ("experts.down_proj", (hidden, inter))):
            quantized = [_quantize_block_fp8_2d(torch.randn(shape), block_size) for _ in range(experts)]
            tensors[key] = torch.stack([q for q, _ in quantized])
            tensors[f"{key}_scale_inv"] = torch.stack([s for _, s in quantized])
    else:
        model_type = "mistral4"
        q, s = _quantize_static_fp8(torch.randn(hidden, hidden))
        tensors["attn_q.weight"], tensors["attn_q.weight_scale_inv"] = q, s
        for key, shape in (("experts.gate_up_proj", (2 * inter, hidden)), ("experts.down_proj", (hidden, inter))):
            q, s = _quantize_static_fp8(torch.randn(experts, *shape), per_expert=mode == "per_expert")
            tensors[key], tensors[f"{key}_scale_inv"] = q, s
    save_file(tensors, os.path.join(str(dest), "model.safetensors"))
    (dest / "config.json").write_text(json.dumps({"model_type": model_type, "quantization_config": quantization}))
    return tensors


def _ep_plans(weight_map: dict[str, str], rank: int) -> list[WeightPlan]:
    """Rank ``rank`` of ``EP_RANKS`` over ``EP_EXPERTS``: each fused bank as this rank's ``EXPERT_SHARD`` slice, the
    attention weight and the norm replicated."""
    per_rank = EP_EXPERTS // EP_RANKS
    plans = [
        WeightPlan(
            WeightAction.EXPERT_SHARD,
            weight_map[key],
            key,
            key,
            shard_dim=0,
            shard_start=rank * per_rank,
            shard_end=(rank + 1) * per_rank,
            shard_total=EP_EXPERTS,
        )
        for key in ("experts.gate_up_proj", "experts.down_proj")
    ]
    plans += [
        WeightPlan(WeightAction.REPLICATE, weight_map[key], key, key) for key in ("attn_q.weight", "norm_weight")
    ]
    return plans


def _write_block_reference(bf16_dir: Path, quantized: dict[str, torch.Tensor], block_size: tuple[int, int]) -> None:
    """The offline BF16 checkpoint for a block-scaled bank: ``dequantize_block_fp8`` per expert, the arithmetic the
    offline tool runs for the 2-D weights it converts."""
    reference = {
        "norm_weight": quantized["norm_weight"],
        "attn_q.weight": dequantize_block_fp8(
            quantized["attn_q.weight"], quantized["attn_q.weight_scale_inv"], block_size, "attn_q.weight"
        ),
    }
    for key in ("experts.gate_up_proj", "experts.down_proj"):
        bank, scale = quantized[key], quantized[f"{key}_scale_inv"]
        reference[key] = torch.stack(
            [dequantize_block_fp8(bank[expert], scale[expert], block_size, key) for expert in range(EP_EXPERTS)]
        )
    save_file(reference, os.path.join(str(bf16_dir), "model.safetensors"))
    (bf16_dir / "config.json").write_text(json.dumps({"model_type": "glm4_moe", "dtype": "bfloat16"}))


@pytest.mark.parametrize("mode", ["per_tensor", "per_expert", "block_128"])
def test_every_ep_rank_matches_the_offline_bf16_slice_sha256(tmp_path, mode):
    """Every rank's expert slice of a streaming FP8 load is SHA-256 identical to the same slice of the offline BF16
    checkpoint, for a per-tensor scalar, a per-expert 1-D scale on a 3-D bank, and a 128x128 block-scaled grid. The
    static layouts compare against ``run_dequant_conversion`` itself; the block-scaled one against its
    ``dequantize_block_fp8`` per expert, since that conversion takes 2-D weights only."""
    torch.manual_seed(31)
    hidden, inter = (256, 128) if mode == "block_128" else (64, 32)
    block_size = (128, 128)
    fp8_dir = tmp_path / "fp8"
    bf16_dir = tmp_path / "bf16"
    fp8_dir.mkdir()
    quantized = _write_ep_fp8_checkpoint(
        fp8_dir, mode, hidden=hidden, inter=inter, experts=EP_EXPERTS, block_size=block_size
    )
    if mode == "block_128":
        bf16_dir.mkdir()
        _write_block_reference(bf16_dir, quantized, block_size)
    else:
        run_dequant_conversion(str(fp8_dir), str(bf16_dir), tool=f"test_ep_{mode}", rules=static_fp8_rules)

    bf16_wmap = resolve_checkpoint_weights(str(bf16_dir)).weight_map
    with torch.device("meta"):
        baseline = _TinyMistralMoE(num_experts=EP_EXPERTS, hidden=hidden, inter=inter)
    model_keys = set(baseline.state_dict().keys())
    SafetensorsWeightLoader(str(bf16_dir), bf16_wmap, device="cpu", streaming_fp8=False).load_into_model(
        baseline,
        [WeightPlan(WeightAction.REPLICATE, bf16_wmap[key], key, key) for key in sorted(model_keys)],
        dtype=torch.bfloat16,
    )
    reference = baseline.state_dict()

    fp8_wmap = resolve_checkpoint_weights(str(fp8_dir)).weight_map
    per_rank = EP_EXPERTS // EP_RANKS
    for rank in range(EP_RANKS):
        with torch.device("meta"):
            model = _TinyMistralMoE(num_experts=per_rank, hidden=hidden, inter=inter)
        loader = SafetensorsWeightLoader(
            str(fp8_dir),
            fp8_wmap,
            device="cpu",
            fp8_block_size=block_size if mode == "block_128" else None,
        )
        loader.load_into_model(model, _ep_plans(fp8_wmap, rank), dtype=torch.bfloat16)
        assert loader.stats.expert_sharded == 2
        assert loader.stats.fp8_streamed == 3
        assert loader.stats.tensors == 4

        state = model.state_dict()
        for key in ("attn_q.weight", "norm_weight"):
            assert _tensor_sha256(state[key]) == _tensor_sha256(reference[key]), f"SHA-256 mismatch on {key}"
        for key in ("experts.gate_up_proj", "experts.down_proj"):
            expected = reference[key][rank * per_rank : (rank + 1) * per_rank]
            assert state[key].shape == expected.shape
            assert _tensor_sha256(state[key]) == _tensor_sha256(expected), f"SHA-256 mismatch on {key} of rank {rank}"


# ------------------------------------------------------------------------------------ Wire-byte accounting


def test_streaming_counts_raw_fp8_bytes_where_the_baseline_counts_bf16_bytes(tmp_path):
    """An FP8 weight of N elements is N bytes on the wire and 2N bytes once dequantized: the loader reports the 2N it
    produced, the two checkpoints' headers show the same 1:2 ratio as stored, and a scale sidecar is counted at its own
    width. A CPU load runs no copy pipeline, so it reports no host-to-device bytes."""
    torch.manual_seed(21)
    rows, cols = 256, 128
    weight, scale = _quantize_static_fp8(torch.randn(rows, cols))
    fp8_dir = tmp_path / "fp8"
    bf16_dir = tmp_path / "bf16"
    fp8_dir.mkdir()
    save_file({"weight": weight, "weight_scale_inv": scale}, str(fp8_dir / "model.safetensors"))
    (fp8_dir / "config.json").write_text(
        json.dumps({"model_type": "mistral4", "quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}})
    )
    fp8_wmap = {"weight": "model.safetensors", "weight_scale_inv": "model.safetensors"}

    with torch.device("meta"):
        streamed = nn.Linear(cols, rows, bias=False)
    streaming = SafetensorsWeightLoader(str(fp8_dir), fp8_wmap, device="cpu")
    streaming.load_into_model(
        streamed, [WeightPlan(WeightAction.REPLICATE, "model.safetensors", "weight", "weight")], dtype=torch.bfloat16
    )
    stats = streaming.stats.to_dict()

    numel = weight.numel()
    assert set(stats) == {"tensors", "expert_sharded", "fp8_streamed", "h2d_bytes", "dequant_bytes", "staging_bytes"}
    assert (stats["tensors"], stats["expert_sharded"], stats["fp8_streamed"]) == (1, 0, 1)
    assert _stored_nbytes(fp8_dir, fp8_wmap, "weight") == numel
    assert _stored_nbytes(fp8_dir, fp8_wmap, "weight_scale_inv") == scale.numel() * 4
    assert stats["dequant_bytes"] == 2 * numel
    assert stats["h2d_bytes"] == 0, "a CPU load stages nothing and copies nothing, so it counts no wire bytes"
    assert stats["staging_bytes"] == 0
    assert streamed.weight.dtype == torch.bfloat16

    run_dequant_conversion(str(fp8_dir), str(bf16_dir), tool="test_wire_bytes", rules=static_fp8_rules)
    bf16_wmap = resolve_checkpoint_weights(str(bf16_dir)).weight_map
    with torch.device("meta"):
        baseline = nn.Linear(cols, rows, bias=False)
    converted = SafetensorsWeightLoader(str(bf16_dir), bf16_wmap, device="cpu", streaming_fp8=False)
    converted.load_into_model(
        baseline, [WeightPlan(WeightAction.REPLICATE, bf16_wmap["weight"], "weight", "weight")], dtype=torch.bfloat16
    )
    baseline_stats = converted.stats.to_dict()

    assert (baseline_stats["fp8_streamed"], baseline_stats["dequant_bytes"], baseline_stats["h2d_bytes"]) == (0, 0, 0)
    assert _stored_nbytes(bf16_dir, bf16_wmap, "weight") == 2 * numel
    # One byte per parameter streamed where the baseline moves two, and the loader's counter agrees with both.
    assert _stored_nbytes(fp8_dir, fp8_wmap, "weight") * 2 == _stored_nbytes(bf16_dir, bf16_wmap, "weight")
    assert stats["dequant_bytes"] == _stored_nbytes(bf16_dir, bf16_wmap, "weight")
    assert _same_bits(streamed.weight, baseline.weight)


def test_ep_shard_is_sliced_before_the_copy_so_one_rank_moves_one_Rth(tmp_path):
    """The bytes a rank's load reports for a fused expert bank are 1/R of the whole bank's, weight and per-expert scale
    alike: the ranged read happens before anything is copied or dequantized, so no rank ever holds the whole bank."""
    torch.manual_seed(22)
    rows, cols = 64, 64
    bank, scale = _quantize_static_fp8(torch.randn(EP_EXPERTS, rows, cols), per_expert=True)
    key, scale_key = "experts.gate_up_proj", "experts.gate_up_proj_scale_inv"
    save_file({key: bank, scale_key: scale}, str(tmp_path / "model.safetensors"))
    weight_map = {key: "model.safetensors", scale_key: "model.safetensors"}

    with torch.device("meta"):
        whole_model = _TinyMistralMoE(num_experts=EP_EXPERTS, hidden=cols, inter=rows // 2)
    whole_loader = SafetensorsWeightLoader(str(tmp_path), weight_map, device="cpu")
    whole_loader.load_into_model(
        whole_model, [WeightPlan(WeightAction.REPLICATE, "model.safetensors", key, key)], dtype=torch.bfloat16
    )
    whole_stats = whole_loader.stats.to_dict()

    per_rank = EP_EXPERTS // EP_RANKS
    rank = 1
    experts = slice(rank * per_rank, (rank + 1) * per_rank)
    with torch.device("meta"):
        shard_model = _TinyMistralMoE(num_experts=per_rank, hidden=cols, inter=rows // 2)
    shard_loader = SafetensorsWeightLoader(str(tmp_path), weight_map, device="cpu")
    shard_loader.load_into_model(
        shard_model,
        [
            WeightPlan(
                WeightAction.EXPERT_SHARD,
                "model.safetensors",
                key,
                key,
                shard_dim=0,
                shard_start=experts.start,
                shard_end=experts.stop,
                shard_total=EP_EXPERTS,
            )
        ],
        dtype=torch.bfloat16,
    )
    shard_stats = shard_loader.stats.to_dict()

    whole_bytes = _stored_nbytes(tmp_path, weight_map, key)
    shard_bytes = _stored_nbytes(tmp_path, weight_map, key, experts=experts)
    assert shard_bytes * EP_RANKS == whole_bytes
    assert shard_bytes == per_rank * rows * cols
    assert _stored_nbytes(tmp_path, weight_map, scale_key, experts=experts) * EP_RANKS == _stored_nbytes(
        tmp_path, weight_map, scale_key
    )
    assert (whole_stats["expert_sharded"], shard_stats["expert_sharded"]) == (0, 1)
    assert shard_stats["dequant_bytes"] == 2 * shard_bytes
    assert whole_stats["dequant_bytes"] == 2 * whole_bytes
    assert shard_stats["dequant_bytes"] * EP_RANKS == whole_stats["dequant_bytes"]
    assert _tensor_sha256(shard_model.experts.gate_up_proj) == _tensor_sha256(
        whole_model.experts.gate_up_proj[experts]
    )


# ------------------------------------------------------------------------------------ Pinned staging and read order


class _FakeEvent:
    """A CUDA event stand-in: a staging slot asks one to ``query`` whether the copies made from its bytes have retired
    and to ``synchronize`` on the next claim, so a CPU test can pin the released-then-reused ordering with no device."""

    def __init__(self, *, passed: bool = False) -> None:
        self.passed = passed

    def query(self) -> bool:
        return self.passed

    def synchronize(self) -> None:
        self.passed = True


def test_staging_knobs_read_their_env_and_never_drop_below_one(monkeypatch):
    """Slot and reader counts come from ``HALO_STREAMING_FP8_STAGE_SLOTS`` and ``HALO_STREAMING_FP8_READ_THREADS``, and
    a zero or negative setting clamps to one: a pipeline with no slot or no worker stalls instead of loading."""
    monkeypatch.delenv("HALO_STREAMING_FP8_STAGE_SLOTS", raising=False)
    monkeypatch.delenv("HALO_STREAMING_FP8_READ_THREADS", raising=False)
    assert (staging_slots(), staging_threads()) == (STAGE_SLOTS, READ_THREADS)
    assert PinnedRing().slots == STAGE_SLOTS

    monkeypatch.setenv("HALO_STREAMING_FP8_STAGE_SLOTS", "0")
    monkeypatch.setenv("HALO_STREAMING_FP8_READ_THREADS", "-3")
    assert (staging_slots(), staging_threads()) == (1, 1)

    monkeypatch.setenv("HALO_STREAMING_FP8_STAGE_SLOTS", "6")
    monkeypatch.setenv("HALO_STREAMING_FP8_READ_THREADS", "2")
    assert (staging_slots(), staging_threads()) == (6, 2)
    assert PinnedRing().slots == 6


def test_pinned_ring_hands_slots_out_in_turn_and_rewrites_one_in_place():
    """The ring hands its slots out in turn, grows one on first use only, and keeps a released slot out of circulation
    until the event it was released with has passed, so the pinned footprint is the ring's slots and not the
    checkpoint's size."""
    ring = PinnedRing(slots=2)
    assert ring.capacity_bytes() == 0
    first, second = ring.acquire(0), ring.acquire(0)
    assert (first.index, second.index) == (0, 1)
    assert not first.reusable(), "a slot a reader holds is out of circulation"

    weight = _quantize_static_fp8(torch.randn(64, 64))[0]
    staged = first.stage(weight)
    assert (staged.dtype, staged.shape) == (weight.dtype, weight.shape)
    assert torch.equal(staged.view(torch.uint8), weight.view(torch.uint8))
    grown = first.nbytes
    assert grown >= weight.nbytes and ring.capacity_bytes() == grown
    with pytest.raises(ValueError, match="multiple of 256"):
        first.stage(weight, offset=8)

    pending = _FakeEvent()
    first.release(pending)
    assert not first.reusable(), "bytes a stream is still copying from stay claimed"
    pending.passed = True
    assert first.reusable()
    first.release()
    assert first.reusable(), "release is idempotent, so a cleanup path may hand a slot back twice"

    single = PinnedRing(slots=1)
    slot = single.acquire(weight.nbytes)
    slot.stage(weight)
    slot.release(_FakeEvent(passed=True))
    assert single.acquire(weight.nbytes) is slot
    slot.stage(weight)
    assert slot.nbytes == grown, "a slot that already fits is rewritten in place, never reallocated"

    ring.close()
    assert ring.capacity_bytes() == 0


def test_read_order_goes_shard_by_shard_then_front_to_back(tmp_path):
    """A staged load reads each shard front to back in the order ``read_order`` returns: shard files by their sorted
    name, keys by the byte offset the shard's own header gives them, so the reads never seek backwards."""
    torch.manual_seed(6)
    weight_map: dict[str, str] = {}
    for shard_file, key_names in (
        ("model-00002-of-00002.safetensors", ("c", "d")),
        ("model-00001-of-00002.safetensors", ("a", "b")),
    ):
        tensors = {f"{key}.weight": torch.zeros(8, 8, dtype=torch.float8_e4m3fn) for key in key_names}
        save_file(tensors, str(tmp_path / shard_file))
        weight_map.update(dict.fromkeys(tensors, shard_file))

    keys = ("d.weight", "c.weight", "b.weight", "a.weight")
    plans = [WeightPlan(WeightAction.REPLICATE, weight_map[key], key, key) for key in keys]
    ordered = read_order(plans, str(tmp_path))
    offsets = shard_data_offsets(str(tmp_path), sorted(set(weight_map.values())))
    by_position = [(plan.shard_file, offsets[plan.disk_key]) for plan in ordered]
    assert by_position == sorted(by_position)
    assert [plan.disk_key for plan in ordered] == ["a.weight", "b.weight", "c.weight", "d.weight"]


def test_async_pinned_prefetcher_stages_raw_fp8_plans_in_order(tmp_path):
    """The prefetcher hands its plans over in the order given, each weight staged at the width the checkpoint stores it,
    and returns every slot to the ring as the reader's event passes, so the pinned footprint stays the ring's and never
    grows into the dequantized output."""
    torch.manual_seed(7)
    keys = ("a.weight", "b.weight", "c.weight")
    tensors: dict[str, torch.Tensor] = {}
    sources: dict[str, torch.Tensor] = {}
    for key in keys:
        weight, scale = _quantize_static_fp8(torch.randn(16, 32))
        sources[key] = weight
        tensors[key], tensors[f"{key}_scale_inv"] = weight, scale
    save_file(tensors, str(tmp_path / "model.safetensors"))
    weight_map = dict.fromkeys(tensors, "model.safetensors")

    model_path = str(tmp_path)
    spans = shard_spans(model_path, ["model.safetensors"])

    def fetch(plan: WeightPlan) -> StagedRead:
        """The weight and its scale read straight into the slot, off the offsets the shard header declares."""
        return StagedRead.spans(model_path, spans[plan.disk_key], spans[f"{plan.disk_key}_scale_inv"])

    plans = [WeightPlan(WeightAction.REPLICATE, weight_map[key], key, key) for key in keys]
    ring = PinnedRing(slots=2)
    with pytest.raises(RuntimeError, match="start"):
        AsyncPinnedPrefetcher(fetch, ring=ring).next()

    handed = []
    with AsyncPinnedPrefetcher(fetch, ring=ring, threads=2, depth=2) as prefetcher:
        prefetcher.start(read_order(plans, str(tmp_path)))
        for _ in plans:
            staged = prefetcher.next()
            handed.append(staged)
            assert staged.weight.nbytes == sources[staged.plan.disk_key].nbytes
            assert torch.equal(staged.weight.view(torch.uint8), sources[staged.plan.disk_key].view(torch.uint8))
            assert staged.scale is not None
            staged.release(_FakeEvent(passed=True))
        with pytest.raises(StopIteration):
            prefetcher.next()

    assert [staged.plan.disk_key for staged in handed] == list(keys)
    assert all(staged.slot is None for staged in handed), "release handed every slot back"
    assert 0 < ring.capacity_bytes() < sum(weight.nbytes for weight in sources.values())
    ring.close()
    assert ring.capacity_bytes() == 0


def test_dequantize_stream_on_a_host_weight_is_refused():
    """A dequantization stream with a host weight raises instead of running the multiply somewhere else: the pipeline
    may not fall back to a stream the tensor does not live on."""
    w, s = _quantize_static_fp8(torch.randn(16, 16))
    with pytest.raises(ValueError, match="CUDA weight"):
        dequantize_fp8_weight(w, s, name="proj.weight", stream=_FakeEvent())


@pytest.mark.parametrize(
    "cuda, device, async_flag, plan_count, expected_reason",
    [
        (False, "cuda:0", "1", 4, "torch reports no CUDA device"),
        (True, "cpu", "1", 4, "device=cpu is not a CUDA device"),
        (True, "cuda:0", "0", 4, "HALO_STREAMING_FP8_ASYNC_H2D=0"),
        (True, "cuda:0", "1", 1, "1 weight plan(s) cannot fill a pipeline"),
        (True, "cuda:0", "1", 4, None),
    ],
)
def test_staging_ring_is_built_only_where_a_cuda_pipeline_can_fill(
    monkeypatch, caplog, cuda, device, async_flag, plan_count, expected_reason
):
    """The pipelined path is taken on a CUDA device with async H2D on and at least two plans to overlap, and the load
    stays synchronous otherwise, each refusal named in the log so a slow load explains itself. A ring is built without
    touching host memory, so nothing here needs a device."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setenv("HALO_STREAMING_FP8_ASYNC_H2D", async_flag)
    loader = SafetensorsWeightLoader("/checkpoint", {}, device=device)
    live = [
        WeightPlan(WeightAction.REPLICATE, "model.safetensors", f"p{index}.weight", f"p{index}.weight")
        for index in range(plan_count)
    ]

    caplog.set_level(logging.INFO, logger="halo.model_loading.lazy_safetensors.materialization")
    ring = loader._staging_ring(live)

    if expected_reason is None:
        assert ring is not None
        assert ring.slots == staging_slots()
        assert "pinned staging pipeline" in caplog.text
        ring.close()
        assert ring.capacity_bytes() == 0
    else:
        assert ring is None, f"{expected_reason} must leave the load synchronous"
        assert expected_reason in caplog.text
        assert "synchronously" in caplog.text


# ------------------------------------------------------------------------------------ Gate & safety guards


def test_lazy_load_gate_default_on_for_mistral4_and_env_controlled(tmp_path, monkeypatch):
    monkeypatch.delenv("HALO_STREAMING_FP8_LOAD", raising=False)

    mistral4_dir = tmp_path / "mistral4"
    mistral4_dir.mkdir()
    (mistral4_dir / "config.json").write_text(
        json.dumps({"model_type": "mistral4", "quantization_config": {"quant_method": "fp8"}})
    )

    mistral3_dir = tmp_path / "mistral3_composite"
    mistral3_dir.mkdir()
    (mistral3_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "mistral3",
                "text_config": {"model_type": "mistral4"},
                "quantization_config": {"quant_method": "fp8", "fmt": "e4m3"},
            }
        )
    )

    other_dir = tmp_path / "other_fp8"
    other_dir.mkdir()
    (other_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gpt_oss",
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            }
        )
    )

    # Default: Mistral4 / Mistral3 pass; other FP8 models stay blocked unless opted in.
    assert lazy_load_blocker(str(mistral4_dir)) is None
    assert lazy_load_blocker(str(mistral3_dir)) is None
    assert lazy_load_blocker(str(other_dir)) == LAZY_QUANTIZED

    # Explicit opt-out disables streaming FP8 for Mistral too.
    monkeypatch.setenv("HALO_STREAMING_FP8_LOAD", "0")
    assert lazy_load_blocker(str(mistral4_dir)) == LAZY_QUANTIZED
    assert lazy_load_blocker(str(mistral3_dir)) == LAZY_QUANTIZED

    # Explicit opt-in enables streaming FP8 for block-scaled FP8 checkpoints too.
    monkeypatch.setenv("HALO_STREAMING_FP8_LOAD", "1")
    assert lazy_load_blocker(str(other_dir)) is None
    assert is_native_fp8(json.loads((other_dir / "config.json").read_text()))
    assert parse_fp8_block_size(extract_fp8_quant_config(json.loads((other_dir / "config.json").read_text()))) == (
        128,
        128,
    )


def test_unscaled_fp8_or_disabled_streaming_still_refuses_raw_fp8(tmp_path):
    torch.manual_seed(0)
    w, s = _quantize_static_fp8(torch.randn(16, 16))

    # Missing _scale_inv -> must still raise ValueError via reject_fp8_tensor.
    no_scale_dir = tmp_path / "no_scale"
    no_scale_dir.mkdir()
    save_file({"weight": w}, str(no_scale_dir / "model.safetensors"))
    with torch.device("meta"):
        m1 = nn.Linear(16, 16, bias=False)
    plans = [WeightPlan(WeightAction.REPLICATE, "model.safetensors", "weight", "weight")]
    with pytest.raises(ValueError, match="quantized fp8"):
        SafetensorsWeightLoader(str(no_scale_dir), {"weight": "model.safetensors"}).load_into_model(
            m1, plans, dtype=torch.bfloat16
        )

    # Present _scale_inv but streaming_fp8=False -> must also refuse.
    with_scale_dir = tmp_path / "with_scale"
    with_scale_dir.mkdir()
    save_file({"weight": w, "weight_scale_inv": s}, str(with_scale_dir / "model.safetensors"))
    with torch.device("meta"):
        m2 = nn.Linear(16, 16, bias=False)
    wmap = {"weight": "model.safetensors", "weight_scale_inv": "model.safetensors"}
    with pytest.raises(ValueError, match="quantized fp8"):
        SafetensorsWeightLoader(str(with_scale_dir), wmap, streaming_fp8=False).load_into_model(
            m2, plans, dtype=torch.bfloat16
        )


def test_keep_fp32_master_and_sidecar_helpers(tmp_path):
    torch.manual_seed(5)
    w, s = _quantize_static_fp8(torch.randn(32, 32))
    save_file({"weight": w, "weight_scale_inv": s}, str(tmp_path / "model.safetensors"))
    with torch.device("meta"):
        model = nn.Linear(32, 32, bias=False)
    wmap = {"weight": "model.safetensors", "weight_scale_inv": "model.safetensors"}
    plans = [WeightPlan(WeightAction.REPLICATE, "model.safetensors", "weight", "weight")]
    SafetensorsWeightLoader(str(tmp_path), wmap).load_into_model(
        model, plans, dtype=torch.bfloat16, keep_fp32=frozenset({"weight"})
    )
    assert model.weight.dtype == torch.float32
    assert torch.equal(model.weight.detach(), w.float() * s.squeeze().float())

    assert is_fp8_sidecar_key("model.layers.0.mlp.experts.gate_up_proj_scale_inv")
    assert is_fp8_sidecar_key("model.layers.0.self_attn.q_proj.activation_scale")
    assert is_fp8_sidecar_key("model.layers.0.mlp.experts.down_proj_activation_scale")
    assert not is_fp8_sidecar_key("model.layers.0.hc_attn_scale")


def test_moe_route_sort_uses_sm100_256_slot_tiles():
    assert moe_route_sort._BLOCK_SLOTS == 256
    assert moe_route_sort._LANE_BITS == 8


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
