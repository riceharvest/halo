"""Unit and bit-identity parity tests for streaming on-the-fly FP8 -> BF16 weight loading.

Verifies:
- Static per-tensor and per-expert FP8 dequantization matches ``halo.checkpoint.tools.fp8_dequant`` bit-for-bit.
- Block-scaled 2-D and 3-D FP8 dequantization (exact divisible and non-divisible tail blocks) matches
  ``dequantize_block_fp8`` bit-for-bit.
- End-to-end ``SafetensorsWeightLoader`` streaming load produces the exact same SHA-256 tensor digests as
  offline ``run_dequant_conversion`` (``static_fp8_rules`` and ``block_fp8_rules``) followed by BF16 load,
  both replicated and EP-sharded across ranks.
- ``lazy_load_blocker`` / ``is_native_fp8`` gate behavior for Mistral 4 (default-on), ``HALO_STREAMING_FP8_LOAD=0``
  opt-out, ``HALO_STREAMING_FP8_LOAD=1`` opt-in, and non-Mistral default refusal.
- Safety guards: unscaled FP8 tensors and mismatched scale grids are refused.
- SM100 ``moe_route_sort`` 256-slot tile configuration.
"""

from __future__ import annotations

import hashlib
import json

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.checkpoint.tools.fp8_dequant import (
    _dequantize_static_fp8,
    block_fp8_rules,
    dequantize_block_fp8,
    run_dequant_conversion,
    static_fp8_rules,
)
from halo.kernels import moe_route_sort
from halo.model_loading.lazy_safetensors.fp8_streaming import (
    FP8_SIDECAR_IGNORE_PATTERNS,
    dequantize_fp8_tensor,
    extract_fp8_quant_config,
    is_fp8_sidecar_key,
    parse_fp8_block_size,
)
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction, WeightPlan
from halo.model_loading.parallel.lazy_plan import LAZY_QUANTIZED, WeightPlanner, is_native_fp8, lazy_load_blocker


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
