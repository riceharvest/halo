"""CPU tests for Inkling-2-Mini vLLM LoRA export, rank stacking, and Stage-1->Stage-2 checkpoint resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import safetensors.torch as st
import torch
from peft import LoraConfig, get_peft_model
from transformers import GPT2Config, GPT2LMHeadModel

from ft_inkling.export_vllm_lora import convert_hf_key_to_vllm, export_inkling2_vllm_lora, resolve_adapter_dir
from scripts.training.grpo.offline import _merge_init_adapter, _resolve_adapter_dir


def _make_fake_adapter(
    directory: Path,
    *,
    r: int,
    alpha: int,
    seed: int,
    use_rslora: bool = False,
) -> tuple[dict[str, torch.Tensor], float]:
    directory.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    projections = (
        "q_proj",
        "relative_position_bias",
        "k_proj",
        "v_proj",
        "o_proj",
    )
    for proj in projections:
        base = f"base_model.model.language_model.layers.0.self_attn.{proj}.linear"
        tensors[f"{base}.lora_A.weight"] = torch.randn(r, 16, generator=gen, dtype=torch.float32) * 0.1
        tensors[f"{base}.lora_B.weight"] = torch.randn(16, r, generator=gen, dtype=torch.float32) * 0.1
    cfg = {
        "r": r,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "target_modules": list(projections),
    }
    (directory / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    st.save_file(tensors, str(directory / "adapter_model.safetensors"))
    scale = alpha / (r**0.5) if use_rslora else alpha / r
    return tensors, scale


def test_resolve_adapter_dir_picks_latest_numeric_checkpoint(tmp_path: Path) -> None:
    run_root = tmp_path / "outputs" / "ft-inkling-sft-v4"
    _make_fake_adapter(run_root / "checkpoint-9", r=4, alpha=8, seed=1)
    _make_fake_adapter(run_root / "checkpoint-24", r=4, alpha=8, seed=2)
    (run_root / "checkpoint-tmp").mkdir(parents=True)
    assert resolve_adapter_dir(run_root) == run_root / "checkpoint-24"
    # Direct checkpoint directory is returned unchanged.
    assert resolve_adapter_dir(run_root / "checkpoint-9") == run_root / "checkpoint-9"


def test_rank_stacking_matches_sum_of_stage1_and_stage2_deltas(tmp_path: Path) -> None:
    sft_root = tmp_path / "sft_run"
    grpo_root = tmp_path / "grpo_run"
    t1, s1 = _make_fake_adapter(sft_root / "checkpoint-12", r=4, alpha=8, seed=11)
    t2, s2 = _make_fake_adapter(grpo_root / "checkpoint-30", r=6, alpha=12, seed=29)

    out = tmp_path / "exported"
    export_inkling2_vllm_lora(grpo_root, out, sft_lora=sft_root)

    cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["r"] == 10
    assert cfg["lora_alpha"] == 10
    assert cfg["use_rslora"] is False
    assert cfg["target_modules"] == ["wq_du", "wr_du", "wk_dv", "wv_dv", "wo_ud"]

    stacked = st.load_file(str(out / "adapter_model.safetensors"))
    for hf_a_key in (k for k in t1 if k.endswith(".lora_A.weight")):
        hf_b_key = hf_a_key.replace(".lora_A.weight", ".lora_B.weight")
        vllm_a = stacked[convert_hf_key_to_vllm(hf_a_key)]
        vllm_b = stacked[convert_hf_key_to_vllm(hf_b_key)]
        expected = s1 * (t1[hf_b_key] @ t1[hf_a_key]) + s2 * (t2[hf_b_key] @ t2[hf_a_key])
        actual = (cfg["lora_alpha"] / cfg["r"]) * (vllm_b @ vllm_a)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_in_memory_merge_and_scrub_allows_fresh_stage2_adapter(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=64, n_positions=32, n_embd=32, n_layer=1, n_head=2)
    base = GPT2LMHeadModel(cfg)
    base_dir = tmp_path / "base"
    base.save_pretrained(base_dir)

    sft_model = get_peft_model(
        GPT2LMHeadModel.from_pretrained(base_dir),
        LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"]),
    )
    with torch.no_grad():
        for name, param in sft_model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.05)
    sft_run = tmp_path / "sft_out"
    sft_model.save_pretrained(sft_run / "checkpoint-10")

    # Exercise offline.py's actual _merge_init_adapter helper end to end.
    resolved = _resolve_adapter_dir(str(sft_run))
    assert resolved == str(sft_run / "checkpoint-10")
    reloaded = GPT2LMHeadModel.from_pretrained(base_dir)
    merged = _merge_init_adapter(reloaded, str(sft_run))
    assert not getattr(merged, "_hf_peft_config_loaded", False)
    assert "peft_config" not in merged.__dict__

    # Confirm the merged weights changed relative to base and a fresh Stage-2 adapter attaches cleanly.
    assert not torch.equal(merged.transformer.h[0].attn.c_attn.weight, base.transformer.h[0].attn.c_attn.weight)
    stage2 = get_peft_model(merged, LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"]))
    x = torch.tensor([[1, 2, 3, 4]])
    out = stage2(input_ids=x, labels=x)
    assert torch.isfinite(out.loss)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
