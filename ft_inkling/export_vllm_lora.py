"""Convert a Halo HF-PEFT Inkling-2-Mini LoRA adapter into vLLM's Inkling2 checkpoint-key format."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import safetensors.torch as st
import torch

_PROJ_MAP = {
    ".self_attn.q_proj.linear.": ".attn.wq_du.",
    ".self_attn.relative_position_bias.linear.": ".attn.wr_du.",
    ".self_attn.k_proj.linear.": ".attn.wk_dv.",
    ".self_attn.v_proj.linear.": ".attn.wv_dv.",
    ".self_attn.o_proj.linear.": ".attn.wo_ud.",
}
_VLLM_TARGET_MODULES = ["wq_du", "wr_du", "wk_dv", "wv_dv", "wo_ud"]


def convert_hf_key_to_vllm(key: str) -> str:
    out = key.replace(".language_model.layers.", ".llm.layers.")
    for src, dst in _PROJ_MAP.items():
        if src in out:
            return out.replace(src, dst)
    raise ValueError(f"Unsupported Inkling-2-Mini LoRA key for vLLM export: {key!r}")


def _lora_scale(cfg: dict) -> float:
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    return alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r


def resolve_adapter_dir(path: Path) -> Path:
    """Return ``path`` directly when it holds ``adapter_config.json``, else its latest ``checkpoint-*`` adapter."""
    if not path.is_dir() or (path / "adapter_config.json").is_file():
        return path
    candidates: list[tuple[int, Path]] = []
    for child in path.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-") and (child / "adapter_config.json").is_file():
            suffix = child.name.split("-", 1)[1]
            if suffix.isdigit():
                candidates.append((int(suffix), child))
    return max(candidates, key=lambda item: item[0])[1] if candidates else path


def export_inkling2_vllm_lora(
    adapter_dir: Path,
    output_dir: Path,
    *,
    sft_lora: Path | None = None,
) -> Path:
    adapter_dir = resolve_adapter_dir(adapter_dir)
    if sft_lora is not None:
        sft_lora = resolve_adapter_dir(sft_lora)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["target_modules"] = list(_VLLM_TARGET_MODULES)

    tensors = st.load_file(str(adapter_dir / "adapter_model.safetensors"))
    converted = {convert_hf_key_to_vllm(k): v for k, v in tensors.items()}

    if sft_lora is not None:
        sft_cfg = json.loads((sft_lora / "adapter_config.json").read_text(encoding="utf-8"))
        sft_tensors = {
            convert_hf_key_to_vllm(k): v for k, v in st.load_file(str(sft_lora / "adapter_model.safetensors")).items()
        }
        if set(sft_tensors) != set(converted):
            raise ValueError("SFT and Stage-2 LoRA adapters do not cover the same tensor keys.")
        scale1 = _lora_scale(sft_cfg)
        scale2 = _lora_scale(cfg)
        r_total = int(sft_cfg["r"]) + int(cfg["r"])
        cfg["r"] = r_total
        cfg["lora_alpha"] = r_total
        cfg["use_rslora"] = False
        stacked: dict[str, torch.Tensor] = {}
        for k, v2 in converted.items():
            v1 = sft_tensors[k]
            if k.endswith(".lora_A.weight"):
                stacked[k] = torch.cat([v1.to(v2.dtype), v2], dim=0)
            elif k.endswith(".lora_B.weight"):
                stacked[k] = torch.cat([v1.float() * scale1, v2.float() * scale2], dim=1).to(v2.dtype)
            else:
                raise ValueError(f"Unexpected LoRA tensor key during rank stacking: {k!r}")
        converted = stacked

    (output_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    st.save_file(converted, str(output_dir / "adapter_model.safetensors"))
    for extra in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src = adapter_dir / extra
        if src.is_file():
            shutil.copy2(src, output_dir / extra)
    return output_dir


def main() -> int:
    p = argparse.ArgumentParser(description="Export Halo HF-PEFT Inkling-2-Mini adapter to vLLM Inkling2 LoRA format.")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sft-lora", type=Path, default=None, help="Optional Stage-1 SFT HF-PEFT adapter to rank-stack.")
    args = p.parse_args()
    export_inkling2_vllm_lora(args.source, args.output, sft_lora=args.sft_lora)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
