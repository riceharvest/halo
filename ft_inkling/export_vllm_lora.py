"""Convert a Halo HF-PEFT Inkling-2-Mini LoRA adapter into vLLM's Inkling2 checkpoint-key format."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import safetensors.torch as st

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


def export_inkling2_vllm_lora(adapter_dir: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["target_modules"] = list(_VLLM_TARGET_MODULES)
    (output_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    tensors = st.load_file(str(adapter_dir / "adapter_model.safetensors"))
    converted = {convert_hf_key_to_vllm(k): v for k, v in tensors.items()}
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
    args = p.parse_args()
    export_inkling2_vllm_lora(args.source, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
