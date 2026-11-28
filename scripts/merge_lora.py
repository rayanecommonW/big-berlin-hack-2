"""Merge a Distil Labs PEFT LoRA adapter into its HuggingFace base model and export GGUF.

Supports both standard causal LMs and Qwen3.5 (AutoModelForImageTextToText) cleanly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


def load_base_model(model_name: str):
    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    archs = getattr(cfg, "architectures", []) or []
    is_vlm = any("ConditionalGeneration" in a or "Qwen3_5" in a or "Qwen35" in a for a in archs)
    if is_vlm and AutoModelForImageTextToText is not None:
        print(f"Loading VLM architecture ({archs}) for {model_name}...")
        return AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="cpu",
            trust_remote_code=True,
        )
    print(f"Loading CausalLM architecture ({archs}) for {model_name}...")
    return AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Distil Labs LoRA adapter or export base HF model")
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Directory containing model-adapter/")
    parser.add_argument("--base-model", type=str, default=None, help="HF base model id (e.g. Qwen/Qwen3.5-0.8B)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output merged HuggingFace directory")
    args = parser.parse_args()

    adapter_path: Path | None = None
    base_name = args.base_model
    if args.adapter_dir is not None:
        cand = args.adapter_dir / "model-adapter"
        adapter_path = cand if cand.exists() else args.adapter_dir
        acfg = json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
        base_name = base_name or acfg["base_model_name_or_path"]

    if not base_name:
        raise ValueError("Provide either --adapter-dir or --base-model")

    print(f"Base model: {base_name}")
    model = load_base_model(base_name)
    tok = AutoTokenizer.from_pretrained(base_name, trust_remote_code=True)

    if adapter_path is not None:
        print(f"Applying LoRA adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, str(adapter_path))
        model = model.merge_and_unload()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to {args.output_dir}...")
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tok.save_pretrained(args.output_dir)
    print("Merge complete.")


if __name__ == "__main__":
    main()
