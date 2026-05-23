"""Chapter 7-B: Save and inspect a LoRA adapter without the full base weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE = "distilgpt2"
DEFAULT_ADAPTER = "log/ch07_lora_adapter/adapter"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Save / inspect LoRA adapter")
    parser.add_argument("--base", default=DEFAULT_BASE, help="Base model id")
    parser.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER,
        help="Path to LoRA adapter directory",
    )
    parser.add_argument(
        "--export",
        default="log/ch07_lora_adapter/export",
        help="Directory to copy adapter metadata for sharing",
    )
    return parser.parse_args()


def adapter_size_mb(adapter_dir: Path) -> float:
    total = sum(f.stat().st_size for f in adapter_dir.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def main() -> None:
    args = parse_args()
    adapter_dir = Path(args.adapter)
    export_dir = Path(args.export)

    if not adapter_dir.exists():
        raise SystemExit(
            f"Adapter not found: {adapter_dir}\n"
            "Run scripts/ch07_lora_train.py first (Chapter 7-A)."
        )

    config = PeftConfig.from_pretrained(adapter_dir)
    print("PeftConfig:")
    print(f"  peft_type: {config.peft_type}")
    print(f"  base_model_name_or_path: {config.base_model_name_or_path}")
    print(f"  r (rank): {config.r}")
    print(f"  target_modules: {config.target_modules}")
    print(f"  adapter size: {adapter_size_mb(adapter_dir):.2f} MB")

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    base_model = AutoModelForCausalLM.from_pretrained(args.base)
    model = PeftModel.from_pretrained(base_model, adapter_dir)

    prompt = "Reimu: What did we learn about LoRA?\nMarisa:"
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=40, do_sample=False)
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\nSample generation with adapter:")
    print(text)

    export_dir.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        src = adapter_dir / name
        if src.exists():
            (export_dir / name).write_bytes(src.read_bytes())

    readme = {
        "title": "yukkuri-hf-ch07-lora-demo",
        "base_model": args.base,
        "task": "causal_lm",
        "notes": "Adapter-only export from Chapter 7-B. Upload this folder to Hub.",
    }
    (export_dir / "adapter_card.json").write_text(
        json.dumps(readme, indent=2), encoding="utf-8"
    )
    print(f"\nExported shareable adapter files to: {export_dir}")
    print("OK: Chapter 7-B adapter save / inspect complete")


if __name__ == "__main__":
    main()
