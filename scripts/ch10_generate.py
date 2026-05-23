"""Chapter 10: Generate yukkuri-style comments with LoRA adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_ADAPTER = Path("log/ch10_lora_adapter/adapter")


def build_prompt(situation: str) -> str:
    return f"【状況】{situation}\n霊夢:"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ch10 comment generation")
    parser.add_argument(
        "--adapter",
        type=Path,
        default=DEFAULT_ADAPTER,
        help="Path to saved LoRA adapter",
    )
    parser.add_argument(
        "--situation",
        default="ボス撃破直後",
        help="Game situation for the comment",
    )
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.adapter.exists():
        raise SystemExit(
            f"Adapter not found: {args.adapter}\n"
            "Run: python scripts/ch10_prepare_data.py\n"
            "     python scripts/ch10_lora_train.py"
        )

    import json

    print(f"Loading adapter from: {args.adapter}")
    cfg_path = args.adapter / "adapter_config.json"
    if not cfg_path.exists():
        raise SystemExit(f"Missing adapter_config.json in {args.adapter}")
    base_name = json.loads(cfg_path.read_text(encoding="utf-8"))[
        "base_model_name_or_path"
    ]

    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    base_model = AutoModelForCausalLM.from_pretrained(base_name)
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    prompt = build_prompt(args.situation)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            pad_token_id=tokenizer.pad_token_id,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n--- Generated ---")
    print(text)
    print("-----------------")


if __name__ == "__main__":
    main()
