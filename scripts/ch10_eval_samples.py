"""Chapter 10.8: Evaluate generations on fixed situations (improvement loop)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_ADAPTER = Path("log/ch10_lora_adapter/adapter")


def build_prompt(situation: str) -> str:
    return f"【状況】{situation}\n霊夢:"

EVAL_SITUATIONS = [
    "ボス撃破直後",
    "初見のステージ",
    "ゲームオーバー",
    "視聴者コメント",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ch10 batch eval for improvement loop")
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--output", type=Path, default=Path("log/ch10_eval.jsonl"))
    return parser.parse_args()


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    if not args.adapter.exists():
        raise SystemExit(f"Adapter not found: {args.adapter}")

    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    cfg_path = args.adapter / "adapter_config.json"
    base_name = json.loads(cfg_path.read_text())["base_model_name_or_path"]
    base_model = AutoModelForCausalLM.from_pretrained(base_name)
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for situation in EVAL_SITUATIONS:
            prompt = build_prompt(situation)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    pad_token_id=tokenizer.pad_token_id,
                )
            text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            record = {"situation": situation, "generated": text}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"\n[{situation}]\n{text}\n")

    print(f"Wrote eval log: {args.output}")
    print("OK: Review outputs, add bad cases to ch10_dialogues.jsonl, re-train.")


if __name__ == "__main__":
    main()
