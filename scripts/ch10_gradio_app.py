"""Chapter 10: Gradio demo for yukkuri comment generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_ADAPTER = Path("log/ch10_lora_adapter/adapter")


def load_generator(adapter_path: Path):
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    base_name = tokenizer.name_or_path
    cfg_path = adapter_path / "adapter_config.json"
    if cfg_path.exists():
        base_name = json.loads(cfg_path.read_text())["base_model_name_or_path"]

    base_model = AutoModelForCausalLM.from_pretrained(base_name)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    return model, tokenizer, device


def make_predict(model, tokenizer, device, max_new_tokens: int, temperature: float, top_p: float):
    def predict(situation: str) -> str:
        if not situation.strip():
            return "状況を入力してのだ。"
        prompt = f"【状況】{situation.strip()}\n霊夢:"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.pad_token_id,
            )
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    return predict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ch10 Gradio Space demo")
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.adapter.exists():
        raise SystemExit(
            f"Adapter not found: {args.adapter}\n"
            "Train first: python scripts/ch10_lora_train.py"
        )

    print(f"Loading: {args.adapter}")
    model, tokenizer, device = load_generator(args.adapter)
    predict = make_predict(model, tokenizer, device, max_new_tokens=100, temperature=0.85, top_p=0.9)

    with gr.Blocks(title="Yukkuri Comment Bot") as demo:
        gr.Markdown(
            "# 第10章: ゆっくり実況コメント生成ボット\n"
            "【状況】を入れると、霊夢・魔理沙風のコメントを生成するデモだZE。"
        )
        situation = gr.Textbox(
            label="【状況】",
            placeholder="例: ボス撃破直後",
            lines=2,
        )
        out = gr.Textbox(label="生成結果", lines=8)
        btn = gr.Button("生成するのだ")
        gr.Examples(
            examples=[
                ["初見のステージ"],
                ["ゲームオーバー"],
                ["Space 公開直後"],
            ],
            inputs=situation,
        )
        btn.click(fn=predict, inputs=situation, outputs=out)

    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
