"""Hugging Face Spaces entry point for Chapter 10 (optional).

Upload your trained adapter to Hub, set ADAPTER_ID below, and push as app.py.
"""

from __future__ import annotations

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# After pushing adapter: your-username/yukkuri-comment-lora
ADAPTER_ID = "your-username/yukkuri-comment-lora"
BASE_MODEL_ID = "rinna/japanese-gpt2-medium"

print(f"Loading base: {BASE_MODEL_ID}")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_ID)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID)
model = PeftModel.from_pretrained(base, ADAPTER_ID)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)


def predict(situation: str) -> str:
    if not situation or not situation.strip():
        return "【状況】を入力してのだ。"
    prompt = f"【状況】{situation.strip()}\n霊夢:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.85,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


with gr.Blocks(title="Yukkuri Comment Bot") as demo:
    gr.Markdown("# ゆっくり実況コメント Bot（第10章 Space 用）")
    situation = gr.Textbox(label="【状況】", lines=2)
    output = gr.Textbox(label="生成結果", lines=8)
    gr.Button("生成").click(predict, situation, output)
    gr.Examples(
        examples=[["ボス撃破直後"], ["ゲームオーバー"], ["配信終了"]],
        inputs=situation,
    )

if __name__ == "__main__":
    demo.launch()
