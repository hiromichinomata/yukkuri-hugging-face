"""Chapter 9-A: Local Gradio demo for text classification."""

from __future__ import annotations

import argparse

import gradio as gr
from transformers import pipeline

DEFAULT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradio text classification demo")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a temporary public Gradio link",
    )
    return parser.parse_args()


def build_demo(classifier) -> gr.Blocks:
    def predict(text: str):
        if not text.strip():
            return {"POSITIVE": 0.0, "NEGATIVE": 0.0}
        results = classifier(text)
        if isinstance(results[0], list):
            results = results[0]
        return {item["label"]: item["score"] for item in results}

    with gr.Blocks(title="Yukkuri HF Ch09 Demo") as demo:
        gr.Markdown(
            "# 第9章デモ: テキスト感情分析\n"
            "第2章の `pipeline` を Gradio UI に載せた例だZE。"
        )
        with gr.Row():
            text_in = gr.Textbox(
                label="Input text",
                placeholder="I love Hugging Face!",
                lines=3,
            )
            label_out = gr.Label(label="Prediction", num_top_classes=2)
        examples = gr.Examples(
            examples=[
                ["This book makes Hugging Face easy to learn!"],
                ["I am worried about CUDA out of memory."],
                ["Gradio demos are fun to share."],
            ],
            inputs=text_in,
        )
        text_in.change(fn=predict, inputs=text_in, outputs=label_out)
        gr.Markdown(
            "Deploy this app to **Hugging Face Spaces** with `app.py` (Hands-on 9-B)."
        )
    return demo


def main() -> None:
    args = parse_args()
    print(f"Loading pipeline: {args.model}")
    classifier = pipeline("sentiment-analysis", model=args.model)

    demo = build_demo(classifier)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
