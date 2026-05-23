"""Hugging Face Spaces entry point (Chapter 9-B).

Deploy by creating a Space with Gradio SDK and pushing this file as app.py.
"""

import gradio as gr
from transformers import pipeline

MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"

print(f"Loading model: {MODEL_ID}")
classifier = pipeline("sentiment-analysis", model=MODEL_ID)


def predict(text: str):
    if not text or not text.strip():
        return {"POSITIVE": 0.0, "NEGATIVE": 0.0}
    results = classifier(text)
    if isinstance(results[0], list):
        results = results[0]
    return {item["label"]: item["score"] for item in results}


with gr.Blocks(title="Yukkuri HF Space Demo") as demo:
    gr.Markdown(
        "# Yukkuri Hugging Face — Sentiment Demo\n"
        "Chapter 9 Space template. CPU Basic works for this tiny model."
    )
    text_in = gr.Textbox(label="Text", lines=3)
    label_out = gr.Label(label="Sentiment")
    text_in.submit(predict, inputs=text_in, outputs=label_out)
    gr.Examples(
        examples=[
            ["Learning LoRA on Colab is awesome!"],
            ["My GPU ran out of memory again."],
        ],
        inputs=text_in,
    )

if __name__ == "__main__":
    demo.launch()
