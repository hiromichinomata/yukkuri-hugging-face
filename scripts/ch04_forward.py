"""Chapter 4-A: Manual forward pass without pipeline."""

from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def predict(text: str, model_id: str = "distilbert-base-uncased-finetuned-sst-2-english") -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    print("input_ids shape:", tuple(inputs["input_ids"].shape))
    print("attention_mask shape:", tuple(inputs["attention_mask"].shape))

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    probs = torch.softmax(logits, dim=-1)
    pred_id = int(probs.argmax(dim=-1).item())
    label = model.config.id2label[pred_id]
    confidence = float(probs[0, pred_id])

    print(f"\ntext: {text!r}")
    print(f"predicted label: {label} (confidence={confidence:.4f})")
    print("all logits:", [round(x, 4) for x in logits[0].tolist()])


def main() -> None:
    samples = [
        "This course is surprisingly easy to follow!",
        "I could not understand a single word.",
    ]
    for text in samples:
        predict(text)
        print("-" * 40)


if __name__ == "__main__":
    main()
