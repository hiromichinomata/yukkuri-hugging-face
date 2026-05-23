#!/usr/bin/env python3
"""Chunk long text with truncation/stride and run batch sentiment inference."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tokenize long text into chunks and classify each chunk.",
    )
    parser.add_argument(
        "--model",
        default="distilbert-base-uncased-finetuned-sst-2-english",
        help="Hub model ID for sequence classification.",
    )
    parser.add_argument(
        "--text-file",
        default=None,
        help="Optional path to a text file. If omitted, uses a built-in long sample.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Max tokens per chunk (including special tokens).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=64,
        help="Stride for overlapping chunks (tokenizer overflow stride).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help='Torch device string, e.g. "cpu" or "cuda:0".',
    )
    return parser.parse_args()


def load_text(path: str | None) -> str:
    if path is None:
        return ("Hugging Face is great. " * 80).strip()
    return Path(path).read_text(encoding="utf-8")


def main() -> None:
    args = parse_args()
    text = load_text(args.text_file)

    print(f"Loading model + tokenizer: {args.model}")
    print("(First run downloads weights from the Hub; may take a few minutes.)")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.eval()
    device = torch.device(args.device)
    model.to(device)

    encoded = tokenizer(
        text,
        truncation=True,
        max_length=args.max_length,
        stride=args.stride,
        return_overflowing_tokens=True,
        return_tensors="pt",
    )

    num_chunks = encoded["input_ids"].shape[0]
    print(f"Chunks: {num_chunks} (max_length={args.max_length}, stride={args.stride})\n")

    id2label = model.config.id2label
    labels: list[str] = []

    with torch.no_grad():
        for i in range(num_chunks):
            input_ids = encoded["input_ids"][i].unsqueeze(0).to(device)
            attention_mask = encoded["attention_mask"][i].unsqueeze(0).to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            pred_id = int(logits.argmax(dim=-1).item())
            label = id2label[pred_id]
            score = torch.softmax(logits, dim=-1)[0, pred_id].item()
            labels.append(label)
            print(f"Chunk {i} -> {label} ({score:.4f})")

    majority = Counter(labels).most_common(1)[0][0]
    print(f"\nMajority vote: {majority}")


if __name__ == "__main__":
    main()
