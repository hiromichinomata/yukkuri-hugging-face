#!/usr/bin/env python3
"""Japanese sentiment analysis via transformers pipeline."""

from __future__ import annotations

import argparse

from transformers import pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sentiment-analysis pipeline on Japanese text.")
    parser.add_argument(
        "--model",
        default="daigo/bert-base-japanese-sentiment",
        help="Hub model ID for Japanese sentiment.",
    )
    parser.add_argument(
        "--text",
        action="append",
        required=True,
        help="Input text (repeatable). Example: --text '最高' --text '最悪'",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="Device index (-1 for CPU, 0 for first CUDA GPU).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading pipeline: sentiment-analysis / {args.model}")
    print("(First run downloads weights from the Hub; may take a few minutes.)")

    clf = pipeline(
        "sentiment-analysis",
        model=args.model,
        device=args.device,
    )

    for text in args.text:
        result = clf(text)[0]
        label = result.get("label", result)
        score = result.get("score", 0.0)
        print(f"\nText: {text}")
        print(f"  -> {label} (score={score:.4f})")


if __name__ == "__main__":
    main()
