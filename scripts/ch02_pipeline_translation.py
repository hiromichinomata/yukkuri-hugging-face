#!/usr/bin/env python3
"""English to Japanese translation via transformers pipeline."""

from __future__ import annotations

import argparse

from transformers import pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Translate English text to Japanese.")
    parser.add_argument(
        "--text",
        required=True,
        help="English source sentence.",
    )
    parser.add_argument(
        "--model",
        default="Helsinki-NLP/opus-mt-en-ja",
        help="Hub translation model ID.",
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
    print(f"Loading pipeline: translation_en_to_ja / {args.model}")
    print("(First run downloads weights from the Hub; may take a few minutes.)")

    translator = pipeline(
        "translation_en_to_ja",
        model=args.model,
        device=args.device,
    )

    result = translator(args.text)[0]
    translation = result.get("translation_text", result)
    print(f"\nEN: {args.text}")
    print(f"JA: {translation}")


if __name__ == "__main__":
    main()
