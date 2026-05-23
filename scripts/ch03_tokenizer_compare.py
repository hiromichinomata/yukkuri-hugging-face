#!/usr/bin/env python3
"""Compare tokenization across multiple Hub models."""

from __future__ import annotations

import argparse

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show how different tokenizers split the same text.",
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Input text to tokenize.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="One or more Hub model IDs (tokenizer loaded from each).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Text: {args.text}\n")

    for model_id in args.models:
        print(f"--- {model_id} ---")
        print("(First run may download tokenizer files from the Hub.)")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        encoded = tokenizer.encode(args.text, add_special_tokens=True)
        tokens = tokenizer.convert_ids_to_tokens(encoded)

        print(f"Tokenizer: {type(tokenizer).__name__}")
        print(f"Vocab size: {tokenizer.vocab_size}")
        print(f"Tokens: {tokens}")
        print(f"IDs (first 16): {encoded[:16]}")
        print(f"Decoded: {tokenizer.decode(encoded)}\n")


if __name__ == "__main__":
    main()
