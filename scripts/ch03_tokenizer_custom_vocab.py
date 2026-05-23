#!/usr/bin/env python3
"""Add a custom token to a tokenizer and save locally."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add new tokens to a tokenizer and compare tokenization.",
    )
    parser.add_argument(
        "--model",
        default="distilbert-base-uncased-finetuned-sst-2-english",
        help="Hub model ID to load tokenizer from.",
    )
    parser.add_argument(
        "--new-token",
        action="append",
        required=True,
        help='Token to add (repeatable). Example: --new-token "ゆっくり"',
    )
    parser.add_argument(
        "--text",
        default="ゆっくりしていこうね",
        help="Sample text to tokenize before/after adding tokens.",
    )
    parser.add_argument(
        "--output-dir",
        default="./models/tokenizer-custom",
        help="Directory to save the extended tokenizer.",
    )
    return parser.parse_args()


def show_tokens(tokenizer, text: str, prefix: str) -> None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    print(f"{prefix}: tokens={tokens}")
    print(f"{prefix}: ids={ids}")


def main() -> None:
    args = parse_args()
    print(f"Loading tokenizer: {args.model}")
    print("(First run may download tokenizer files from the Hub.)")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print(f"\nSample text: {args.text}")
    show_tokens(tokenizer, args.text, "Before add")

    num_added = tokenizer.add_tokens(args.new_token)
    print(f"\nAdded {num_added} token(s): {args.new_token}")

    for token in args.new_token:
        token_id = tokenizer.convert_tokens_to_ids(token)
        print(f"New token id for {token!r}: {token_id}")

    show_tokens(tokenizer, args.text, "After add")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(out)
    print(f"\nSaved to: {out.resolve()}")
    print(
        "Note: extending vocab changes embedding size; "
        "fine-tune the model (Ch.6–7) before expecting better semantics."
    )


if __name__ == "__main__":
    main()
