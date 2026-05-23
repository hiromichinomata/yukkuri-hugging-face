"""Chapter 6-C helper: Push an already fine-tuned local checkpoint to the Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload a local fine-tuned checkpoint to HF Hub")
    parser.add_argument(
        "--checkpoint-dir",
        default="log/ch06_finetune/final",
        help="directory saved by ch06_finetune.py",
    )
    parser.add_argument(
        "--hub-model-id",
        required=True,
        help="target repo id, e.g. yourname/yukkuri-distilbert-demo",
    )
    parser.add_argument("--private", action="store_true", help="create/use a private repo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = Path(args.checkpoint_dir)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Run ch06_finetune.py first."
        )

    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    model.push_to_hub(args.hub_model_id, private=args.private)
    tokenizer.push_to_hub(args.hub_model_id, private=args.private)
    print("upload complete:", f"https://huggingface.co/{args.hub_model_id}")


if __name__ == "__main__":
    main()
