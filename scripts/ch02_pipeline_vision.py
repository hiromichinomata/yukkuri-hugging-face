#!/usr/bin/env python3
"""Image classification demo via transformers pipeline."""

from __future__ import annotations

import argparse

from transformers import pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify an image from URL or local path.")
    parser.add_argument(
        "--image-url",
        default=(
            "https://huggingface.co/datasets/huggingface/documentation-images/"
            "resolve/main/pipeline-cat-chonk.jpeg"
        ),
        help="Image URL or local file path.",
    )
    parser.add_argument(
        "--model",
        default="google/vit-base-patch16-224",
        help="Hub image-classification model ID.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top labels to print.",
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
    print(f"Loading pipeline: image-classification / {args.model}")
    print("(First run downloads weights from the Hub; may take several minutes.)")

    classifier = pipeline(
        "image-classification",
        model=args.model,
        device=args.device,
    )

    results = classifier(args.image_url)
    print(f"\nImage: {args.image_url}")
    for rank, item in enumerate(results[: args.top_k], start=1):
        print(f"  {rank}. {item['label']}: {item['score']:.4f}")


if __name__ == "__main__":
    main()
