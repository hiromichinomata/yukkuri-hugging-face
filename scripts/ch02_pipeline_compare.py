#!/usr/bin/env python3
"""Compare pipeline models on the same task (latency + output)."""

from __future__ import annotations

import argparse
import time

from transformers import pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the same pipeline task with multiple models and compare timing.",
    )
    parser.add_argument(
        "--task",
        default="sentiment-analysis",
        help='Pipeline task name, e.g. "sentiment-analysis".',
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Input text for inference.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="One or more Hub model IDs.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Timed runs per model (after warmup).",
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

    for model_id in args.models:
        print(f"\nModel: {model_id}")
        print("(First load may download from the Hub and is excluded from avg timing.)")

        pipe = pipeline(args.task, model=model_id, device=args.device)

        # Warmup + first result display
        first = pipe(args.text)
        print(f"  Result: {first}")

        if args.runs < 1:
            continue

        start = time.perf_counter()
        for _ in range(args.runs):
            pipe(args.text)
        elapsed = time.perf_counter() - start
        avg = elapsed / args.runs
        print(f"  Avg time ({args.runs} runs, excl. 1st load): {avg:.3f} s")


if __name__ == "__main__":
    main()
