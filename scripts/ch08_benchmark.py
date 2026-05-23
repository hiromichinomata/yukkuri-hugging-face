"""Chapter 8-A: Benchmark inference throughput at different batch sizes."""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch inference benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--batch-sizes",
        default="1,2,4,8",
        help="Comma-separated batch sizes to test",
    )
    parser.add_argument("--seq-len", type=int, default=128, help="Input length")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=10, help="Timed iterations")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for inference",
    )
    return parser.parse_args()


def resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_batch(tokenizer, texts: list[str], seq_len: int) -> dict:
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="pt",
    )


def benchmark(
    model,
    tokenizer,
    batch_size: int,
    seq_len: int,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict:
    sample = "This chapter measures batch inference throughput for Hugging Face models."
    texts = [sample] * batch_size

    model.eval()
    inputs = make_batch(tokenizer, texts, seq_len)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        for _ in range(warmup):
            model(**inputs)

        latencies = []
        for _ in range(iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - start)

    total_samples = batch_size * iters
    total_time = sum(latencies)
    throughput = total_samples / total_time
    return {
        "batch_size": batch_size,
        "latency_ms": statistics.mean(latencies) * 1000,
        "throughput_samples_per_sec": throughput,
    }


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]

    print(f"Model: {args.model}")
    print(f"Device: {device}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Warmup: {args.warmup}, timed iters: {args.iters}\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.to(device)

    print(f"{'batch':>6} | {'latency(ms)':>12} | {'samples/sec':>12}")
    print("-" * 36)

    results = []
    for bs in batch_sizes:
        row = benchmark(
            model,
            tokenizer,
            batch_size=bs,
            seq_len=args.seq_len,
            warmup=args.warmup,
            iters=args.iters,
            device=device,
        )
        results.append(row)
        print(
            f"{row['batch_size']:>6} | "
            f"{row['latency_ms']:>12.2f} | "
            f"{row['throughput_samples_per_sec']:>12.1f}"
        )

    best = max(results, key=lambda r: r["throughput_samples_per_sec"])
    print(
        f"\nBest throughput at batch_size={best['batch_size']} "
        f"({best['throughput_samples_per_sec']:.1f} samples/sec)"
    )
    print("OK: Chapter 8-A batch benchmark complete")


if __name__ == "__main__":
    main()
