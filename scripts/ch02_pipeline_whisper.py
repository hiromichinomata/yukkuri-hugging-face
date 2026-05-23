#!/usr/bin/env python3
"""Speech recognition demo via Whisper pipeline."""

from __future__ import annotations

import argparse

from transformers import pipeline


DEFAULT_SAMPLE_URL = (
    "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/1.flac"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe audio with Whisper pipeline.")
    parser.add_argument(
        "--audio",
        default=DEFAULT_SAMPLE_URL,
        help="Path to local audio file or URL (default: Hub sample FLAC).",
    )
    parser.add_argument(
        "--model",
        default="openai/whisper-tiny",
        help="Hub ASR model ID.",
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
    print(f"Loading pipeline: automatic-speech-recognition / {args.model}")
    print("(First run downloads weights from the Hub; may take several minutes.)")

    asr = pipeline(
        "automatic-speech-recognition",
        model=args.model,
        device=args.device,
    )

    result = asr(args.audio)
    text = result.get("text", result) if isinstance(result, dict) else result
    print(f"\nAudio: {args.audio}")
    print(f"Text: {text}")


if __name__ == "__main__":
    main()
