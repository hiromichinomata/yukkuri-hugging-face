#!/usr/bin/env python3
"""Download a model snapshot from Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a model repository snapshot from the Hub.",
    )
    parser.add_argument(
        "--model-id",
        required=True,
        help='Hub model ID, e.g. "distilbert-base-uncased-finetuned-sst-2-english"',
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional local directory. Default: Hub cache only.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Git revision (branch, tag, or commit). Default: main.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    kwargs: dict = {"repo_id": args.model_id, "repo_type": "model"}
    if args.revision:
        kwargs["revision"] = args.revision
    if args.output_dir:
        kwargs["local_dir"] = args.output_dir
        kwargs["local_dir_use_symlinks"] = False

    print(f"Downloading snapshot for: {args.model_id}")
    if args.output_dir:
        print(f"Output directory: {Path(args.output_dir).resolve()}")
    print("(First download may take several minutes depending on model size.)")

    path = snapshot_download(**kwargs)
    print(f"Local path: {path}")
    print("Done. Run inspect_model.py with the same --model-id to list files.")


if __name__ == "__main__":
    main()
