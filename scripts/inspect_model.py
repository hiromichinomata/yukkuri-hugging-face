#!/usr/bin/env python3
"""Inspect cached Hub model files and show config excerpt."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import scan_cache_dir, snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List files for a cached Hub model and show config.json excerpt.",
    )
    parser.add_argument(
        "--model-id",
        required=True,
        help='Hub model ID, e.g. "distilbert-base-uncased-finetuned-sst-2-english"',
    )
    return parser.parse_args()


def human_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024**3:
        return f"{num_bytes / 1024**2:.1f} MB"
    return f"{num_bytes / 1024**3:.2f} GB"


def find_repo_in_cache(model_id: str) -> Path | None:
    cache_info = scan_cache_dir()
    needle = model_id.replace("/", "--")
    for repo in cache_info.repos:
        if needle in repo.repo_id.replace("/", "--") or repo.repo_id.endswith(model_id):
            if repo.revisions:
                return Path(repo.revisions[0].snapshot_path)
    return None


def main() -> None:
    args = parse_args()
    print(f"Model ID: {args.model_id}")

    local_path = find_repo_in_cache(args.model_id)
    if local_path is None:
        print("Not found in cache. Downloading snapshot first...")
        print("(First download may take several minutes.)")
        local_path = Path(snapshot_download(repo_id=args.model_id))

    print(f"Snapshot path: {local_path}")

    files = sorted(local_path.iterdir(), key=lambda p: p.name)
    print(f"\nFiles ({len(files)}):")
    for file_path in files:
        if file_path.is_file():
            size = human_size(file_path.stat().st_size)
            print(f"  {file_path.name:<40} {size:>10}")

    config_path = local_path / "config.json"
    if config_path.exists():
        with config_path.open(encoding="utf-8") as f:
            config = json.load(f)
        print("\nconfig.json (excerpt):")
        excerpt = {
            k: config[k]
            for k in (
                "model_type",
                "architectures",
                "num_labels",
                "vocab_size",
                "hidden_size",
            )
            if k in config
        }
        print(json.dumps(excerpt, indent=2, ensure_ascii=False))
    else:
        print("\nconfig.json not found in snapshot.")


if __name__ == "__main__":
    main()
