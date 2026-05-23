"""Chapter 10: Prepare JSONL dialogues for LoRA training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset, DatasetDict

DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "ch10_dialogues.jsonl"
DEFAULT_OUTPUT = Path("log/ch10_dataset")


def format_example(row: dict) -> str:
    """Single training text block (causal LM)."""
    return (
        f"【状況】{row['situation']}\n"
        f"霊夢: {row['reimu']}\n"
        f"魔理沙: {row['marisa']}\n"
    )


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare ch10 training dataset")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Validation split ratio",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.input)
    texts = [format_example(r) for r in rows]

    dataset = Dataset.from_dict({"text": texts})
    split = dataset.train_test_split(test_size=args.val_ratio, seed=42)
    dataset_dict = DatasetDict(train=split["train"], validation=split["test"])

    args.output.mkdir(parents=True, exist_ok=True)
    dataset_dict.save_to_disk(str(args.output))

    print(f"Loaded {len(texts)} examples from {args.input}")
    print(f"  train: {len(dataset_dict['train'])}")
    print(f"  validation: {len(dataset_dict['validation'])}")
    print(f"Saved to: {args.output}")
    print("\nSample:")
    print(dataset_dict["train"][0]["text"])
    print("OK: Chapter 10 data preparation complete")


if __name__ == "__main__":
    main()
