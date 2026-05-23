"""Chapter 5-C: Convert a local CSV file into a Hugging Face Dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict


def csv_to_dataset(csv_path: Path) -> DatasetDict:
    df = pd.read_csv(csv_path)
    required = {"text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV must contain columns: {sorted(required)}. Missing: {sorted(missing)}")

    label2id = {"negative": 0, "positive": 1}
    df["label_id"] = df["label"].map(label2id)
    if df["label_id"].isna().any():
        bad = df[df["label_id"].isna()]["label"].unique().tolist()
        raise ValueError(f"Unknown labels in CSV: {bad}")

    dataset = Dataset.from_pandas(df[["text", "label_id"]], preserve_index=False)
    dataset = dataset.rename_column("label_id", "label")
    split = dataset.train_test_split(test_size=0.34, seed=42, stratify_by_column="label")
    return DatasetDict({"train": split["train"], "test": split["test"]})


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    csv_path = repo_root / "scripts" / "data" / "ch05_sample_reviews.csv"

    ds = csv_to_dataset(csv_path)
    print("loaded from:", csv_path)
    print("splits:", {name: len(split) for name, split in ds.items()})
    print("features:", ds["train"].features)
    print("\ntrain rows:")
    for row in ds["train"]:
        label_name = "positive" if row["label"] == 1 else "negative"
        print(f"  [{label_name}] {row['text']}")


if __name__ == "__main__":
    main()
