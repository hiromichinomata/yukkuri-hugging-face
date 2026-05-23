"""Chapter 5-B: Build a reusable preprocessing pipeline with map()."""

from __future__ import annotations

from datasets import load_dataset
from transformers import AutoTokenizer


MODEL_ID = "distilbert-base-uncased"


def tokenize_batch(examples, tokenizer, max_length: int = 128):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding=False,
    )


def add_label_names(example, label_names):
    example["label_name"] = label_names[example["label"]]
    return example


def main() -> None:
    ds = load_dataset("ag_news")
    label_names = ds["train"].features["label"].names

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    ds = ds.map(add_label_names, fn_kwargs={"label_names": label_names})
    tokenized = ds.map(
        lambda batch: tokenize_batch(batch, tokenizer),
        batched=True,
        remove_columns=["text"],
        desc="tokenizing",
    )

    print("columns after preprocess:", tokenized["train"].column_names)
    print("sample row:")
    row = tokenized["train"][0]
    print("  label:", row["label"], "->", row["label_name"])
    print("  input_ids length:", len(row["input_ids"]))
    print("  input_ids head:", row["input_ids"][:12])

    small = tokenized["train"].shuffle(seed=42).select(range(200))
    split = small.train_test_split(test_size=0.2, seed=42)
    print("\nsmall subset split sizes:", {k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()
