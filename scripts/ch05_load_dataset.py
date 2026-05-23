"""Chapter 5-A: Load a public dataset and inspect it."""

from __future__ import annotations

from datasets import load_dataset


def main() -> None:
    dataset_name = "ag_news"
    ds = load_dataset(dataset_name)

    print("dataset:", dataset_name)
    print("splits:", list(ds.keys()))
    print("features:", ds["train"].features)
    print("num_train:", len(ds["train"]))
    print("num_test:", len(ds["test"]))

    print("\n--- first 3 rows (train) ---")
    for row in ds["train"].select(range(3)):
        print(f"label={row['label']} text={row['text'][:80]!r}...")

    label_names = ds["train"].features["label"].names
    print("\nlabel names:", label_names)


if __name__ == "__main__":
    main()
