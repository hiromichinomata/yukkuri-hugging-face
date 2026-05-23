"""Chapter 6-A/B: Fine-tune a text classifier with Trainer."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


MODEL_ID = "distilbert-base-uncased"
DEFAULT_DATASET = "ag_news"


def build_datasets(dataset_name: str, max_train: int, max_eval: int) -> tuple[DatasetDict, list[str]]:
    if dataset_name == "local_csv":
        import sys

        scripts_dir = Path(__file__).resolve().parent
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from ch05_csv_to_dataset import csv_to_dataset

        repo_root = Path(__file__).resolve().parents[1]
        csv_path = repo_root / "scripts" / "data" / "ch05_sample_reviews.csv"
        raw = csv_to_dataset(csv_path)
        label_names = ["negative", "positive"]
    else:
        raw = load_dataset(dataset_name)
        label_names = raw["train"].features["label"].names

    train = raw["train"].shuffle(seed=42).select(range(min(max_train, len(raw["train"]))))
    eval_split = raw["test"] if "test" in raw else raw["validation"]
    eval_ds = eval_split.shuffle(seed=42).select(range(min(max_eval, len(eval_split))))
    return DatasetDict(train=train, eval=eval_ds), label_names


def tokenize_dataset(ds: DatasetDict, tokenizer) -> DatasetDict:
    text_column = "text"

    def preprocess(batch):
        return tokenizer(batch[text_column], truncation=True)

    tokenized = {}
    for split_name, split_ds in ds.items():
        tokenized[split_name] = split_ds.map(
            preprocess,
            batched=True,
            remove_columns=[text_column],
        )
    return DatasetDict(tokenized)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    accuracy = (preds == labels).mean().item()
    return {"accuracy": accuracy}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chapter 6 fine-tuning demo")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="HF dataset name or local_csv")
    parser.add_argument("--max-train", type=int, default=800, help="subset size for quick runs")
    parser.add_argument("--max-eval", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--output-dir", default="log/ch06_finetune")
    parser.add_argument("--report-to", default="tensorboard", choices=["tensorboard", "wandb", "none"])
    parser.add_argument("--push-to-hub", action="store_true", help="requires HF login and --hub-model-id")
    parser.add_argument("--hub-model-id", default="", help="e.g. yourname/yukkuri-distilbert-ag-news-demo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(42)

    raw, label_names = build_datasets(args.dataset, args.max_train, args.max_eval)
    num_labels = len(label_names)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenized = tokenize_dataset(raw, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=num_labels,
        id2label={i: name for i, name in enumerate(label_names)},
        label2id={name: i for i, name in enumerate(label_names)},
    )

    report_to = [] if args.report_to == "none" else [args.report_to]
    if args.report_to == "wandb" and not os.getenv("WANDB_API_KEY"):
        print("WANDB_API_KEY is not set. Falling back to tensorboard.")
        report_to = ["tensorboard"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=20,
        report_to=report_to,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id or None,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["eval"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("Starting fine-tuning...")
    train_result = trainer.train()
    metrics = trainer.evaluate()
    print("train loss:", round(train_result.training_loss, 4))
    print("eval metrics:", {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})

    save_dir = output_dir / "final"
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    print("saved to:", save_dir)

    if args.push_to_hub:
        if not args.hub_model_id:
            raise ValueError("--push-to-hub requires --hub-model-id")
        trainer.push_to_hub()
        print("pushed to Hub:", args.hub_model_id)


if __name__ == "__main__":
    main()
