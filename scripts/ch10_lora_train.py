"""Chapter 10: LoRA fine-tune yukkuri comment generator."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

# Japanese: rinna/japanese-gpt2-medium (first run downloads ~500MB)
# CPU demo: distilgpt2 (English-ish output; use for smoke test only)
DEFAULT_MODEL = "rinna/japanese-gpt2-medium"
DEFAULT_DATASET = Path("log/ch10_dataset")
DEFAULT_OUTPUT = Path("log/ch10_lora_adapter")


def detect_target_modules(model_name: str) -> list[str]:
    if "gpt2" in model_name.lower() or "rinna" in model_name.lower():
        return ["c_attn", "c_proj"]
    return ["q_proj", "v_proj"]


def tokenize_dataset(tokenizer, dataset, max_length: int):
    def tokenize(batch: dict) -> dict:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    return dataset.map(tokenize, batched=True, remove_columns=["text"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ch10 LoRA training")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use distilgpt2 for quick CPU smoke test",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_id = "distilgpt2" if args.smoke else args.model

    if not args.dataset.exists():
        raise SystemExit(
            f"Dataset not found: {args.dataset}\n"
            "Run: python scripts/ch10_prepare_data.py"
        )

    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {args.dataset}")
    dataset_dict = load_from_disk(str(args.dataset))

    print(f"Loading base model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=detect_target_modules(model_id),
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = tokenize_dataset(
        tokenizer, dataset_dict["train"], args.max_length
    )
    eval_ds = tokenize_dataset(
        tokenizer, dataset_dict["validation"], args.max_length
    )

    use_cpu = not torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        learning_rate=args.lr,
        eval_strategy="epoch",
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        use_cpu=use_cpu,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        ),
    )

    print("Starting LoRA training...")
    trainer.train()

    adapter_path = args.output / "adapter"
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"Saved adapter to: {adapter_path}")
    print("OK: Chapter 10 LoRA training complete")


if __name__ == "__main__":
    main()
