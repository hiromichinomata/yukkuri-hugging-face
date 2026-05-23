"""Chapter 7-A: LoRA fine-tuning for a small causal language model."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

DEFAULT_MODEL = "distilgpt2"
DEFAULT_OUTPUT = "log/ch07_lora_adapter"


def build_tiny_dataset() -> Dataset:
    """Minimal instruction-style snippets for demo fine-tuning."""
    texts = [
        "Reimu: Hugging Face Hub is like GitHub for AI models.\n"
        "Marisa: Push your LoRA adapter and share it with the world!",
        "Reimu: LoRA trains only a small adapter, not the whole model.\n"
        "Marisa: That saves GPU memory and disk space, ze!",
        "Reimu: Can I fine-tune on my laptop?\n"
        "Marisa: With PEFT and a tiny model, yes you can!",
        "Reimu: What is a tokenizer again?\n"
        "Marisa: It turns text into token IDs the model understands.",
        "Reimu: Trainer saved a checkpoint last chapter.\n"
        "Marisa: This chapter we attach LoRA and train even lighter!",
    ]
    return Dataset.from_dict({"text": texts})


def tokenize_dataset(tokenizer: AutoTokenizer, dataset: Dataset) -> Dataset:
    def tokenize(batch: dict) -> dict:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=128,
            padding="max_length",
        )

    return dataset.map(tokenize, batched=True, remove_columns=["text"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tune distilgpt2")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Base model id")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Directory to save LoRA adapter",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument(
        "--rank",
        type=int,
        default=8,
        help="LoRA rank (r). Higher = more capacity, more memory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["c_attn", "c_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = tokenize_dataset(tokenizer, build_tiny_dataset())

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        learning_rate=args.lr,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=not __import__("torch").cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        ),
    )

    print("Starting LoRA training...")
    trainer.train()

    adapter_path = output_dir / "adapter"
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"Saved LoRA adapter to: {adapter_path}")
    print("OK: Chapter 7-A LoRA training complete")


if __name__ == "__main__":
    main()
