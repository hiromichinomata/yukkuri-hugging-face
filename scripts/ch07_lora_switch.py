"""Chapter 7-C: Switch between multiple LoRA adapters on one base model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE = "distilgpt2"
DEFAULT_ADAPTER_A = "log/ch07_lora_adapter/adapter"
DEFAULT_ADAPTER_B = "log/ch07_lora_adapter_b/adapter"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare LoRA adapters")
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--adapter-a", default=DEFAULT_ADAPTER_A)
    parser.add_argument("--adapter-b", default=DEFAULT_ADAPTER_B)
    parser.add_argument(
        "--create-demo-b",
        action="store_true",
        help="Create a second demo adapter if missing (different rank)",
    )
    parser.add_argument(
        "--prompt",
        default="Reimu: Explain LoRA in one sentence.\nMarisa:",
    )
    return parser.parse_args()


def generate(model, tokenizer, prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=50, do_sample=False)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def create_demo_adapter_b(base_model_id: str, output: Path) -> None:
    """Build a tiny second adapter so comparison works out of the box."""
    from datasets import Dataset
    from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model_id)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["c_attn"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)

    texts = [
        "Reimu: Spaces can host Gradio demos.\n"
        "Marisa: Share your model with a URL, easy!",
        "Reimu: Batch inference improves throughput.\n"
        "Marisa: Measure before you optimize, ze!",
    ]
    ds = Dataset.from_dict({"text": texts})

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=64,
            padding="max_length",
        )

    ds = ds.map(tokenize, batched=True, remove_columns=["text"])
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output / "tmp"),
            num_train_epochs=2,
            per_device_train_batch_size=2,
            learning_rate=3e-4,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            use_cpu=not torch.cuda.is_available(),
        ),
        train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    trainer.train()
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    print(f"Created demo adapter B at {output}")


def main() -> None:
    args = parse_args()
    adapter_a = Path(args.adapter_a)
    adapter_b = Path(args.adapter_b)

    if args.create_demo_b and not adapter_b.exists():
        create_demo_adapter_b(args.base, adapter_b)

    if not adapter_a.exists():
        raise SystemExit(
            f"Adapter A not found: {adapter_a}\n"
            "Run scripts/ch07_lora_train.py first."
        )
    if not adapter_b.exists():
        raise SystemExit(
            f"Adapter B not found: {adapter_b}\n"
            "Run with --create-demo-b or train a second adapter."
        )

    tokenizer = AutoTokenizer.from_pretrained(adapter_a)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Base model: {args.base}")
    print(f"Prompt:\n{args.prompt}\n")

    base = AutoModelForCausalLM.from_pretrained(args.base)
    model_a = PeftModel.from_pretrained(base, adapter_a)
    print("=== Adapter A ===")
    print(generate(model_a, tokenizer, args.prompt))

    base = AutoModelForCausalLM.from_pretrained(args.base)
    model_b = PeftModel.from_pretrained(base, adapter_b)
    print("\n=== Adapter B ===")
    print(generate(model_b, tokenizer, args.prompt))

    print("\nTip: use model.load_adapter() / set_adapter() to hot-swap at runtime.")
    print("OK: Chapter 7-C adapter switch complete")


if __name__ == "__main__":
    main()
