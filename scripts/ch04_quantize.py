"""Chapter 4-C (optional): Load a model in 8-bit to save memory."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_model_8bit(model_id: str = "gpt2"):
    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    return tokenizer, model


def main() -> None:
    model_id = "gpt2"
    prompt = "Quantized models use less VRAM when"

    try:
        tokenizer, model = load_model_8bit(model_id)
    except ImportError as exc:
        print("bitsandbytes is not installed. Install with:")
        print("  pip install bitsandbytes accelerate")
        print(f"detail: {exc}")
        return
    except Exception as exc:  # noqa: BLE001 - demo script
        print("8-bit loading failed on this machine (CPU-only env is common).")
        print(f"detail: {exc}")
        return

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)

    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=25, pad_token_id=tokenizer.eos_token_id)

    text = tokenizer.decode(out[0], skip_special_tokens=True)
    print("model dtype / device:", next(model.parameters()).dtype, next(model.parameters()).device)
    print("generated:", text)


if __name__ == "__main__":
    main()
