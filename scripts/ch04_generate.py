"""Chapter 4-B: Experiment with model.generate() parameters."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate_once(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 40,
    temperature: float = 1.0,
    top_p: float = 1.0,
    do_sample: bool = False,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    gen_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs.update(
            {
                "do_sample": True,
                "temperature": temperature,
                "top_p": top_p,
            }
        )

    with torch.no_grad():
        output_ids = model.generate(input_ids, attention_mask=attention_mask, **gen_kwargs)

    new_tokens = output_ids[0, input_ids.shape[1] :]
    continuation = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return prompt + continuation


def main() -> None:
    model_id = "gpt2"
    prompt = "Hugging Face lets you"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    model.eval()

    settings = [
        {"label": "greedy (default)", "do_sample": False, "max_new_tokens": 30},
        {"label": "temperature=0.9", "do_sample": True, "temperature": 0.9, "top_p": 1.0, "max_new_tokens": 30},
        {"label": "top_p=0.9", "do_sample": True, "temperature": 1.0, "top_p": 0.9, "max_new_tokens": 30},
        {"label": "longer (max_new_tokens=80)", "do_sample": True, "temperature": 0.8, "top_p": 0.95, "max_new_tokens": 80},
    ]

    for cfg in settings:
        label = cfg.pop("label")
        text = generate_once(model, tokenizer, prompt, **cfg)
        print(f"[{label}]")
        print(text)
        print("-" * 40)


if __name__ == "__main__":
    main()
