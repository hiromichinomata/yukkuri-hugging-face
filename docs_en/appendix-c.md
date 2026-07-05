# Appendix C: Model Selection Flowchart

> Decision guide for "which model to pick" from Chapters 1, 4, and 10.

---

**Reimu**  
There are too many models on the Hub — I can't choose…

**Marisa**  
Prune by task, language, and GPU, ZE. Follow the flow below and you'll usually land on one.

---

## C.1 Overall flow (text version)

```
Start: What do you want to do?
│
├─ Text classification / sentiment → Encoder family (BERT / DistilBERT)
│                              pipeline("sentiment-analysis")
│
├─ Translation / summarization / QA → Task-specific or multilingual Seq2Seq
│                              pipeline("translation"), etc.
│
├─ Image classification / detection → ViT / DETR, etc. (Ch. 2 Vision)
│
├─ Speech-to-text → Whisper family
│
└─ Text generation / chat → Causal LM (GPT-2 / LLaMA family)
                               For Japanese, rinna, etc.

        ↓ Multiple model candidates

    Language? — Japanese required → prefer Japanese-trained models
        │
    GPU memory? — tight → Distil family / LoRA / 8bit
        │
    License OK? — No → pick another model (Ch. 1, 1.4)
        │
    Check limits and training data in the Model Card
        │
    Try small → pipeline or ch02 scripts
        │
    If not enough → FT (Ch. 6) or LoRA (Ch. 7)
```

---

## C.2 Mermaid flow (view in a Mermaid viewer)

```mermaid
flowchart TD
    A[What task?] --> B{Need generation?}
    B -->|No| C[Encoder: BERT / DistilBERT]
    B -->|Yes| D[Causal LM: GPT / LLaMA family]
    C --> E{Japanese?}
    D --> E
    E -->|Yes| F[Search Japanese models on the Hub]
    E -->|No| G[Try English-base models]
    F --> H{Enough VRAM?}
    G --> H
    H -->|No| I[LoRA / small model / Colab]
    H -->|Yes| J[Full FT is also OK]
    I --> K[Check Model Card and license]
    J --> K
    K --> L[Smoke test with pipeline]
```

---

## C.3 Starting points by task (IDs used in this book)

| Task | Example in this book | Size |
|------|----------------------|------|
| Sentiment (EN) | `distilbert-base-uncased-finetuned-sst-2-english` | Small |
| Sentiment (JA) | `daigo/bert-base-japanese-sentiment` etc. (Ch. 2) | Medium |
| Translation | `staka/fugumoji-enja` etc. (Ch. 2) | Medium |
| Classification FT | `distilbert-base-uncased` + custom data (Ch. 6) | Small |
| LoRA demo | `distilgpt2` / `rinna/japanese-gpt2-medium` | Small–medium |
| Vision | `google/vit-base-patch16-224` (Ch. 2) | Medium |
| Speech | `openai/whisper-tiny` (Ch. 2) | Small |

---

## C.4 Selection checklist

On the Hub model page, check these **top to bottom**.

- [ ] **Task** (Tags: `text-classification`, `text-generation`, etc.)
- [ ] **Language** (includes Japanese if needed)
- [ ] **Downloads and last updated** (not too stale)
- [ ] **Model Card** (training data, limits, bias)
- [ ] **License** (commercial use OK? attribution required?)
- [ ] **Inference example** (README code runs)
- [ ] **Fits your GPU** (parameter count, quantization available)

---

## C.5 Failure patterns and what to try next

| When it fails | Next move |
|---------------|-----------|
| Japanese breaks | Switch to Japanese pretrained |
| OOM | Smaller model / lower batch / LoRA / 8bit |
| Too slow | Distil family / Ch. 8 batch benchmarks |
| Tone doesn't match | Add data + LoRA (Ch. 10) |
| License NG | Pick another; prefer Apache / MIT for commercial use |

---

## Reimu's Notebook (Appendix C)

1. Narrow in order: **task → language → VRAM → license**.  
2. **Try small with pipeline first**.  
3. Skipping the Hub **Model Card** bites you later.
