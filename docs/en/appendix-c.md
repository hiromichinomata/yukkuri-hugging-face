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
スタート: やりたいことは？
│
├─ テキスト分類・感情分析 ──→  Encoder 系（BERT / DistilBERT）
│                              pipeline("sentiment-analysis")
│
├─ 翻訳・要約・QA ──────────→  タスク特化 or 多言語 Seq2Seq
│                              pipeline("translation") 等
│
├─ 画像分類・検出 ──────────→  ViT / DETR 等（第2章 Vision）
│
├─ 音声文字起こし ──────────→  Whisper 系
│
└─ 文章生成・チャット ──────→  Causal LM（GPT-2 / LLaMA 系）
                               日本語なら rinna 等

        ↓ モデル候補が複数

    言語は？ ─ 日本語必須 → 日本語学習モデルを優先
        │
    GPU メモリは？ ─ 小さい → Distil 系 / LoRA / 8bit
        │
    ライセンス OK？ ─ NG → 別モデル（第1章・1.4）
        │
    Model Card で限界・学習データを確認
        │
    小さく試す → pipeline または ch02 スクリプト
        │
    足りなければ FT（第6章） or LoRA（第7章）
```

---

## C.2 Mermaid flow (view in a Mermaid viewer)

```mermaid
flowchart TD
    A[やりたいタスクは？] --> B{生成が必要？}
    B -->|No| C[Encoder: BERT / DistilBERT]
    B -->|Yes| D[Causal LM: GPT / LLaMA 系]
    C --> E{日本語？}
    D --> E
    E -->|Yes| F[日本語モデルを Hub で検索]
    E -->|No| G[英語ベースで試す]
    F --> H{VRAM 十分？}
    G --> H
    H -->|No| I[LoRA / 小モデル / Colab]
    H -->|Yes| J[Full FT も可]
    I --> K[Model Card・ライセンス確認]
    J --> K
    K --> L[pipeline で試走]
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
