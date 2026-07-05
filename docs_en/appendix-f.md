# Appendix F: Chapter Hands-On Complete Code Index

> Index of `scripts/` and mapping to chapters and hands-ons. **Full code for each script appears at the end of each chapter under "Full Script for This Chapter."** If reading without the repo, refer there.

---

**Reimu**  
There are so many scripts, I'm lost.

**Marisa**  
Made a lookup table by chapter number and **hands-on ID**. From the repo root, run `python scripts/...`, ZE.

---

## F.1 Common

| File | Chapter | Description |
|------|---------|-------------|
| `scripts/check_env.py` | 0 | Environment & version check |

```bash
cd /path/to/yukkuri-hugging-face
source .venv/bin/activate
python scripts/check_env.py
```

---

## F.2 Chapter 1 — Hub

| Hands-on | File | Example run |
|----------|------|-------------|
| 1-A | (browser) | Read a Model Card on the Hub |
| 1-B | CLI | `huggingface-cli login` |
| 1-C | `scripts/download_model.py` | below |
| 1-C | `scripts/inspect_model.py` | below |

```bash
python scripts/download_model.py \
  --model-id distilbert-base-uncased-finetuned-sst-2-english

python scripts/inspect_model.py \
  --model-id distilbert-base-uncased-finetuned-sst-2-english
```

---

## F.3 Chapter 2 — Pipeline

| Hands-on | File | Example run |
|----------|------|-------------|
| 2-A | `scripts/ch02_pipeline_sentiment.py` | Japanese sentiment analysis |
| 2-B | `scripts/ch02_pipeline_translation.py` | EN→JA translation |
| 2-C | `scripts/ch02_pipeline_compare.py` | Model comparison |
| (§2.5) | `scripts/ch02_pipeline_vision.py` | Image classification |
| (§2.6) | `scripts/ch02_pipeline_whisper.py` | Speech recognition |

```bash
python scripts/ch02_pipeline_sentiment.py
python scripts/ch02_pipeline_translation.py
python scripts/ch02_pipeline_compare.py
python scripts/ch02_pipeline_vision.py
python scripts/ch02_pipeline_whisper.py
```

---

## F.4 Chapter 3 — Tokenizer

| Hands-on | File | Example run |
|----------|------|-------------|
| 3-A | `scripts/ch03_tokenizer_compare.py` | Segmentation comparison |
| 3-B | `scripts/ch03_tokenizer_batch.py` | Long-text batch |
| 3-C | `scripts/ch03_tokenizer_custom_vocab.py` | Add vocabulary |

```bash
python scripts/ch03_tokenizer_compare.py
python scripts/ch03_tokenizer_batch.py
python scripts/ch03_tokenizer_custom_vocab.py
```

---

## F.5 Chapter 4 — Model

| Hands-on | File | Example run |
|----------|------|-------------|
| 4-A | `scripts/ch04_forward.py` | Manual forward |
| 4-B | `scripts/ch04_generate.py` | `generate` parameters |
| 4-C | `scripts/ch04_quantize.py` | 8bit (optional; bitsandbytes) |

```bash
python scripts/ch04_forward.py
python scripts/ch04_generate.py --temperature 0.8 --top-p 0.9
python scripts/ch04_quantize.py   # optional
```

---

## F.6 Chapter 5 — Datasets

| Hands-on | File | Example run |
|----------|------|-------------|
| 5-A | `scripts/ch05_load_dataset.py` | Load `ag_news` |
| 5-B | `scripts/ch05_preprocess.py` | map + tokenize |
| 5-C | `scripts/ch05_csv_to_dataset.py` | CSV → Dataset |
| Data | `scripts/data/ch05_sample_reviews.csv` | Sample for 5-C |

```bash
python scripts/ch05_load_dataset.py
python scripts/ch05_preprocess.py
python scripts/ch05_csv_to_dataset.py
python scripts/ch05_csv_to_dataset.py --csv scripts/data/ch05_sample_reviews.csv
```

---

## F.7 Chapter 6 — Trainer

| Hands-on | File | Example run |
|----------|------|-------------|
| 6-A/B | `scripts/ch06_finetune.py` | Classification FT + logs |
| 6-C | `scripts/ch06_push_hub.py` | Push to Hub |

```bash
python scripts/ch06_finetune.py --max-train 800 --max-eval 200 --epochs 1
python scripts/ch06_push_hub.py --help
# Before push: huggingface-cli login
```

---

## F.8 Chapter 7 — LoRA

| Hands-on | File | Example run |
|----------|------|-------------|
| 7-A | `scripts/ch07_lora_train.py` | LoRA training |
| 7-B | `scripts/ch07_lora_save_adapter.py` | Verify adapter |
| 7-C | `scripts/ch07_lora_switch.py` | Switch adapter |

```bash
python scripts/ch07_lora_train.py
python scripts/ch07_lora_save_adapter.py
python scripts/ch07_lora_switch.py --create-demo-b
```

Expected output location: `log/ch07_lora_adapter/adapter`

---

## F.9 Chapter 8 — Inference Optimization

| Hands-on | File | Example run |
|----------|------|-------------|
| 8-A | `scripts/ch08_benchmark.py` | Batch size benchmark |
| 8-B | (optional) | Docker / TGI — see Chapter 8 main text |

```bash
python scripts/ch08_benchmark.py
python scripts/ch08_benchmark.py --batch-sizes 1,2,4,8
```

---

## F.10 Chapter 9 — Gradio / Spaces

| Hands-on | File | Example run |
|----------|------|-------------|
| 9-A | `scripts/ch09_gradio_app.py` | Local Gradio |
| 9-B | `scripts/app.py` | Space template (sentiment analysis) |
| 9-C | (Space settings) | CPU / GPU hardware comparison |

```bash
python scripts/ch09_gradio_app.py
python scripts/ch09_gradio_app.py --port 7860 --share
```

---

## F.11 Chapter 10 — Capstone Project

| Step / Topic | File | Example run |
|--------------|------|-------------|
| Data | `scripts/data/ch10_dialogues.jsonl` | Dialogue scripts |
| Preprocess | `scripts/ch10_prepare_data.py` | Create Dataset |
| LoRA | `scripts/ch10_lora_train.py` | Training |
| Inference | `scripts/ch10_generate.py` | CLI generation |
| Gradio | `scripts/ch10_gradio_app.py` | UI |
| Evaluation | `scripts/ch10_eval_samples.py` | Improvement loop |
| Space | `scripts/space_ch10_app.py` | Chapter 10 Space |

```bash
python scripts/ch10_prepare_data.py
python scripts/ch10_lora_train.py --smoke --epochs 1
python scripts/ch10_lora_train.py --epochs 5
python scripts/ch10_generate.py --situation "After boss defeat"
python scripts/ch10_gradio_app.py --port 7861
python scripts/ch10_eval_samples.py
```

Expected output locations:

```text
log/ch10_dataset/
log/ch10_lora_adapter/adapter/
log/ch10_eval.jsonl
```

---

## F.12 File List (Alphabetical)

```text
scripts/
├── app.py
├── check_env.py
├── ch02_pipeline_compare.py
├── ch02_pipeline_sentiment.py
├── ch02_pipeline_translation.py
├── ch02_pipeline_vision.py
├── ch02_pipeline_whisper.py
├── ch03_tokenizer_batch.py
├── ch03_tokenizer_compare.py
├── ch03_tokenizer_custom_vocab.py
├── ch04_forward.py
├── ch04_generate.py
├── ch04_quantize.py
├── ch05_csv_to_dataset.py
├── ch05_load_dataset.py
├── ch05_preprocess.py
├── ch06_finetune.py
├── ch06_push_hub.py
├── ch07_lora_save_adapter.py
├── ch07_lora_switch.py
├── ch07_lora_train.py
├── ch08_benchmark.py
├── ch09_gradio_app.py
├── ch10_eval_samples.py
├── ch10_generate.py
├── ch10_gradio_app.py
├── ch10_lora_train.py
├── ch10_prepare_data.py
├── download_model.py
├── inspect_model.py
├── space_ch10_app.py
└── data/
    ├── ch05_sample_reviews.csv
    └── ch10_dialogues.jsonl
```

---

## F.13 Mapping to Chapter Docs

| Main text | Appendix |
|-----------|----------|
| `docs_en/00.md` | Appendix A |
| `docs_en/01.md` | Appendix B, F.2 |
| `docs_en/02.md` | Appendix D, F.3 |
| `docs_en/03.md` | F.4 |
| `docs_en/04.md` | Appendix C, F.5 |
| `docs_en/05.md` | F.6 |
| `docs_en/06.md` | F.7 |
| `docs_en/07.md` | F.8 |
| `docs_en/08.md` | F.9 |
| `docs_en/09.md` | F.10 |
| `docs_en/10.md` | F.11 |

---

## Reimu's Notebook (Appendix F)

1. **When lost, run the `chNN_` script for that chapter number.**  
2. Chapter 10 order: **`ch10_prepare_data` → `ch10_lora_train` → `ch10_gradio_app`**.  
3. Finish all of them and you've **cleared all 10 chapters**!

---

## Marisa's One More Thing

Jump to the main text with **`rg "Hands-on" docs_en/`**, ZE.

```bash
rg "Hands-on" docs_en/
ls scripts/ch*.py scripts/*.py
```

Thanks for making it this far. Take it easy!
