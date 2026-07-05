# Appendix D: Troubleshooting Guide

> Cross-chapter index of errors from the end of Chapter 2 and each chapter.

---

**Reimu**  
Error messages in English are scary…

**Marisa**  
Look up this table by **keywords in the message**, ZE. Copy the full text and search — that's fastest.

---

## D.1 Environment & Installation

| Error / Symptom | Cause | Fix |
|-----------------|-------|-----|
| `ModuleNotFoundError: transformers` | venv not used / pip not run | `source .venv/bin/activate` → pip install |
| Won't run on `Python 3.9` | Version too old | Upgrade to Python 3.10+ (Appendix A) |
| `pip` slow / fails | Network | Retry, mirror, proxy settings |
| `torch` and CUDA mismatch | Wrong wheel | Reinstall from [pytorch.org](https://pytorch.org) |

---

## D.2 Hub & Authentication

| Error / Symptom | Cause | Fix |
|-----------------|-------|-----|
| `401 Unauthorized` | Not logged in / invalid token | `huggingface-cli login` |
| `403 Forbidden` | Gated model not approved | Apply for access on the Hub page |
| `Repository Not Found` | Model name typo | Copy-paste the ID to verify |
| `HF_TOKEN` not working | Env var not set | `.env` or `export` (don't commit to git) |

```bash
huggingface-cli whoami
```

---

## D.3 Download & Cache

| Error / Symptom | Cause | Fix |
|-----------------|-------|-----|
| First run never finishes | Large download | Wait / try a smaller model |
| Disk full | Cache bloated | Change `HF_HOME`, `huggingface-cli scan-cache` |
| `Connection reset` | Unstable network | Re-run; offline only after download |

```bash
huggingface-cli scan-cache
```

---

## D.4 CUDA & Memory

| Error / Symptom | Cause | Fix |
|-----------------|-------|-----|
| `CUDA out of memory` | Batch / model too large | `per_device_train_batch_size=1`, smaller model, LoRA, 8bit |
| `CUDA available: False` | CPU torch / driver | CUDA steps in Appendix A. Small models work on CPU too |
| `device-side assert` | Label out of range, etc. | Check class count matches `num_labels` (Chapter 6) |

```python
import torch
torch.cuda.empty_cache()
```

---

## D.5 Pipeline & Inference

| Error / Symptom | Cause | Fix |
|-----------------|-------|-----|
| Model name typo | Wrong `-` / `_` | Copy exactly from Hub URL |
| Japanese output wrong | English model | Switch to a Japanese model (Appendix C) |
| Output short / repetitive | `max_new_tokens` too small | Tune Chapter 4 `generate` parameters |
| `pipeline` slow | First DL + CPU | Cached from 2nd run onward. GPU recommended |

Representative example from Chapter 2:

```python
# Specify model explicitly
from transformers import pipeline
clf = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
```

---

## D.6 Tokenizer & Data

| Error / Symptom | Cause | Fix |
|-----------------|-------|-----|
| `padding` error | Batch length mismatch | `padding=True` or DataCollator (Chapter 3) |
| Over-truncation | `max_length` too small | Increase `max_length` |
| `map` slow | Recomputing every time | `dataset.map(..., load_from_cache_file=True)` |
| CSV column mismatch | Schema mismatch | Match column names in `ch05_csv_to_dataset.py` |

---

## D.7 Trainer & Training

| Error / Symptom | Cause | Fix |
|-----------------|-------|-----|
| `loss=nan` | Learning rate too high | Lower `learning_rate` (e.g. `2e-5`) |
| Overfitting | Little data / many epochs | Fewer epochs, more data, watch eval |
| No checkpoints | `save_strategy` | Set `save_steps` in `TrainingArguments` |
| W&B error | API key | `report_to="none"` or set key |

```python
TrainingArguments(..., report_to="none")
```

---

## D.8 LoRA & PEFT

| Error / Symptom | Cause | Fix |
|-----------------|-------|-----|
| `target_modules` error | Model structure differs | Check `c_attn` (GPT-2) vs `q_proj` (LLaMA) |
| Adapter not found | Wrong path | Check `log/ch07_lora_adapter/adapter` |
| Generation still English | English base model | Switch to `rinna/japanese-gpt2-medium`, etc. (Chapter 10) |

---

## D.9 Gradio & Spaces

| Error / Symptom | Cause | Fix |
|-----------------|-------|-----|
| Port in use | 7860 occupied | `--port 7861` |
| Space won't start | Missing `requirements.txt` | Check logs under Space "Logs" |
| GPU Space billing | Hardware setting | Start with CPU Basic and a small model |
| Secrets leaked | Hardcoded in code | Space Settings → Secrets |

---

## D.10 Debugging Pattern

**Marisa**  
A **3-step** pattern that works in any chapter.

```
1. Copy the full error (through the Exception type on the first line)
2. Shrink to minimal repro code (1 batch / 1 example)
3. Check options with --help on that chapter's script
```

```bash
python scripts/ch06_finetune.py --max-train 32 --max-eval 16 --epochs 1
```

---

## Reimu's Notebook (Appendix D)

1. **venv and login** solve half the problems.  
2. **OOM** → smaller model, LoRA, lower batch.  
3. If stuck, go back to the chapter script via **Appendix F**.
