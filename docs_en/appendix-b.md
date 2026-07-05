# Appendix B: Frequently Used CLI Commands

> Examples for `huggingface-cli` / `git` / running this book's `scripts/`.

---

**Reimu**  
I forget the commands every time…

**Marisa**  
Collected them in Appendix B. Copy-paste and swap in your `your-username`, ZE.

---

## B.1 Hugging Face Hub CLI

Install and login:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli whoami
huggingface-cli login
huggingface-cli logout
```

Download models and datasets:

```bash
# Cache entire model
huggingface-cli download distilbert-base-uncased-finetuned-sst-2-english

# Specific files only
huggingface-cli download meta-llama/Llama-2-7b-hf config.json --include "*.json"

# Expand into a local directory
huggingface-cli download distilbert-base-uncased-finetuned-sst-2-english --local-dir ./my-model
```

Upload (Chapters 6 and 10):

```bash
# Upload folder to model repo
huggingface-cli upload your-username/my-model ./log/ch06_output .

# Single file
huggingface-cli upload your-username/my-model ./log/ch10_lora_adapter/adapter/adapter_config.json
```

Cache:

```bash
huggingface-cli scan-cache
huggingface-cli delete-cache
```

---

## B.2 Git (for Spaces; Chapter 9)

```bash
git clone https://huggingface.co/spaces/your-username/your-space-name
cd your-space-name

# First time only
git config user.email "you@example.com"
git config user.name "Your Name"

git add app.py requirements.txt
git commit -m "Update Gradio demo"
git push
```

Clone a model repo:

```bash
git clone https://huggingface.co/bert-base-uncased
# Large models use Git LFS; follow the README
```

---

## B.3 Python scripts (by chapter; representative)

| Ch. | Command |
|-----|---------|
| 0 | `python scripts/check_env.py` |
| 1 | `python scripts/download_model.py --model-id MODEL` |
| 1 | `python scripts/inspect_model.py --model-id MODEL` |
| 2 | `python scripts/ch02_pipeline_sentiment.py` |
| 3 | `python scripts/ch03_tokenizer_compare.py` |
| 4 | `python scripts/ch04_forward.py` |
| 5 | `python scripts/ch05_load_dataset.py` |
| 6 | `python scripts/ch06_finetune.py --epochs 1` |
| 7 | `python scripts/ch07_lora_train.py` |
| 8 | `python scripts/ch08_benchmark.py` |
| 9 | `python scripts/ch09_gradio_app.py` |
| 10 | `python scripts/ch10_prepare_data.py && python scripts/ch10_lora_train.py` |

How to read help (common):

```bash
python scripts/ch06_finetune.py --help
```

---

## B.4 pip / packages

```bash
pip install --upgrade pip
pip install transformers datasets accelerate peft gradio
pip freeze > requirements.txt
pip install -r requirements.txt
```

Example `requirements.txt` for a Space:

```text
transformers>=4.40
torch
datasets>=2.18
accelerate>=0.28
peft>=0.11
gradio>=4.0
sentencepiece
protobuf
```

---

## B.5 Logs and debugging

```bash
# Save run log (Ch. 0)
python scripts/check_env.py 2>&1 | tee log/env_check.txt

# Verbose logging (transformers)
export TRANSFORMERS_VERBOSITY=debug
python scripts/ch02_pipeline_sentiment.py
```

---

## B.6 Environment variable quick reference

| Variable | Purpose |
|----------|---------|
| `HF_TOKEN` | CLI / Hub authentication |
| `HF_HOME` | Cache root |
| `TRANSFORMERS_CACHE` | Model cache |
| `HF_HUB_OFFLINE` | `1` for offline only |
| `CUDA_VISIBLE_DEVICES` | GPU index to use (e.g. `0`) |
| `WANDB_API_KEY` | W&B integration (Ch. 6; optional) |

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$HOME/hf-cache"
```

---

## Reimu's Notebook (Appendix B)

1. **Read** with `huggingface-cli download`; **write** with `login` + `upload`.  
2. Spaces use **git push** as the default.  
3. When lost, `python scripts/xxx.py --help`.
