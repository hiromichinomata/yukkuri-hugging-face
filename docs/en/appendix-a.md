# Appendix A: Environment Setup Cheat Sheet

> Chapter 0 summary + copy-paste commands. If stuck, return to the main text at `docs/en/00.md`.

---

**Reimu**  
Appendix means cheat sheet?

**Marisa**  
Exactly, ZE. venv, CUDA, Colab, and Kaggle in **shortest steps**. Less dialogue here, more commands.

---

## A.1 Minimum setup (local; CPU is fine)

| Item | Recommendation |
|------|----------------|
| OS | macOS / Linux / WSL2 (Windows: WSL recommended) |
| Python | **3.10+** (3.11 recommended) |
| Disk | **10 GB+** free (for model cache) |
| GPU | Optional (NVIDIA + CUDA makes training easier) |

```bash
cd /path/to/yukkuri-hugging-face
python3 --version
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install --upgrade pip
```

Bulk install of basic packages for this book:

```bash
pip install \
  "transformers>=4.40" \
  "datasets>=2.18" \
  "accelerate>=0.28" \
  "huggingface_hub>=0.22" \
  "torch" \
  "sentencepiece" \
  "protobuf"
```

Added from Chapter 7 onward:

```bash
pip install "peft>=0.11" "gradio>=4.0"
```

Verify:

```bash
python scripts/check_env.py
```

---

## A.2 Common venv operations

```bash
# Activate
source .venv/bin/activate

# Which python
which python

# List packages
pip list | grep -E "transformers|torch|datasets"

# Delete and recreate venv (when broken)
deactivate
rm -rf .venv
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
# Re-run the pip install from A.1
```

What to put in `.gitignore` (Chapter 0):

```gitignore
.venv/
__pycache__/
*.pyc
.cache/
log/
.env
```

---

## A.3 CUDA / PyTorch (NVIDIA GPU)

**Marisa**  
GPU owners only, ZE. Pick a wheel that matches your environment at [PyTorch Get Started](https://pytorch.org/get-started/locally/).

CUDA 12.x example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Verify:

```python
import torch
print(torch.__version__)
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

| Symptom | What to check |
|---------|---------------|
| `CUDA: False` | Driver / CUDA version / torch build mismatch |
| `CUDA out of memory` | Lower batch size, smaller model, LoRA, 8bit (Ch. 4) |

---

## A.4 Cache and environment variables

```bash
# Default cache location
ls ~/.cache/huggingface/

# Move cache to another drive (bash)
export HF_HOME="/path/to/large-disk/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
```

```python
# Offline only (already downloaded)
import os
os.environ["HF_HUB_OFFLINE"] = "1"
```

---

## A.5 Google Colab

Example first Colab cell:

```python
!pip install -q "transformers>=4.40" "datasets>=2.18" accelerate peft gradio

import torch
print(torch.__version__, "CUDA:", torch.cuda.is_available())
```

| Item | Notes |
|------|-------|
| GPU | Menu "Runtime → T4 GPU" etc. |
| Drive | `from google.colab import drive; drive.mount('/content/drive')` for persistence |
| Book scripts | Clone from GitHub or upload files |

```python
!git clone https://github.com/your-org/yukkuri-hugging-face.git
%cd yukkuri-hugging-face
!python scripts/check_env.py
```

On free tier days without GPU, use **Chapter 2 Pipeline** or `--smoke` for CPU checks.

---

## A.6 Kaggle Notebooks

Kaggle also offers GPU. Flow is similar to Colab, ZE.

1. Create a Notebook at [kaggle.com](https://www.kaggle.com)  
2. Settings → turn **GPU** ON  
3. Add Data → mount datasets if needed  
4. pip install in the first cell → run `scripts/`  

```python
import sys
!pip install -q transformers datasets accelerate peft
sys.path.append("/kaggle/working/yukkuri-hugging-face")
```

| Colab vs Kaggle | Rough comparison |
|-----------------|------------------|
| Colab | Easy; Google account |
| Kaggle | Weekly GPU quota; great with competitions and datasets |

---

## A.7 HF token (Chapter 1)

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli login
# or
export HF_TOKEN="hf_xxxxxxxx"   # put in .env; do not commit
```

Pushing requires a token with **write** permission.

---

## Reimu's Notebook (Appendix A)

1. **Activate venv → pip → `check_env.py`** is the first gate every time.  
2. GPU is not required. Colab / Kaggle are for **borrowing a GPU**.  
3. Cache location can be changed with `HF_HOME`.
