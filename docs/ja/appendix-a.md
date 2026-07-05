# 付録A　環境構築チートシート

> 第0章の要約＋コピペ用コマンド集。困ったら本編 `docs/ja/00.md` に戻る。

---

**霊夢**  
付録って、チートシートなのだ？

**魔理沙**  
その通りだZE。venv・CUDA・Colab・Kaggle を **最短手順** で並べた。ここは会話少なめでコマンド多めだ。

---

## A.1 最小構成（ローカル・CPU でも可）

| 項目 | 推奨 |
|------|------|
| OS | macOS / Linux / WSL2（Windows は WSL 推奨） |
| Python | **3.10 以上**（3.11 推奨） |
| ディスク | 空き **10 GB 以上**（モデルキャッシュ用） |
| GPU | 任意（NVIDIA + CUDA で学習が楽） |

```bash
cd /path/to/yukkuri-hugging-face
python3 --version
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install --upgrade pip
```

本書の基本パッケージ一括:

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

第7章以降で追加:

```bash
pip install "peft>=0.11" "gradio>=4.0"
```

確認:

```bash
python scripts/check_env.py
```

---

## A.2 venv のよくある操作

```bash
# 有効化
source .venv/bin/activate

# どの python か
which python

# パッケージ一覧
pip list | grep -E "transformers|torch|datasets"

# venv 削除して作り直し（壊れたとき）
deactivate
rm -rf .venv
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
# ↑ A.1 の pip install を再実行
```

`.gitignore` に入れておくもの（第0章）:

```gitignore
.venv/
__pycache__/
*.pyc
.cache/
log/
.env
```

---

## A.3 CUDA / PyTorch（NVIDIA GPU）

**魔理沙**  
GPU がある人だけだZE。[PyTorch Get Started](https://pytorch.org/get-started/locally/) で環境に合う wheel を選ぶ。

CUDA 12.x の一例:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

確認:

```python
import torch
print(torch.__version__)
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

| 症状 | 確認 |
|------|------|
| `CUDA: False` | ドライバ / CUDA 版 / torch の組み合わせ不一致 |
| `CUDA out of memory` | バッチサイズ↓、小さいモデル、LoRA、8bit（第4章） |

---

## A.4 キャッシュ・環境変数

```bash
# キャッシュ場所のデフォルト
ls ~/.cache/huggingface/

# 別ドライブに逃がす（bash）
export HF_HOME="/path/to/large-disk/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
```

```python
# オフライン（DL 済みのみ）
import os
os.environ["HF_HUB_OFFLINE"] = "1"
```

---

## A.5 Google Colab

Colab 先頭セル例:

```python
!pip install -q "transformers>=4.40" "datasets>=2.18" accelerate peft gradio

import torch
print(torch.__version__, "CUDA:", torch.cuda.is_available())
```

| 項目 | メモ |
|------|------|
| GPU | メニュー「ランタイム → T4 GPU」など |
| ドライブ | `from google.colab import drive; drive.mount('/content/drive')` で永続化 |
| 本書スクリプト | GitHub から clone またはファイルをアップロード |

```python
!git clone https://github.com/your-org/yukkuri-hugging-face.git
%cd yukkuri-hugging-face
!python scripts/check_env.py
```

無料枠で GPU が取れない日は **第2章 Pipeline** や `--smoke` で CPU 確認するのだ。

---

## A.6 Kaggle Notebooks

Kaggle でも GPU が使える。流れは Colab と同様だZE。

1. [kaggle.com](https://www.kaggle.com) で Notebook 作成  
2. Settings → **GPU** を ON  
3. Add Data → 必要ならデータセットをマウント  
4. 先頭で pip install → `scripts/` を実行  

```python
import sys
!pip install -q transformers datasets accelerate peft
sys.path.append("/kaggle/working/yukkuri-hugging-face")
```

| Colab vs Kaggle | ざっくり |
|-----------------|----------|
| Colab | 手軽、Google アカウント |
| Kaggle | 週次 GPU 枠、コンペ・データセットと相性◎ |

---

## A.7 HF トークン（第1章）

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli login
# または
export HF_TOKEN="hf_xxxxxxxx"   # .env に書いて git しない
```

書き込み（push）には **write** 権限トークンが必要だ。

---

## 霊夢のメモ帳（付録A）

1. **venv 有効化 → pip → `check_env.py`** が毎回の第一関門。  
2. GPU は必須じゃない。Colab / Kaggle は **借りる GPU** 用。  
3. キャッシュは `HF_HOME` で場所を変えられる。
