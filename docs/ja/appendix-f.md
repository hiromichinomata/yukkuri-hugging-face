# 付録F　各章ハンズオンの完成コード索引

> `scripts/` の一覧と、章・ハンズオンの対応表。**各章末尾の「本章スクリプト全文」にコード全文を掲載**している。リポジトリなしで読む場合はそちらを参照。

---

**霊夢**  
スクリプト、増えすぎて迷子なのだ。

**魔理沙**  
章番号と **ハンズオン ID** で引ける表にした。リポジトリルートで `python scripts/...` だZE。

---

## F.1 共通

| ファイル | 章 | 説明 |
|----------|-----|------|
| `scripts/check_env.py` | 0 | 環境・バージョン確認 |

```bash
cd /path/to/yukkuri-hugging-face
source .venv/bin/activate
python scripts/check_env.py
```

---

## F.2 第1章 — Hub

| ハンズオン | ファイル | 実行例 |
|------------|----------|--------|
| 1-A | （ブラウザ） | Hub で Model Card を読む |
| 1-B | CLI | `huggingface-cli login` |
| 1-C | `scripts/download_model.py` | 下記 |
| 1-C | `scripts/inspect_model.py` | 下記 |

```bash
python scripts/download_model.py \
  --model-id distilbert-base-uncased-finetuned-sst-2-english

python scripts/inspect_model.py \
  --model-id distilbert-base-uncased-finetuned-sst-2-english
```

---

## F.3 第2章 — Pipeline

| ハンズオン | ファイル | 実行例 |
|------------|----------|--------|
| 2-A | `scripts/ch02_pipeline_sentiment.py` | 日本語感情分析 |
| 2-B | `scripts/ch02_pipeline_translation.py` | 英日翻訳 |
| 2-C | `scripts/ch02_pipeline_compare.py` | モデル比較 |
| （節2.5） | `scripts/ch02_pipeline_vision.py` | 画像分類 |
| （節2.6） | `scripts/ch02_pipeline_whisper.py` | 音声認識 |

```bash
python scripts/ch02_pipeline_sentiment.py
python scripts/ch02_pipeline_translation.py
python scripts/ch02_pipeline_compare.py
python scripts/ch02_pipeline_vision.py
python scripts/ch02_pipeline_whisper.py
```

---

## F.4 第3章 — Tokenizer

| ハンズオン | ファイル | 実行例 |
|------------|----------|--------|
| 3-A | `scripts/ch03_tokenizer_compare.py` | 分割比較 |
| 3-B | `scripts/ch03_tokenizer_batch.py` | 長文バッチ |
| 3-C | `scripts/ch03_tokenizer_custom_vocab.py` | 語彙追加 |

```bash
python scripts/ch03_tokenizer_compare.py
python scripts/ch03_tokenizer_batch.py
python scripts/ch03_tokenizer_custom_vocab.py
```

---

## F.5 第4章 — Model

| ハンズオン | ファイル | 実行例 |
|------------|----------|--------|
| 4-A | `scripts/ch04_forward.py` | 手動 forward |
| 4-B | `scripts/ch04_generate.py` | `generate` パラメータ |
| 4-C | `scripts/ch04_quantize.py` | 8bit（任意・bitsandbytes） |

```bash
python scripts/ch04_forward.py
python scripts/ch04_generate.py --temperature 0.8 --top-p 0.9
python scripts/ch04_quantize.py   # 任意
```

---

## F.6 第5章 — Datasets

| ハンズオン | ファイル | 実行例 |
|------------|----------|--------|
| 5-A | `scripts/ch05_load_dataset.py` | `ag_news` 読込 |
| 5-B | `scripts/ch05_preprocess.py` | map + トークナイズ |
| 5-C | `scripts/ch05_csv_to_dataset.py` | CSV → Dataset |
| データ | `scripts/data/ch05_sample_reviews.csv` | 5-C 用サンプル |

```bash
python scripts/ch05_load_dataset.py
python scripts/ch05_preprocess.py
python scripts/ch05_csv_to_dataset.py
python scripts/ch05_csv_to_dataset.py --csv scripts/data/ch05_sample_reviews.csv
```

---

## F.7 第6章 — Trainer

| ハンズオン | ファイル | 実行例 |
|------------|----------|--------|
| 6-A/B | `scripts/ch06_finetune.py` | 分類 FT + ログ |
| 6-C | `scripts/ch06_push_hub.py` | Hub に push |

```bash
python scripts/ch06_finetune.py --max-train 800 --max-eval 200 --epochs 1
python scripts/ch06_push_hub.py --help
# push 前: huggingface-cli login
```

---

## F.8 第7章 — LoRA

| ハンズオン | ファイル | 実行例 |
|------------|----------|--------|
| 7-A | `scripts/ch07_lora_train.py` | LoRA 学習 |
| 7-B | `scripts/ch07_lora_save_adapter.py` | adapter 確認 |
| 7-C | `scripts/ch07_lora_switch.py` | adapter 切替 |

```bash
python scripts/ch07_lora_train.py
python scripts/ch07_lora_save_adapter.py
python scripts/ch07_lora_switch.py --create-demo-b
```

出力先の目安: `log/ch07_lora_adapter/adapter`

---

## F.9 第8章 — 推論最適化

| ハンズオン | ファイル | 実行例 |
|------------|----------|--------|
| 8-A | `scripts/ch08_benchmark.py` | バッチサイズ計測 |
| 8-B | （任意） | Docker / TGI は第8章本文参照 |

```bash
python scripts/ch08_benchmark.py
python scripts/ch08_benchmark.py --batch-sizes 1,2,4,8
```

---

## F.10 第9章 — Gradio / Spaces

| ハンズオン | ファイル | 実行例 |
|------------|----------|--------|
| 9-A | `scripts/ch09_gradio_app.py` | ローカル Gradio |
| 9-B | `scripts/app.py` | Space 用テンプレ（感情分析） |
| 9-C | （Space 設定） | CPU / GPU ハードウェア比較 |

```bash
python scripts/ch09_gradio_app.py
python scripts/ch09_gradio_app.py --port 7860 --share
```

---

## F.11 第10章 — 総合プロジェクト

| ステップ / お題 | ファイル | 実行例 |
|-----------------|----------|--------|
| データ | `scripts/data/ch10_dialogues.jsonl` | 台本 |
| 前処理 | `scripts/ch10_prepare_data.py` | Dataset 作成 |
| LoRA | `scripts/ch10_lora_train.py` | 学習 |
| 推論 | `scripts/ch10_generate.py` | CLI 生成 |
| Gradio | `scripts/ch10_gradio_app.py` | UI |
| 評価 | `scripts/ch10_eval_samples.py` | 改善ループ |
| Space | `scripts/space_ch10_app.py` | 第10章 Space 用 |

```bash
python scripts/ch10_prepare_data.py
python scripts/ch10_lora_train.py --smoke --epochs 1
python scripts/ch10_lora_train.py --epochs 5
python scripts/ch10_generate.py --situation "ボス撃破直後"
python scripts/ch10_gradio_app.py --port 7861
python scripts/ch10_eval_samples.py
```

出力先の目安:

```text
log/ch10_dataset/
log/ch10_lora_adapter/adapter/
log/ch10_eval.jsonl
```

---

## F.12 ファイル一覧（アルファベット順）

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

## F.13 章ドキュメントとの対応

| 本編 | 付録 |
|------|------|
| `docs/ja/00.md` | 付録A |
| `docs/ja/01.md` | 付録B, F.2 |
| `docs/ja/02.md` | 付録D, F.3 |
| `docs/ja/03.md` | F.4 |
| `docs/ja/04.md` | 付録C, F.5 |
| `docs/ja/05.md` | F.6 |
| `docs/ja/06.md` | F.7 |
| `docs/ja/07.md` | F.8 |
| `docs/ja/08.md` | F.9 |
| `docs/ja/09.md` | F.10 |
| `docs/ja/10.md` | F.11 |

---

## 霊夢のメモ帳（付録F）

1. **迷ったら章番号の `chNN_` スクリプト** を実行。  
2. 第10章は **`ch10_prepare_data` → `ch10_lora_train` → `ch10_gradio_app`** の順。  
3. 全部通したら **本編10章クリア** なのだ！

---

## 魔理沙の one more thing

索引は **`rg "ハンズオン" docs/ja/`** で本編の説明に飛べるZE。

```bash
rg "ハンズオン" docs/ja/
ls scripts/ch*.py scripts/*.py
```

本書、ここまでお疲れさまだ。ゆっくりしていってね！
