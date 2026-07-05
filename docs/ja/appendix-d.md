# 付録D　トラブルシューティング集

> 第2章末・各章で出たエラーを横断的にまとめた索引。

---

**霊夢**  
エラー文、英語で怖いのだ…

**魔理沙**  
**メッセージのキーワード** でこの表を引けZE。全文コピーして検索するのが早い。

---

## D.1 環境・インストール

| エラー・症状 | 原因 | 対処 |
|--------------|------|------|
| `ModuleNotFoundError: transformers` | venv 未使用 / pip 未実行 | `source .venv/bin/activate` → pip install |
| `Python 3.9` で動かない | バージョン古い | Python 3.10+ に上げる（付録A） |
| `pip` が遅い / 失敗 | ネットワーク | 再試行、ミラー、プロキシ設定 |
| `torch` と CUDA 不一致 | 誤った wheel | [pytorch.org](https://pytorch.org) から再インストール |

---

## D.2 Hub・認証

| エラー・症状 | 原因 | 対処 |
|--------------|------|------|
| `401 Unauthorized` | 未ログイン / トークン無効 | `huggingface-cli login` |
| `403 Forbidden` | gated model 未承認 | Hub ページで利用申請 |
| `Repository Not Found` | モデル名 typo | ID をコピペで確認 |
| `HF_TOKEN` が効かない | 環境変数未設定 | `.env` または `export`（git に載せない） |

```bash
huggingface-cli whoami
```

---

## D.3 ダウンロード・キャッシュ

| エラー・症状 | 原因 | 対処 |
|--------------|------|------|
| 初回が終わらない | 大容量 DL | 待つ / 小さいモデルで試す |
| ディスク満杯 | キャッシュ肥大 | `HF_HOME` 変更、`huggingface-cli scan-cache` |
| `Connection reset` | ネット不安定 | 再実行、オフラインは DL 後のみ |

```bash
huggingface-cli scan-cache
```

---

## D.4 CUDA・メモリ

| エラー・症状 | 原因 | 対処 |
|--------------|------|------|
| `CUDA out of memory` | batch / モデルが大きい | `per_device_train_batch_size=1`、小モデル、LoRA、8bit |
| `CUDA available: False` | CPU 版 torch / ドライバ | 付録A の CUDA 手順。CPU でも小モデルは可 |
| `device-side assert` | ラベル範囲外など | クラス数と `num_labels` の一致を確認（第6章） |

```python
import torch
torch.cuda.empty_cache()
```

---

## D.5 Pipeline・推論

| エラー・症状 | 原因 | 対処 |
|--------------|------|------|
| モデル名 typo | `-` / `_ 間違い | Hub URL から正確にコピー |
| 日本語が変 | 英語モデル | 日本語モデルに差し替え（付録C） |
| 出力が短い / 同じ | `max_new_tokens` 小 | 第4章 `generate` パラメータを調整 |
| `pipeline` が遅い | 初回 DL + CPU | 2回目以降はキャッシュ。GPU 推奨 |

第2章の代表例:

```python
# 明示的にモデル指定
from transformers import pipeline
clf = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
```

---

## D.6 Tokenizer・データ

| エラー・症状 | 原因 | 対処 |
|--------------|------|------|
| `padding` エラー | バッチ長不一致 | `padding=True` または DataCollator（第3章） |
| `truncate` しすぎ | `max_length` 小 | `max_length` を増やす |
| `map` が遅い | 毎回再計算 | `dataset.map(..., load_from_cache_file=True)` |
| CSV 列名不一致 | スキーマ違い | `ch05_csv_to_dataset.py` の列名を合わせる |

---

## D.7 Trainer・学習

| エラー・症状 | 原因 | 対処 |
|--------------|------|------|
| `loss=nan` | 学習率过大 | `learning_rate` を下げる（例 `2e-5`） |
| 過学習 | データ少・epoch 多 | epoch↓、データ増、eval を見る |
| チェックポイントがない | `save_strategy` | `TrainingArguments` で `save_steps` 設定 |
| W&B エラー | API キー | `report_to="none"` またはキー設定 |

```python
TrainingArguments(..., report_to="none")
```

---

## D.8 LoRA・PEFT

| エラー・症状 | 原因 | 対処 |
|--------------|------|------|
| `target_modules` エラー | モデル構造違い | `c_attn`（GPT-2）vs `q_proj`（LLaMA）を確認 |
| adapter が見つからない | パス違い | `log/ch07_lora_adapter/adapter` を確認 |
| 生成が英語のまま | 英語ベース | `rinna/japanese-gpt2-medium` 等に変更（第10章） |

---

## D.9 Gradio・Spaces

| エラー・症状 | 原因 | 対処 |
|--------------|------|------|
| ポート使用中 | 7860 占有 | `--port 7861` |
| Space が起動しない | `requirements.txt` 不足 | ログを Space の 「Logs」で確認 |
| GPU Space 課金 | ハードウェア設定 | CPU Basic で小モデルから |
| Secrets 漏洩 | コードに直書き | Space Settings → Secrets |

---

## D.10 デバッグの型

**魔理沙**  
どの章でも使える **3ステップ** だ。

```
1. エラー全文をコピー（1行目の Exception 型まで）
2. 再現する最小コードに縮小（1 batch / 1 example）
3. 該当章のスクリプトを --help でオプション確認
```

```bash
python scripts/ch06_finetune.py --max-train 32 --max-eval 16 --epochs 1
```

---

## 霊夢のメモ帳（付録D）

1. **venv と login** で半分は解決する。  
2. **OOM** は小さいモデル・LoRA・batch↓。  
3. わからなければ **付録F** で該当章スクリプトに戻る。
