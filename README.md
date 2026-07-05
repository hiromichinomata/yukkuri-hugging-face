# ゆっくり霊夢とゆっくり魔理沙の Hugging Face ハンズオン

**ゆっくり霊夢** と **ゆっくり魔理沙** の会話形式で、Hugging Face（Hub / Transformers / Datasets / LoRA / Gradio）を手を動かしながら学ぶ本のリポジトリです。

- 霊夢 … 一緒に学ぶ人（疑問・リアクション）
- 魔理沙 … ガイド（解説・コード提示）
- 読者 … 各章のコードを **自分の環境で実行**

**目次 (日本語):** [docs/00-toc.md](docs/00-toc.md)  
**Table of Contents (English):** [docs_en/00-toc.md](docs_en/00-toc.md)  
**リポジトリ:** https://github.com/hiromichinomata/yukkuri-hugging-face

---

## 本書でできること

| 領域 | 章 | 内容 |
|------|-----|------|
| Hub | 1 | モデル検索、トークン、Model Card |
| 推論 | 2〜4 | `pipeline`、Tokenizer、Model |
| データ | 5 | `datasets`、前処理 |
| 学習 | 6〜7 | `Trainer`、LoRA / PEFT |
| 運用 | 8〜9 | 推論計測、Gradio、Spaces |
| 総合 | 10 | ゆっくり実況コメント生成ボット |

---

## クイックスタート

```bash
git clone https://github.com/hiromichinomata/yukkuri-hugging-face.git
cd yukkuri-hugging-face

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env   # HF_TOKEN 等を編集（.env は git 管理外）

python scripts/check_env.py
```

SSH で clone する場合:

```bash
git clone git@github.com:hiromichinomata/yukkuri-hugging-face.git
```

第0章から順に読む場合は [docs/00.md](docs/00.md) を開いてください。すぐ動かすだけなら:

```bash
python scripts/ch02_pipeline_sentiment.py
```

（初回は Hub からモデルをダウンロードするため時間がかかります。）

---

## ドキュメント

日本語版は `docs/`、英語版は `docs_en/` にあります（章構成・コードは同一）。

### 本編（第0〜10章）

| 章 | 日本語 | English | テーマ |
|----|--------|---------|--------|
| 0 | [docs/00.md](docs/00.md) | [docs_en/00.md](docs_en/00.md) | はじめに・環境構築 |
| 1 | [docs/01.md](docs/01.md) | [docs_en/01.md](docs_en/01.md) | Hugging Face Hub |
| 2 | [docs/02.md](docs/02.md) | [docs_en/02.md](docs_en/02.md) | Pipeline |
| 3 | [docs/03.md](docs/03.md) | [docs_en/03.md](docs_en/03.md) | Tokenizer |
| 4 | [docs/04.md](docs/04.md) | [docs_en/04.md](docs_en/04.md) | Model |
| 5 | [docs/05.md](docs/05.md) | [docs_en/05.md](docs_en/05.md) | Datasets |
| 6 | [docs/06.md](docs/06.md) | [docs_en/06.md](docs_en/06.md) | Trainer（ファインチューニング） |
| 7 | [docs/07.md](docs/07.md) | [docs_en/07.md](docs_en/07.md) | PEFT / LoRA |
| 8 | [docs/08.md](docs/08.md) | [docs_en/08.md](docs_en/08.md) | 推論の最適化 |
| 9 | [docs/09.md](docs/09.md) | [docs_en/09.md](docs_en/09.md) | Gradio / Spaces |
| 10 | [docs/10.md](docs/10.md) | [docs_en/10.md](docs_en/10.md) | 総合プロジェクト |

### 付録

| 付録 | 日本語 | English |
|------|--------|---------|
| A 環境構築 | [docs/appendix-a.md](docs/appendix-a.md) | [docs_en/appendix-a.md](docs_en/appendix-a.md) |
| B CLI 一覧 | [docs/appendix-b.md](docs/appendix-b.md) | [docs_en/appendix-b.md](docs_en/appendix-b.md) |
| C モデル選び | [docs/appendix-c.md](docs/appendix-c.md) | [docs_en/appendix-c.md](docs_en/appendix-c.md) |
| D トラブルシュート | [docs/appendix-d.md](docs/appendix-d.md) | [docs_en/appendix-d.md](docs_en/appendix-d.md) |
| E 参考リンク | [docs/appendix-e.md](docs/appendix-e.md) | [docs_en/appendix-e.md](docs_en/appendix-e.md) |
| F スクリプト索引 | [docs/appendix-f.md](docs/appendix-f.md) | [docs_en/appendix-f.md](docs_en/appendix-f.md) |

---

## リポジトリ構成

```text
yukkuri-hugging-face/
├── docs/              # 本書 Markdown（日本語）
├── docs_en/           # 本書 Markdown（English）
├── scripts/           # ハンズオン用 Python スクリプト
│   └── data/          # サンプル CSV / JSONL
├── log/               # 実行ログ・学習出力（.gitignore で除外）
├── .env.example       # 環境変数テンプレ（コピーして .env を作成）
├── requirements.txt
├── .cursor/skills/    # 章執筆用 Cursor Skill
└── README.md
```

スクリプト一覧と章との対応は [docs/appendix-f.md](docs/appendix-f.md) を参照してください。

---

## ハンズオンの進め方

1. **読む** — 会話とコードブロックを追う  
2. **実行** — `python scripts/...` を手元で動かす  
3. **改造** — 各章の「お題」に挑戦する  
4. **振り返り** — 章末の「霊夢のメモ帳」を自分の言葉でまとめる  

Hub へモデルを push する章では、事前に `huggingface-cli login` が必要です。トークンは `.env` に置き、リポジトリにコミットしないでください。

---

## 第10章（総合プロジェクト）の実行例

```bash
python scripts/ch10_prepare_data.py
python scripts/ch10_lora_train.py --smoke --epochs 1   # 流れ確認（CPU 可）
python scripts/ch10_lora_train.py --epochs 5           # 日本語本番（要 DL）
python scripts/ch10_generate.py --situation "ボス撃破直後"
python scripts/ch10_gradio_app.py
```

---

## 必要条件

- Python **3.10+**（3.11 推奨）
- インターネット（初回のモデル・データセット DL）
- GPU … 任意（なくても CPU / [Google Colab](https://colab.research.google.com) で学習可能）

---

## ライセンス・注意

- 本リポジトリの文書・サンプルコードは **proprietary（All Rights Reserved）** です。無断複製・再配布・商用利用は禁止します。利用条件の詳細はリポジトリ管理者にお問い合わせください。
- Hub から利用する **各モデル・データセット** には個別のライセンスがあります。利用前に Model Card を必ず確認してください。
- 第10章の台本データは **学習用デモ** です。キャラクター・実況の商用利用には権利者の許諾が必要になる場合があります。

---

ゆっくりしていってね。
