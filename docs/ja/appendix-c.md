# 付録C　モデル選びのフローチャート

> 第1章・第4章・第10章で触れた「どのモデルを選ぶか」の意思決定用。

---

**霊夢**  
Hub にモデル多すぎて、選べないのだ…

**魔理沙**  
タスクと言語と GPU で枝刈りするZE。下のフローに沿えばだいたい決まる。

---

## C.1 全体フロー（テキスト版）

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

## C.2 Mermaid フロー（ビューアで表示）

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

## C.3 タスク別の出発点（本書で使った ID）

| タスク | 本書の例 | サイズ感 |
|--------|----------|----------|
| 感情分析（英） | `distilbert-base-uncased-finetuned-sst-2-english` | 小 |
| 感情分析（日） | `daigo/bert-base-japanese-sentiment` 等（第2章） | 中 |
| 翻訳 | `staka/fugumoji-enja` 等（第2章） | 中 |
| 分類 FT | `distilbert-base-uncased` + 自作データ（第6章） | 小 |
| LoRA デモ | `distilgpt2` / `rinna/japanese-gpt2-medium` | 小〜中 |
| 画像 | `google/vit-base-patch16-224`（第2章） | 中 |
| 音声 | `openai/whisper-tiny`（第2章） | 小 |

---

## C.4 選定チェックリスト

Hub のモデルページで、次を **上から順に** 見る。

- [ ] **タスク**（Tags: `text-classification`, `text-generation` など）
- [ ] **言語**（日本語が含まれるか）
- [ ] **ダウンロード数・更新日**（あまり古くないか）
- [ ] **Model Card**（学習データ・限界・偏り）
- [ ] **ライセンス**（商用可か、クレジット要否）
- [ ] **推論例**（README のコードが動くか）
- [ ] **自分の GPU で載るか**（パラメータ数・量子化の有無）

---

## C.5 失敗パターンと切り替え

| うまくいかない | 次の一手 |
|----------------|----------|
| 日本語が壊れる | 日本語 Pretrained に変更 |
| OOM | 小モデル / batch↓ / LoRA / 8bit |
| 遅い | Distil 系 / 第8章バッチ計測 |
| 口調が合わない | データ追加 + LoRA（第10章） |
| ライセンス NG | 別モデル。商用なら Apache / MIT を優先 |

---

## 霊夢のメモ帳（付録C）

1. **タスク → 言語 → VRAM → ライセンス** の順で絞る。  
2. まず **pipeline で小さく試す**。  
3. Hub の **Model Card** を読まないと後で詰む。
