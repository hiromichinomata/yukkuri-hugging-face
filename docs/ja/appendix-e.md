# 付録E　参考リンク

> 公式ドキュメント・コース・コミュニティ。URL は執筆時点のもの。404 の場合はサイト内検索を。

---

**霊夢**  
本、終わったあと、どこを見ればいいのだ？

**魔理沙**  
**公式 docs** が正解ルートだZE。コミュニティは質問用。リンクはブックマークして使い回せ。

---

## E.1 Hugging Face 公式

| 名前 | URL | 用途 |
|------|-----|------|
| Hub トップ | https://huggingface.co | モデル・データセット検索 |
| Transformers ドキュメント | https://huggingface.co/docs/transformers | API リファレンス |
| Datasets ドキュメント | https://huggingface.co/docs/datasets | データ読込・`map` |
| Hub クライアント | https://huggingface.co/docs/huggingface_hub | CLI・認証・アップロード |
| PEFT | https://huggingface.co/docs/peft | LoRA 等 |
| Accelerate | https://huggingface.co/docs/accelerate | 分散・混合精度 |
| Gradio | https://www.gradio.app/docs | UI |
| Spaces ドキュメント | https://huggingface.co/docs/hub/spaces | デプロイ |
| Model Cards | https://huggingface.co/docs/hub/model-cards | README の書き方 |
| ライセンス一覧 | https://huggingface.co/docs/hub/repositories-licenses | 利用条件 |

---

## E.2 学習コース・チュートリアル

| 名前 | URL | 備考 |
|------|-----|------|
| HF 無料コース | https://huggingface.co/learn | NLP / LLM コース |
| Transformers クイックツアー | https://huggingface.co/docs/transformers/quicktour | pipeline の公式版 |
| Open Source AI Cookbook | https://huggingface.co/learn/cookbook | レシピ集 |
| PEFT クイックツアー | https://huggingface.co/docs/peft/quicktour | LoRA 入門 |

---

## E.3 PyTorch・周辺

| 名前 | URL | 備考 |
|------|-----|------|
| PyTorch 公式 | https://pytorch.org | |
| Get Started（CUDA） | https://pytorch.org/get-started/locally/ | wheel 選択 |
| bitsandbytes | https://github.com/TimDettmers/bitsandbytes | 8bit / 4bit |

---

## E.4 推論・運用（発展）

| 名前 | URL | 備考 |
|------|-----|------|
| Optimum | https://huggingface.co/docs/optimum | ONNX 等（第8章） |
| Text Generation Inference | https://github.com/huggingface/text-generation-inference | TGI |
| vLLM | https://github.com/vllm-project/vllm | 高速推論 |
| Safetensors | https://huggingface.co/docs/safetensors | 重み形式 |

---

## E.5 コミュニティ

| 名前 | URL | 備考 |
|------|-----|------|
| HF フォーラム | https://discuss.huggingface.co | 質問・不具合報告 |
| Discord | https://hf.co/join/discord | チャット |
| GitHub transformers | https://github.com/huggingface/transformers | Issue・PR |
| GitHub datasets | https://github.com/huggingface/datasets | |

質問するときのコツ:

```
- transformers / datasets のバージョン
- 最小再現コード（10行程度）
- エラー全文
- GPU の有無（check_env.py の出力）
```

---

## E.6 日本語リソース（任意）

| 名前 | 備考 |
|------|------|
| 各社技術ブログ | 日本語モデル（rinna 等）の事例 |
| Qiita / Zenn | 「Hugging Face」「LoRA」で検索 |
| 本書リポジトリ | `docs/ja/` 本編 + 付録 |

日本語モデル例（第10章）:

- https://huggingface.co/rinna/japanese-gpt2-medium

---

## E.7 本書内の戻り先

| やりたいこと | 章 |
|--------------|-----|
| 環境 | 第0章、`appendix-a.md` |
| Hub | 第1章 |
| すぐ動かす | 第2章 |
| 学習 | 第6〜7章 |
| 公開 | 第9〜10章 |
| コマンド | `appendix-b.md` |
| エラー | `appendix-d.md` |
| スクリプト一覧 | `appendix-f.md` |

---

## 霊夢のメモ帳（付録E）

1. **公式 docs** が最優先。  
2. 詰まったら **フォーラム** に最小再現付きで質問。  
3. 本書は **入門の一本道**、深掘りは各公式へ。
