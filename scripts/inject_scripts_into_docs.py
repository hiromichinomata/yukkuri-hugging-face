#!/usr/bin/env python3
"""Inject full script sources into chapter markdown before 霊夢のメモ帳."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "ja"
SCRIPTS = ROOT / "scripts"

CHAPTER_FILES: dict[str, list[str]] = {
    "00": ["check_env.py"],
    "01": ["download_model.py", "inspect_model.py"],
    "02": [
        "ch02_pipeline_sentiment.py",
        "ch02_pipeline_translation.py",
        "ch02_pipeline_compare.py",
        "ch02_pipeline_vision.py",
        "ch02_pipeline_whisper.py",
    ],
    "03": [
        "ch03_tokenizer_compare.py",
        "ch03_tokenizer_batch.py",
        "ch03_tokenizer_custom_vocab.py",
    ],
    "04": ["ch04_forward.py", "ch04_generate.py", "ch04_quantize.py"],
    "05": [
        "ch05_load_dataset.py",
        "ch05_preprocess.py",
        "ch05_csv_to_dataset.py",
    ],
    "06": ["ch06_finetune.py", "ch06_push_hub.py"],
    "07": [
        "ch07_lora_train.py",
        "ch07_lora_save_adapter.py",
        "ch07_lora_switch.py",
    ],
    "08": ["ch08_benchmark.py"],
    "09": ["ch09_gradio_app.py", "app.py"],
    "10": [
        "ch10_prepare_data.py",
        "ch10_lora_train.py",
        "ch10_generate.py",
        "ch10_gradio_app.py",
        "ch10_eval_samples.py",
        "space_ch10_app.py",
    ],
}

DATA_FILES: dict[str, list[str]] = {
    "05": ["data/ch05_sample_reviews.csv"],
    "10": ["data/ch10_dialogues.jsonl"],
}

SECTION_HEADER = "## 本章スクリプト全文"
ANCHOR = "## 霊夢のメモ帳"
MARKER = "<!-- scripts-injected -->"


def build_section(chapter: str) -> str:
    lines = [
        SECTION_HEADER,
        "",
        MARKER,
        "",
        "**魔理沙**  ",
        "リポジトリがなくても手を動かせるよう、本章の **完成スクリプト** をそのまま載せるのだ。",
        "手元では `scripts/` 以下と同じファイル名で保存して実行すればよいZE。",
        "（`python scripts/xxx.py` と書いてある箇所は、保存先に合わせてパスを読み替えてくれ。）",
        "",
    ]

    for rel in CHAPTER_FILES.get(chapter, []):
        path = SCRIPTS / rel
        if not path.exists():
            raise FileNotFoundError(path)
        lines.extend(
            [
                f"### `scripts/{rel}`",
                "",
                "```python",
                path.read_text(encoding="utf-8").rstrip(),
                "```",
                "",
            ]
        )

    for rel in DATA_FILES.get(chapter, []):
        path = SCRIPTS / rel
        if not path.exists():
            raise FileNotFoundError(path)
        ext = path.suffix.lstrip(".")
        lang = "text" if ext in {"csv", "jsonl", "txt"} else ext
        lines.extend(
            [
                f"### `scripts/{rel}`（データファイル）",
                "",
                f"```{lang}",
                path.read_text(encoding="utf-8").rstrip(),
                "```",
                "",
            ]
        )

    lines.append("---")
    lines.append("")
    return "\n".join(lines)


def inject_chapter(chapter: str) -> bool:
    doc_path = DOCS / f"{chapter}.md"
    text = doc_path.read_text(encoding="utf-8")

    if MARKER in text:
        # Replace existing injected block
        start = text.index(SECTION_HEADER)
        end = text.index(ANCHOR)
        new_text = text[:start] + build_section(chapter) + text[end:]
    elif SECTION_HEADER in text:
        return False
    elif ANCHOR not in text:
        raise ValueError(f"Anchor not found in {doc_path}")
    else:
        new_text = text.replace(ANCHOR, build_section(chapter) + ANCHOR, 1)

    doc_path.write_text(new_text, encoding="utf-8")
    return True


def main() -> None:
    for chapter in CHAPTER_FILES:
        changed = inject_chapter(chapter)
        print(f"{chapter}.md: {'updated' if changed else 'skipped'}")


if __name__ == "__main__":
    main()
