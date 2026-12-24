"""Chuẩn hóa dấu thanh và tách từ cho UIT-VSFC, dùng chung cho cả ba bậc mô hình.

Chạy sau data.py, một lần mỗi phiên Colab:  python src/segment.py
Sinh ra:  data/segmented/{train,validation,test}.csv  (không commit)
"""

from __future__ import annotations

import os
import unicodedata
import urllib.request
from pathlib import Path

import pandas as pd

import data

SEGMENTED_DIR = data.ROOT / "data" / "segmented"
VNCORENLP_DIR = data.ROOT / "data" / "vncorenlp"

# Ghim commit để kết quả không đổi khi repo gốc cập nhật.
VNCORENLP_COMMIT = "62bbc58fe5d113c898eae112656be97dcf50b3a0"
VNCORENLP_FILES = (
    "VnCoreNLP-1.2.jar",
    "models/wordsegmenter/vi-vocab",
    "models/wordsegmenter/wordsegmenter.rdr",
)


# ---------- 1. Chuẩn hóa vị trí dấu thanh ----------

def build_tone_map() -> dict[str, str]:
    """Bảng 'òa' -> 'oà', 'ủy' -> 'uỷ'... giống bảng VinAI dùng cho PhoBERT."""
    tones = "\u0300\u0301\u0309\u0303\u0323"  # huyền, sắc, hỏi, ngã, nặng
    tone_map = {}
    for vowels in ("oa", "oe", "uy"):
        for first, second in (vowels, vowels.capitalize(), vowels.upper()):
            for tone in tones:
                old = unicodedata.normalize("NFC", first + tone + second)
                new = unicodedata.normalize("NFC", first + second + tone)
                tone_map[old] = new
    return tone_map


TONE_MAP = build_tone_map()


def normalize_tone(text: str) -> str:
    """Đầu vào phải ở dạng NFC (data.load_split đã làm)."""
    for old, new in TONE_MAP.items():
        text = text.replace(old, new)
    return text


# ---------- 2. Tách từ ----------

def load_segmenter():
    """Tải (nếu thiếu) và khởi động RDRSegmenter. Cần Java."""
    for name in VNCORENLP_FILES:
        path = VNCORENLP_DIR / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/{VNCORENLP_COMMIT}/{name}"
            with urllib.request.urlopen(url, timeout=120) as response:
                path.write_bytes(response.read())

    import py_vncorenlp  # import ở đây để load_segmented() không cần Java

    cwd = os.getcwd()
    try:
        return py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(VNCORENLP_DIR))
    finally:
        os.chdir(cwd)  # VnCoreNLP() tự đổi thư mục làm việc, phải đổi lại


def segment_text(segmenter, text: str) -> str:
    # word_segment trả về một list câu; một phản hồi có thể gồm nhiều câu.
    return " ".join(segmenter.word_segment(normalize_tone(text)))


# ---------- 3. Kiểm chứng ----------

def check_independent(segmenter, texts: pd.Series, segmented: pd.Series) -> None:
    """Tách lại 200 câu theo thứ tự khác: kết quả phải y hệt.

    Nếu khác, công cụ đang mang thông tin từ câu này sang câu khác (leakage).
    """
    for i, text in texts.sample(min(200, len(texts)), random_state=0).items():
        if segment_text(segmenter, text) != segmented[i]:
            raise RuntimeError(f"Kết quả tách từ phụ thuộc thứ tự, câu {i}: {text!r}")


def find_changed(texts: pd.Series, segmented: pd.Series) -> pd.Series:
    """Tách từ chỉ được thêm/bớt khoảng trắng và '_'. Trả về các câu vi phạm."""
    def letters(column: pd.Series) -> pd.Series:
        return column.str.replace(r"[\s_]", "", regex=True)

    return texts[letters(texts.map(normalize_tone)) != letters(segmented)]


# ---------- 4. Đọc kết quả ----------

def load_segmented(split: str) -> pd.DataFrame:
    path = SEGMENTED_DIR / f"{split}.csv"
    # keep_default_na=False: nếu không, câu "null" hoặc "NA" bị đọc thành NaN.
    df = pd.read_csv(path, keep_default_na=False)
    if len(df) != data.EXPECTED_ROWS[split]:
        raise ValueError(f"{path}: {len(df)} dòng, cần {data.EXPECTED_ROWS[split]}")
    return df


def load_segmented_subset(level: int, seed: int) -> pd.DataFrame:
    """Tập con train đã tách từ: hàm mà cả ba bậc mô hình gọi."""
    rows = data.load_train_subset(level, seed).index  # index = số dòng gốc
    return load_segmented("train").loc[rows]


def main() -> None:
    segmenter = load_segmenter()
    SEGMENTED_DIR.mkdir(parents=True, exist_ok=True)
    for split in data.EXPECTED_ROWS:
        df = data.load_split(split)
        segmented = df["text"].map(lambda text: segment_text(segmenter, text))

        if (segmented == "").any():
            raise RuntimeError(f"{split}: có câu rỗng sau khi tách từ")
        check_independent(segmenter, df["text"], segmented)
        changed = find_changed(df["text"], segmented)

        df.assign(text=segmented).to_csv(SEGMENTED_DIR / f"{split}.csv", index=False)
        tone_fixed = (df["text"].map(normalize_tone) != df["text"]).sum()
        print(
            f"{split}: {len(df)} câu | {tone_fixed} câu được sửa vị trí dấu | "
            f"{segmented.str.contains('_').mean():.1%} câu có từ ghép | "
            f"{len(changed)} câu bị đổi ký tự"
        )
        for i in list(changed.index[:3]) or [0, 1]:
            print(f"   [{i}] {df['text'][i]}\n    -> {segmented[i]}")


if __name__ == "__main__":
    main()
