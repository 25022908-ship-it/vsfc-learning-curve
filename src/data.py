"""Dữ liệu UIT-VSFC: tải về, đọc, kiểm tra, và tạo tập con train cho learning curve.

Chạy một lần:  python src/data.py
Sinh ra:       data/raw/*.txt             (không commit, giấy phép không rõ)
               splits/train_subsets.csv   (commit: file chỉ mục cố định)
               results/data_stats.json    (commit: thống kê để điền dataset_notes.md)
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SUBSETS_CSV = ROOT / "splits" / "train_subsets.csv"
STATS_JSON = ROOT / "results" / "data_stats.json"

# Google Drive ID, lấy từ loading script của uitnlp/vietnamese_students_feedback.
DRIVE_IDS = {
    ("train", "sentences"): "1nzak5OkrheRV1ltOGCXkT671bmjODLhP",
    ("train", "sentiments"): "1ye-gOZIBqXdKOoi_YxvpT6FeRNmViPPv",
    ("validation", "sentences"): "1sMJSR3oRfPc3fe1gK-V3W5F24tov_517",
    ("validation", "sentiments"): "1GiY1AOp41dLXIIkgES4422AuDwmbUseL",
    ("test", "sentences"): "1aNMOeZZbNwSRkjyCWAGtNCMa3YrshR-n",
    ("test", "sentiments"): "1vkQS5gI0is4ACU58-AbWusnemw7KZNfO",
}
EXPECTED_ROWS = {"train": 11426, "validation": 1583, "test": 3166}
LABELS = {0: "negative", 1: "neutral", 2: "positive"}

LEVELS = (10, 25, 50, 100)  # % dữ liệu train
SEEDS = (42, 43, 44)


# ---------- 1. Tải và đọc ----------

def raw_path(split: str, field: str) -> Path:
    return RAW_DIR / f"{split}_{field}.txt"


def download() -> None:
    """Tải các file còn thiếu. Chạy lại không tải lại file đã có."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for (split, field), file_id in DRIVE_IDS.items():
        path = raw_path(split, field)
        if path.exists():
            continue
        url = f"https://drive.google.com/uc?id={file_id}&export=download"
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        # Drive trả về trang HTML thay vì file khi link hỏng hoặc quá lượt tải.
        if content.lstrip()[:1] == b"<":
            raise RuntimeError(f"Drive trả về HTML thay vì dữ liệu: {url}")
        path.write_bytes(content)
        print(f"Đã tải {path.name}")


def read_lines(path: Path) -> list[str]:
    # Không dùng splitlines(): nó cắt cả ở ký tự như U+2028, làm lệch câu và nhãn.
    lines = path.read_text(encoding="utf-8-sig").split("\n")
    if lines[-1] == "":  # dòng rỗng do ký tự xuống dòng ở cuối file
        lines.pop()
    return [line.strip() for line in lines]


def load_split(split: str) -> pd.DataFrame:
    """Đọc một tập thành DataFrame [text, label]; số thứ tự dòng là ID của câu."""
    texts = read_lines(raw_path(split, "sentences"))
    labels = [int(x) for x in read_lines(raw_path(split, "sentiments"))]
    if not len(texts) == len(labels) == EXPECTED_ROWS[split]:
        raise ValueError(
            f"{split}: {len(texts)} câu, {len(labels)} nhãn, cần {EXPECTED_ROWS[split]}"
        )
    if set(labels) != set(LABELS):
        raise ValueError(f"{split}: nhãn lạ {sorted(set(labels))}")
    texts = [unicodedata.normalize("NFC", t) for t in texts]
    return pd.DataFrame({"text": texts, "label": labels})


# ---------- 2. Tập con lồng nhau, phân tầng ----------

def assign_levels(labels: np.ndarray, seed: int) -> np.ndarray:
    """Với mỗi câu, trả về mức NHỎ NHẤT chứa nó (10, 25, 50 hoặc 100).

    Tập con mức p là {câu có level <= p}, nên các tập luôn lồng nhau.
    """
    rng = np.random.default_rng(seed)
    result = np.full(len(labels), 100)
    for label in np.unique(labels):
        order = rng.permutation(np.flatnonzero(labels == label))
        # Từ lớn đến nhỏ: mức nhỏ ghi đè lên phần đầu của thứ tự đã xáo.
        for level in sorted(LEVELS, reverse=True):
            count = round(len(order) * level / 100)
            result[order[:count]] = level
    return result


def build_subsets(labels: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({f"seed_{s}": assign_levels(labels, s) for s in SEEDS})


def load_train_subset(level: int, seed: int) -> pd.DataFrame:
    """Hàm mà cả ba bậc mô hình dùng để lấy dữ liệu train."""
    if level not in LEVELS or seed not in SEEDS:
        raise ValueError(f"level phải thuộc {LEVELS}, seed phải thuộc {SEEDS}")
    levels = pd.read_csv(SUBSETS_CSV)[f"seed_{seed}"].to_numpy()
    return load_split("train")[levels <= level]


# ---------- 3. Thống kê ----------

def compute_stats(splits: dict[str, pd.DataFrame]) -> dict:
    # Khóa so trùng: bỏ qua khác biệt hoa/thường và khoảng trắng.
    keys = {
        name: df["text"].str.lower().str.split().str.join(" ")
        for name, df in splits.items()
    }
    stats = {}
    for name, df in splits.items():
        n_words = df["text"].str.split().str.len()
        counts = df["label"].value_counts()
        stats[name] = {
            "rows": len(df),
            "label_counts": {LABELS[i]: int(counts[i]) for i in LABELS},
            "label_percent": {LABELS[i]: round(100 * counts[i] / len(df), 2) for i in LABELS},
            "words_mean": round(float(n_words.mean()), 2),
            "words_p95": float(n_words.quantile(0.95)),
            "empty_texts": int((df["text"] == "").sum()),
            "duplicate_percent_within": round(100 * float(keys[name].duplicated().mean()), 2),
        }
        if name != "train":
            overlap = keys[name].isin(set(keys["train"])).mean()
            stats[name]["percent_also_in_train"] = round(100 * float(overlap), 2)
    # Cùng một câu nhưng khác nhãn trong train: dấu hiệu nhãn nhiễu.
    n_labels = splits["train"].groupby(keys["train"])["label"].nunique()
    stats["train"]["texts_with_conflicting_labels"] = int((n_labels > 1).sum())
    return stats


def main() -> None:
    download()
    splits = {name: load_split(name) for name in EXPECTED_ROWS}

    subsets = build_subsets(splits["train"]["label"].to_numpy())
    if SUBSETS_CSV.exists():
        # File chỉ mục là cố định: chỉ đối chiếu, không bao giờ ghi đè.
        if not pd.read_csv(SUBSETS_CSV).equals(subsets):
            raise RuntimeError(f"{SUBSETS_CSV} khác kết quả vừa tạo. Tìm nguyên nhân trước.")
        print("File chỉ mục đã có và khớp.")
    else:
        SUBSETS_CSV.parent.mkdir(exist_ok=True)
        subsets.to_csv(SUBSETS_CSV, index=False)

    stats = compute_stats(splits)
    stats["sha256"] = {
        raw_path(*key).name: hashlib.sha256(raw_path(*key).read_bytes()).hexdigest()
        for key in DRIVE_IDS
    }
    STATS_JSON.parent.mkdir(exist_ok=True)
    STATS_JSON.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    print("\nSố câu mỗi nhãn trong tập con:")
    for seed in SEEDS:
        for level in LEVELS:
            counts = load_train_subset(level, seed)["label"].value_counts()
            detail = ", ".join(f"{LABELS[i]}={counts[i]}" for i in LABELS)
            print(f"seed {seed}, {level:>3}%: tổng {counts.sum():>5} ({detail})")


if __name__ == "__main__":
    main()
