"""Bậc 1: TF-IDF + Logistic Regression.

Chạy sau data.py và segment.py (CPU là đủ):
    python src/baseline.py           tuning rồi chạy 4 mức x 3 seed, chấm trên validation
    python src/baseline.py --final   chấm test. CHỈ chạy ở bước báo cáo cuối cùng.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import data
import evaluate
import segment

MODEL_NAME = "tfidf_lr"
# Lưới ban đầu C = 0.1, 1, 10. C = 10 tốt nhất và nằm ở biên, nên mở rộng một nấc (28/12/2026).
GRID = [{"C": c, "ngram_max": n} for c, n in product((0.1, 1, 10, 100), (1, 2))]
TUNE_LEVEL, TUNE_SEED = 100, 42
MAX_ITER = 2000


def build_model(C: float, ngram_max: int) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=False,          # giữ hoa/thường như hai bậc còn lại
            token_pattern=r"\S+",     # mặc định bỏ dấu câu và từ một ký tự
            ngram_range=(1, ngram_max),
        )),
        ("lr", LogisticRegression(C=C, solver="lbfgs", max_iter=MAX_ITER)),
    ])


def run(params: dict, level: int, seed: int, final: bool = False) -> dict:
    """Train trên một tập con, dự đoán validation (hoặc test nếu final), chấm và lưu."""
    train = segment.load_segmented_subset(level, seed)
    target = segment.load_segmented("test" if final else "validation")

    model = build_model(**params)
    start = time.perf_counter()
    model.fit(train["text"], train["label"])  # vocabulary, IDF và LR chỉ thấy tập con này
    train_seconds = time.perf_counter() - start

    lr = model.named_steps["lr"]
    if lr.n_iter_.max() >= MAX_ITER:
        raise RuntimeError(f"LR chưa hội tụ sau {MAX_ITER} vòng: {params}")

    start = time.perf_counter()
    y_pred = model.predict(target["text"])
    infer_seconds = time.perf_counter() - start

    return evaluate.evaluate_run(
        y_pred,
        model=MODEL_NAME,
        level=level,
        seed=seed,
        params=params,
        n_params=lr.coef_.size + lr.intercept_.size,
        train_seconds=train_seconds,
        infer_seconds=infer_seconds,
        final=final,
    )


def select_best_params() -> dict:
    """Đọc kết quả tuning đã lưu, chọn F1 macro cao nhất trên validation."""
    runs = pd.read_csv(evaluate.RESULTS_DIR / "validation_metrics.csv")
    wanted = {json.dumps(p, sort_keys=True) for p in GRID}
    tuning = runs[
        (runs["model"] == MODEL_NAME)
        & (runs["level"] == TUNE_LEVEL)
        & (runs["seed"] == TUNE_SEED)
        & runs["params"].isin(wanted)
    ]
    if len(tuning) != len(GRID):
        raise RuntimeError(f"Cần đủ {len(GRID)} cấu hình tuning, mới có {len(tuning)}")
    return json.loads(tuning.loc[tuning["f1_macro"].idxmax(), "params"])


def print_rows(rows: list[dict]) -> None:
    columns = ["level", "seed", "params", "f1_macro", "accuracy",
               "f1_negative", "f1_neutral", "f1_positive", "n_params", "train_seconds"]
    print(pd.DataFrame(rows)[columns].round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="chấm trên test, chỉ dùng cuối project")
    final = parser.parse_args().final

    if not final:
        print(f"Tuning ở mức {TUNE_LEVEL}%, seed {TUNE_SEED}:")
        print_rows([run(params, TUNE_LEVEL, TUNE_SEED) for params in GRID])

    best = select_best_params()
    print(f"\nSiêu tham số được chọn: {best}")
    print(f"Learning curve trên {'TEST' if final else 'validation'}:")
    rows = [run(best, level, seed, final) for level in data.LEVELS for seed in data.SEEDS]
    print_rows(rows)

    # sd = 0 ở mức 100% là do thiết kế: 3 seed dùng cùng một tập train, lbfgs tất định.
    summary = pd.DataFrame(rows).groupby("level")["f1_macro"].agg(["mean", "std"])
    print("\nF1 macro theo mức dữ liệu:")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
