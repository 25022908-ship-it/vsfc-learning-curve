"""Chấm điểm và ghi kết quả, dùng chung cho cả ba bậc mô hình.

Mỗi lần chạy ghi ra:
    results/{validation,test}_metrics.csv       một dòng cho mỗi cấu hình
    results/predictions/{validation,test}/*.csv số dòng + nhãn dự đoán (không có nội dung câu)

Mặc định chỉ chấm trên validation. Chỉ dùng final=True ở bước báo cáo cuối cùng.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import data

RESULTS_DIR = data.ROOT / "results"
RUN_KEY = ["model", "level", "seed", "params"]


def compute_metrics(y_true, y_pred) -> dict:
    """F1 macro là metric chính; các số còn lại để giải thích nó."""
    label_ids = list(data.LABELS)
    # labels=... giữ đủ 3 nhãn, kể cả khi mô hình không bao giờ đoán "neutral".
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, zero_division=0
    )
    metrics = {"f1_macro": f1.mean(), "accuracy": accuracy_score(y_true, y_pred)}
    for i, name in data.LABELS.items():
        metrics[f"f1_{name}"] = f1[i]
        metrics[f"precision_{name}"] = precision[i]
        metrics[f"recall_{name}"] = recall[i]
    metrics = {key: round(float(value), 6) for key, value in metrics.items()}
    # Hàng = nhãn thật, cột = nhãn dự đoán.
    metrics["confusion"] = json.dumps(confusion_matrix(y_true, y_pred, labels=label_ids).tolist())
    return metrics


def library_versions() -> str:
    names = ("numpy", "sklearn", "torch", "transformers")
    versions = {n: sys.modules[n].__version__ for n in names if n in sys.modules}
    return json.dumps({"python": platform.python_version(), **versions})


def save_metrics_row(path: Path, row: dict, final: bool) -> None:
    """Thay dòng cũ nếu trùng (model, level, seed, params), ngược lại thêm dòng mới."""
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    if final:
        # Trên test, mỗi (model, level, seed) chỉ được có một bộ siêu tham số.
        for old in rows:
            if all(old[k] == row[k] for k in RUN_KEY[:3]) and old["params"] != row["params"]:
                raise RuntimeError(
                    f"Cấu hình này đã chấm test với siêu tham số khác: {old['params']}. "
                    "Thử nhiều siêu tham số trên test là chọn mô hình bằng test."
                )
    rows = [old for old in rows if any(old[k] != row[k] for k in RUN_KEY)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([*rows, row]).sort_values(RUN_KEY).to_csv(path, index=False)


def evaluate_run(
    y_pred,
    *,
    model: str,
    level: int,
    seed: int,
    params: dict,
    n_params: int,
    train_seconds: float,
    infer_seconds: float,
    final: bool = False,
) -> dict:
    """Chấm một lần chạy và lưu lại.

    y_pred phải theo đúng thứ tự dòng của tập được chấm: validation, hoặc test nếu final=True.
    infer_seconds là thời gian dự đoán cả tập đó.
    """
    if level not in data.LEVELS or seed not in data.SEEDS:
        raise ValueError(f"level phải thuộc {data.LEVELS}, seed phải thuộc {data.SEEDS}")

    split = "test" if final else "validation"
    y_true = data.load_split(split)["label"].to_numpy()
    y_pred = np.asarray(y_pred)
    if y_pred.shape != y_true.shape:
        raise ValueError(f"{split} có {y_true.shape} nhãn, nhận được dự đoán cỡ {y_pred.shape}")
    if not np.isin(y_pred, list(data.LABELS)).all():
        raise ValueError(f"Nhãn dự đoán phải thuộc {list(data.LABELS)}")
    y_pred = y_pred.astype(int)

    params_text = json.dumps(params, sort_keys=True)  # {a,b} và {b,a} là cùng một cấu hình
    row = {
        "model": model,
        "level": level,
        "seed": seed,
        "params": params_text,
        **compute_metrics(y_true, y_pred),
        "n_params": n_params,
        "train_seconds": round(train_seconds, 3),
        "infer_seconds_per_1000": round(1000 * infer_seconds / len(y_true), 4),
        "versions": library_versions(),
    }
    save_metrics_row(RESULTS_DIR / f"{split}_metrics.csv", row, final)

    params_hash = hashlib.sha256(params_text.encode()).hexdigest()[:8]
    path = RESULTS_DIR / "predictions" / split / f"{model}_{level}_seed{seed}_{params_hash}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row": np.arange(len(y_pred)), "pred": y_pred}).to_csv(path, index=False)
    return row


def summarize(split: str = "validation") -> pd.DataFrame:
    """Trung bình ± độ lệch chuẩn của F1 macro giữa các seed, cho từng cấu hình."""
    runs = pd.read_csv(RESULTS_DIR / f"{split}_metrics.csv")
    return (
        runs.groupby(["model", "params", "level"])["f1_macro"]
        .agg(mean="mean", sd="std", n_seeds="count")  # std của pandas chia cho n - 1
        .reset_index()
    )
