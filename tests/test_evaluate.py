"""Test evaluate.py bằng nhãn giả, không cần tải UIT-VSFC."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402
import evaluate  # noqa: E402

Y = {
    "validation": np.array([0, 0, 0, 0, 1, 2, 2, 2, 2, 2]),
    "test": np.array([0] * 9 + [1] * 2 + [2] * 9),
}


@pytest.fixture(autouse=True)
def fake_env(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(data, "load_split", lambda split: pd.DataFrame({"label": Y[split]}))
    return tmp_path


def run(y_pred, **kwargs):
    defaults = dict(model="m", level=10, seed=42, params={"a": 1, "b": 2}, n_params=3,
                    train_seconds=1.0, infer_seconds=0.5)
    return evaluate.evaluate_run(y_pred, **{**defaults, **kwargs})


def test_metrics_match_hand_calculation():
    # Luôn đoán "positive": precision 5/10, recall 1 -> F1 = 2/3; hai nhãn kia F1 = 0.
    row = run(np.full(10, 2))
    assert row["f1_positive"] == pytest.approx(2 / 3, abs=1e-6)
    assert row["f1_macro"] == pytest.approx(2 / 9, abs=1e-6)
    assert row["accuracy"] == 0.5
    assert row["infer_seconds_per_1000"] == 50
    assert row["confusion"] == "[[0, 0, 4], [0, 0, 1], [0, 0, 5]]"


def test_missing_class_still_counts_as_zero():
    # Tập không có nhãn 1 nào: macro vẫn phải chia cho 3, không phải 2.
    assert evaluate.compute_metrics([0, 2], [0, 2])["f1_macro"] == pytest.approx(2 / 3, abs=1e-6)


def test_test_set_is_untouched_without_final(fake_env, monkeypatch):
    loaded = []
    monkeypatch.setattr(
        data, "load_split", lambda s: loaded.append(s) or pd.DataFrame({"label": Y[s]})
    )
    with pytest.raises(ValueError):
        run(Y["test"])  # đưa dự đoán của test vào mà quên final=True
    run(Y["validation"])
    assert loaded == ["validation", "validation"]
    assert not (fake_env / "test_metrics.csv").exists()

    run(Y["test"], final=True)
    assert len(pd.read_csv(fake_env / "test_metrics.csv")) == 1
    assert len(pd.read_csv(fake_env / "validation_metrics.csv")) == 1


def test_test_set_rejects_second_hyperparameter_choice():
    run(Y["test"], final=True)
    run(Y["test"], final=True)  # chạy lại đúng cấu hình cũ thì được
    with pytest.raises(RuntimeError):
        run(Y["test"], final=True, params={"a": 99})


def test_rerun_replaces_row(fake_env):
    run(np.full(10, 2))
    run(Y["validation"], params={"b": 2, "a": 1})  # cùng cấu hình, khác thứ tự khóa
    run(Y["validation"], seed=43)
    runs = pd.read_csv(fake_env / "validation_metrics.csv")
    assert len(runs) == 2
    assert (runs["f1_macro"] == 1).all()
    assert len(list((fake_env / "predictions" / "validation").iterdir())) == 2


def test_summarize_uses_sample_sd():
    run(np.full(10, 2))
    run(Y["validation"], seed=43)
    summary = evaluate.summarize().iloc[0]
    assert summary["n_seeds"] == 2
    assert summary["sd"] == pytest.approx(np.std([2 / 9, 1], ddof=1), abs=1e-5)


@pytest.mark.parametrize("bad", [np.full(10, 3), np.full(10, np.nan), np.full(10, 0.5)])
def test_invalid_labels_are_rejected(bad):
    with pytest.raises(ValueError):
        run(bad)
