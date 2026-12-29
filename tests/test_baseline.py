"""Test baseline.py bằng dữ liệu giả, không cần tải UIT-VSFC."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import baseline  # noqa: E402
import data  # noqa: E402
import evaluate  # noqa: E402
import segment  # noqa: E402

WORDS = {0: "chán", 1: "bình_thường", 2: "hay"}


def make_split(name: str, n: int) -> pd.DataFrame:
    labels = np.arange(n) % 3
    # Mỗi tập có một từ riêng, dùng để phát hiện leakage.
    texts = [f"thầy dạy {WORDS[y]} ở lớp ! chỉ_có_ở_{name}" for y in labels]
    return pd.DataFrame({"text": texts, "label": labels})


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    splits = {"train": make_split("train", 300), "validation": make_split("validation", 30),
              "test": make_split("test", 60)}
    subset = lambda level, seed: splits["train"].iloc[: 3 * level]  # noqa: E731
    loaded = []

    def load(split):
        loaded.append(split)
        return splits[split]

    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(data, "load_split", load)
    monkeypatch.setattr(segment, "load_segmented", load)
    monkeypatch.setattr(segment, "load_segmented_subset", subset)
    monkeypatch.setattr(sys, "argv", ["baseline.py"])
    return tmp_path, loaded


def test_tokenizer_keeps_case_punctuation_and_single_characters():
    analyze = baseline.build_model(C=1, ngram_max=1).named_steps["tfidf"].build_analyzer()
    assert analyze("Thầy ở ý_tưởng ! : )") == ["Thầy", "ở", "ý_tưởng", "!", ":", ")"]


def test_vocabulary_comes_only_from_training_subset(fake_env, monkeypatch):
    built = []
    original = baseline.build_model
    monkeypatch.setattr(baseline, "build_model", lambda **p: built.append(original(**p)) or built[-1])
    baseline.run({"C": 1, "ngram_max": 1}, level=10, seed=42)
    vocabulary = built[0].named_steps["tfidf"].vocabulary_
    assert "chỉ_có_ở_train" in vocabulary
    assert "chỉ_có_ở_validation" not in vocabulary


def test_default_run_never_reads_test(fake_env):
    results, loaded = fake_env
    baseline.main()
    assert "test" not in loaded
    assert not (results / "test_metrics.csv").exists()
    runs = pd.read_csv(results / "validation_metrics.csv")
    # 8 dòng tuning + 12 dòng learning curve, trùng nhau đúng 1 dòng (100%, seed 42).
    assert len(runs) == 19
    assert (runs["f1_macro"] == 1).all()  # dữ liệu giả tách được hoàn toàn


def test_best_params_have_highest_validation_f1(fake_env):
    results, _ = fake_env
    for params in baseline.GRID:
        baseline.run(params, 100, 42)
    path = results / "validation_metrics.csv"
    runs = pd.read_csv(path)
    runs["f1_macro"] = [0.1, 0.2, 0.3, 0.9, 0.4, 0.5, 0.6, 0.7]
    runs.to_csv(path, index=False)
    assert baseline.select_best_params() == {"C": 1, "ngram_max": 2}


def test_final_requires_tuning_first(fake_env, monkeypatch):
    results, _ = fake_env
    baseline.run(baseline.GRID[0], 100, 42)
    monkeypatch.setattr(sys, "argv", ["baseline.py", "--final"])
    with pytest.raises(RuntimeError):
        baseline.main()
    assert not (results / "test_metrics.csv").exists()
