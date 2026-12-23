"""Test bằng dữ liệu giả, không cần tải UIT-VSFC. Chạy: python -m pytest"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402

LABELS = np.array([0] * 460 + [1] * 40 + [2] * 500)  # lệch nhãn giống UIT-VSFC


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(data, "SUBSETS_CSV", tmp_path / "splits" / "s.csv")
    monkeypatch.setattr(data, "STATS_JSON", tmp_path / "results" / "s.json")
    monkeypatch.setattr(data, "EXPECTED_ROWS", {k: 1000 for k in data.EXPECTED_ROWS})
    data.RAW_DIR.mkdir()
    for split in data.EXPECTED_ROWS:
        texts = [f"câu {split} số {i}" for i in range(1000)]
        texts[0] = "Thầy dạy hay"  # câu trùng giữa ba tập
        data.raw_path(split, "sentences").write_text("\n".join(texts) + "\n", encoding="utf-8")
        data.raw_path(split, "sentiments").write_text("\n".join(map(str, LABELS)) + "\n")


@pytest.mark.parametrize("seed", data.SEEDS)
def test_nested_and_stratified(seed):
    levels = data.assign_levels(LABELS, seed)
    previous = set()
    for p in data.LEVELS:
        current = set(np.flatnonzero(levels <= p))
        assert previous <= current
        previous = current
        for label, total in ((0, 460), (1, 40), (2, 500)):
            assert (LABELS[list(current)] == label).sum() == round(total * p / 100)
    assert len(previous) == len(LABELS)


def test_seed_is_reproducible_and_matters():
    a = data.assign_levels(LABELS, 42)
    assert (a == data.assign_levels(LABELS, 42)).all()
    assert (a != data.assign_levels(LABELS, 43)).any()


def test_pipeline_end_to_end(fake_dataset):
    data.main()
    data.main()  # chạy lại phải khớp file chỉ mục cũ
    assert len(data.load_train_subset(10, 42)) == 100
    stats = data.compute_stats({s: data.load_split(s) for s in data.EXPECTED_ROWS})
    assert stats["test"]["percent_also_in_train"] == 0.1


def test_changed_index_file_is_not_overwritten(fake_dataset):
    data.main()
    data.SUBSETS_CSV.write_text(data.SUBSETS_CSV.read_text().replace("10", "25", 1))
    with pytest.raises(RuntimeError):
        data.main()


def test_misaligned_labels_are_rejected(fake_dataset):
    data.raw_path("train", "sentiments").write_text("0\n1\n2\n")
    with pytest.raises(ValueError):
        data.load_split("train")


def test_nfc_and_unusual_line_separator(fake_dataset):
    path = data.raw_path("train", "sentences")
    lines = path.read_text(encoding="utf-8").split("\n")
    lines[1] = "ho\u0323c\u2028tốt"  # dạng tổ hợp + U+2028
    path.write_text("\n".join(lines), encoding="utf-8")
    assert data.load_split("train")["text"][1] == "h\u1ecdc\u2028tốt"
