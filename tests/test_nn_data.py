"""Test nn_data.py bằng dữ liệu giả, không cần tải UIT-VSFC."""

import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import nn_data  # noqa: E402
import segment  # noqa: E402
from nn_data import PAD, UNK  # noqa: E402

TRAIN = pd.DataFrame({"text": [f"thầy dạy hay hiếm_{i} " + "a " * (i % 7) for i in range(100)],
                      "label": [i % 3 for i in range(100)]})
VAL = pd.DataFrame({"text": [f"thầy chỉ_có_ở_val chỉ_có_ở_val {'dạy ' * i}" for i in range(70)],
                    "label": [i % 3 for i in range(70)]})


@pytest.fixture(autouse=True)
def fake_data(monkeypatch):
    monkeypatch.setattr(segment, "load_segmented_subset", lambda level, seed: TRAIN)
    monkeypatch.setattr(segment, "load_segmented", lambda split: VAL)


def test_vocab_drops_singletons_and_reserves_pad_unk():
    vocab = nn_data.build_vocab(["b a a", "b a c"])
    assert vocab == {"a": 2, "b": 3}  # a: 3 lần, b: 2 lần, c: 1 lần -> UNK
    assert nn_data.encode("a c b", vocab) == [2, UNK, 3]


def test_validation_words_never_enter_vocab():
    _, vocab = nn_data.make_train_loader(10, 42)
    inputs, _ = next(iter(nn_data.make_eval_loader("validation", vocab)))
    assert "chỉ_có_ở_val" not in vocab  # xuất hiện 2 lần/câu nhưng chỉ ở val
    assert inputs[0, :3].tolist() == [vocab["thầy"], UNK, UNK]


def test_unk_is_seen_during_training():
    loader, _ = nn_data.make_train_loader(10, 42)
    assert any((inputs == UNK).any() for inputs, _ in loader)


def test_eval_loader_keeps_row_order():
    _, vocab = nn_data.make_train_loader(10, 42)
    loader = nn_data.make_eval_loader("validation", vocab)
    assert torch.cat([labels for _, labels in loader]).tolist() == VAL["label"].tolist()
    lengths = torch.cat([(inputs != PAD).sum(1) for inputs, _ in loader])
    assert lengths.tolist() == [3 + i for i in range(70)]


def test_train_order_depends_only_on_seed():
    def order(seed):
        loader, _ = nn_data.make_train_loader(10, seed)
        return [torch.cat([y for _, y in loader]).tolist() for _ in range(2)]

    first, second = order(42)
    assert first != second           # mỗi epoch một thứ tự khác
    assert order(42) == [first, second]
    assert order(43)[0] != first


def test_collate_pads_to_batch_maximum_and_minimum_length():
    one = torch.tensor(1)
    batch = [(torch.tensor([5, 6, 7, 8, 9, 10]), one), (torch.tensor([5]), one)]
    inputs, labels = nn_data.collate(batch)
    assert inputs.tolist() == [[5, 6, 7, 8, 9, 10], [5, PAD, PAD, PAD, PAD, PAD]]
    assert labels.shape == (2,)
    assert nn_data.collate(batch[1:])[0].shape == (1, nn_data.MIN_LENGTH)


def test_long_text_is_truncated():
    assert len(nn_data.encode("a " * 500, {"a": 2})) == nn_data.MAX_LENGTH
