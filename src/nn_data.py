"""Dữ liệu cho TextCNN: vocabulary, Dataset và DataLoader.

Xem thống kê (sau data.py và segment.py, CPU là đủ):  python src/nn_data.py
"""

from __future__ import annotations

from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

import data
import segment

PAD, UNK = 0, 1      # hai số dành riêng, từ thật bắt đầu từ 2
MIN_COUNT = 2        # từ chỉ xuất hiện 1 lần trong tập con -> UNK
MIN_LENGTH = 5       # kernel lớn nhất của TextCNN là 5, câu ngắn hơn sẽ gây lỗi
MAX_LENGTH = 128
BATCH_SIZE = 32


def build_vocab(texts) -> dict[str, int]:
    """Gán số cho từng từ. Chỉ được truyền vào câu của tập con đang train."""
    counts = Counter(word for text in texts for word in text.split())
    words = [word for word, count in counts.items() if count >= MIN_COUNT]
    # Từ phổ biến đứng trước; bằng nhau thì theo chữ cái, để lần nào cũng ra cùng số.
    words.sort(key=lambda word: (-counts[word], word))
    return {word: i for i, word in enumerate(words, start=2)}


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    return [vocab.get(word, UNK) for word in text.split()[:MAX_LENGTH]]


class SentimentDataset(Dataset):
    """Mỗi phần tử là (các số của câu, nhãn)."""

    def __init__(self, df, vocab: dict[str, int]):
        self.inputs = [torch.tensor(encode(text, vocab)) for text in df["text"]]
        self.labels = torch.tensor(df["label"].to_numpy())

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, i: int):
        return self.inputs[i], self.labels[i]


def collate(batch):
    """Ghép các câu dài ngắn khác nhau thành một batch [số câu, câu dài nhất]."""
    inputs, labels = zip(*batch)
    padded = pad_sequence(inputs, batch_first=True, padding_value=PAD)
    missing = MIN_LENGTH - padded.shape[1]
    if missing > 0:
        padded = torch.nn.functional.pad(padded, (0, missing), value=PAD)
    return padded, torch.stack(labels)


def make_train_loader(level: int, seed: int) -> tuple[DataLoader, dict[str, int]]:
    """Trả về DataLoader đã shuffle và vocabulary xây từ đúng tập con này."""
    df = segment.load_segmented_subset(level, seed)
    vocab = build_vocab(df["text"])
    loader = DataLoader(
        SentimentDataset(df, vocab),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),  # thứ tự batch lặp lại được
        collate_fn=collate,
    )
    return loader, vocab


def make_eval_loader(split: str, vocab: dict[str, int]) -> DataLoader:
    """validation hoặc test. Không shuffle: dự đoán phải khớp thứ tự dòng của evaluate_run()."""
    dataset = SentimentDataset(segment.load_segmented(split), vocab)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)


def main() -> None:
    lengths = segment.load_segmented("train")["text"].str.split().str.len()
    print(f"Độ dài câu train sau tách từ: p95={lengths.quantile(0.95):.0f}, "
          f"p99={lengths.quantile(0.99):.0f}, dài nhất={lengths.max()}, "
          f"{(lengths > MAX_LENGTH).sum()} câu bị cắt, {(lengths < MIN_LENGTH).sum()} câu ngắn hơn {MIN_LENGTH}")

    val_words = [w for text in segment.load_segmented("validation")["text"] for w in text.split()]
    for level in data.LEVELS:
        for seed in data.SEEDS:
            loader, vocab = make_train_loader(level, seed)
            tokens = torch.cat(loader.dataset.inputs)
            train_unk = (tokens == UNK).float().mean().item()
            val_unk = sum(word not in vocab for word in val_words) / len(val_words)
            print(f"{level:>3}% seed {seed}: vocab {len(vocab) + 2:>5} | {len(loader):>3} batch/epoch | "
                  f"UNK trong train {train_unk:.1%}, trong val {val_unk:.1%}")

    inputs, labels = next(iter(loader))
    print(f"Một batch: inputs {tuple(inputs.shape)} {inputs.dtype}, labels {tuple(labels.shape)} {labels.dtype}")


if __name__ == "__main__":
    main()
