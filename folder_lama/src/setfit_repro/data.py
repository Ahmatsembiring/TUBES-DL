"""Pemuatan dataset (Hugging Face Hub, organisasi SetFit) dan sampling few-shot N sampel per kelas."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

# Tabel 6 paper (6 dataset test). Semua ada di https://huggingface.co/SetFit
DATASETS = {
    "sst5": "SetFit/sst5",
    "amazon_cf": "SetFit/amazon_counterfactual_en",
    "cr": "SetFit/SentEval-CR",
    "emotion": "SetFit/emotion",
    "enron_spam": "SetFit/enron_spam",
    "ag_news": "SetFit/ag_news",
}


@dataclass
class Split:
    texts: list[str]
    labels: list[int]


def load_dataset_splits(name: str, max_test: int | None = None) -> tuple[Split, Split]:
    """Kembalikan (train, test). `synthetic` dipakai untuk smoke test offline."""
    if name == "synthetic":
        return _synthetic()
    from datasets import load_dataset

    ds = load_dataset(DATASETS[name])
    train, test = ds["train"], ds["test"]
    if max_test is not None and len(test) > max_test:
        test = test.shuffle(seed=0).select(range(max_test))
    return (
        Split(list(train["text"]), [int(y) for y in train["label"]]),
        Split(list(test["text"]), [int(y) for y in test["label"]]),
    )


def sample_few_shot(texts, labels, n_per_class: int, seed: int) -> tuple[list[str], list[int]]:
    """Ambil n_per_class contoh acak untuk tiap kelas. Seed berbeda -> split berbeda (10 split di paper)."""
    rng = random.Random(seed)
    by_label: dict[int, list[int]] = defaultdict(list)
    for i, y in enumerate(labels):
        by_label[int(y)].append(i)
    chosen: list[int] = []
    for y in sorted(by_label):
        if len(by_label[y]) < n_per_class:
            raise ValueError(f"Kelas {y} hanya punya {len(by_label[y])} contoh < N={n_per_class}")
        chosen.extend(rng.sample(by_label[y], n_per_class))
    rng.shuffle(chosen)
    return [texts[i] for i in chosen], [int(labels[i]) for i in chosen]


def _synthetic() -> tuple[Split, Split]:
    """Dataset 3 kelas berbasis kata kunci, hanya untuk uji alur kode tanpa internet."""
    vocab = {
        0: ["good", "great", "love", "excellent", "happy", "nice"],
        1: ["bad", "awful", "hate", "terrible", "sad", "poor"],
        2: ["table", "window", "street", "number", "paper", "other"],
    }
    filler = ["the", "a", "movie", "is", "really", "very", "it", "was", "this", "that"]
    rng = random.Random(123)

    def make(n):
        texts, labels = [], []
        for _ in range(n):
            y = rng.randrange(3)
            words = rng.choices(vocab[y], k=3) + rng.choices(filler, k=5)
            rng.shuffle(words)
            texts.append(" ".join(words))
            labels.append(y)
        return Split(texts, labels)

    return make(600), make(300)
