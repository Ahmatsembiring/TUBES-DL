"""Pembentukan pasangan kalimat untuk fine-tuning kontrastif (Paper Section 3.1, 'ST fine-tuning').

Dua mode:
- "per_sample": untuk setiap sampel x_i dan setiap iterasi r=1..R dibentuk 1 pasangan positif
  (x_i, x_j dengan kelas sama) dan 1 pasangan negatif (x_i, x_j dengan kelas beda).
  Jumlah pasangan = 2 * R * |D|. Ini perilaku kode resmi (num_iterations=20).
- "per_class": mengikuti rumus teks paper secara harfiah: untuk tiap kelas c dibentuk R pasangan
  positif dan R pasangan negatif, sehingga |T| = 2 * R * |C|.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Sequence

Pair = tuple[str, str, float]


def _index_by_label(labels: Sequence[int]) -> dict[int, list[int]]:
    by_label: dict[int, list[int]] = defaultdict(list)
    for i, y in enumerate(labels):
        by_label[int(y)].append(i)
    return by_label


def _pick_positive(rng: random.Random, by_label, i: int, label: int) -> int:
    candidates = by_label[label]
    if len(candidates) == 1:  # tidak ada pasangan lain di kelas ini
        return i
    j = i
    while j == i:
        j = rng.choice(candidates)
    return j


def _pick_negative(rng: random.Random, by_label, label: int) -> int:
    other = [c for c in by_label if c != label]
    return rng.choice(by_label[rng.choice(other)])


def generate_pairs(
    texts: Sequence[str],
    labels: Sequence[int],
    R: int = 20,
    mode: str = "per_sample",
    seed: int = 0,
    shuffle: bool = True,
) -> list[Pair]:
    """Kembalikan list (teks_a, teks_b, target) dengan target 1.0 (sama kelas) atau 0.0 (beda kelas)."""
    if len(texts) != len(labels):
        raise ValueError("texts dan labels harus sama panjang")
    by_label = _index_by_label(labels)
    if len(by_label) < 2:
        raise ValueError("Butuh minimal 2 kelas untuk membentuk pasangan negatif")

    rng = random.Random(seed)
    pairs: list[Pair] = []

    if mode == "per_sample":
        for i, y in enumerate(labels):
            y = int(y)
            for _ in range(R):
                j = _pick_positive(rng, by_label, i, y)
                pairs.append((texts[i], texts[j], 1.0))
                k = _pick_negative(rng, by_label, y)
                pairs.append((texts[i], texts[k], 0.0))
    elif mode == "per_class":
        for c, idxs in by_label.items():
            for _ in range(R):
                i = rng.choice(idxs)
                j = _pick_positive(rng, by_label, i, c)
                pairs.append((texts[i], texts[j], 1.0))
                i = rng.choice(idxs)
                k = _pick_negative(rng, by_label, c)
                pairs.append((texts[i], texts[k], 0.0))
    else:
        raise ValueError(f"mode tidak dikenal: {mode!r} (pakai 'per_sample' atau 'per_class')")

    if shuffle:
        rng.shuffle(pairs)
    return pairs
