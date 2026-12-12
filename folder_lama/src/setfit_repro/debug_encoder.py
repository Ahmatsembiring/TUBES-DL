"""Encoder mini (hashing bag-of-words) KHUSUS untuk uji alur kode tanpa GPU/internet.
Bukan bagian dari reproduksi paper; antarmukanya sama dengan HFSentenceEncoder."""

from __future__ import annotations

import zlib

import numpy as np
import torch
import torch.nn as nn


class HashingEncoder(nn.Module):
    def __init__(self, dim: int = 64, buckets: int = 4096, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.buckets = buckets
        self.emb = nn.EmbeddingBag(buckets, dim, mode="mean")
        self.device = torch.device("cpu")
        self.amp = False

    def _ids(self, text: str) -> list[int]:
        toks = text.lower().split() or ["<empty>"]
        return [zlib.crc32(t.encode()) % self.buckets for t in toks]

    def forward(self, texts: list[str]) -> torch.Tensor:
        ids, offsets = [], []
        for t in texts:
            offsets.append(len(ids))
            ids.extend(self._ids(t))
        return self.emb(torch.tensor(ids), torch.tensor(offsets))

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        return self.forward(texts).numpy()
