"""Sentence Transformer (ST) = Transformer body + mean pooling (Reimers & Gurevych, 2019).

Dipakai untuk paraphrase-mpnet-base-v2 (SetFit-MPNet), all-roberta-large-v1, paraphrase-MiniLM-L3-v2.
Kita tidak memakai `sentence_transformers.fit()`; loop training ditulis sendiri di trainer.py.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HFSentenceEncoder(nn.Module):
    def __init__(self, model_name: str, max_length: int = 256, normalize: bool = False, amp: bool = False):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.body = AutoModel.from_pretrained(model_name)
        self.max_length = max_length
        self.normalize = normalize
        self.amp = amp
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, texts: list[str]) -> torch.Tensor:
        """Embedding kalimat dengan gradient (dipakai saat fine-tuning)."""
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)
        use_amp = self.amp and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            hidden = self.body(**batch).last_hidden_state  # (B, T, H)
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # mean pooling
        emb = emb.float()
        return F.normalize(emb, dim=-1) if self.normalize else emb

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        was_training = self.training
        self.eval()
        # urutkan berdasarkan panjang agar padding efisien, lalu kembalikan ke urutan asal
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            emb = self.forward([texts[i] for i in idx]).cpu().numpy()
            for k, i in enumerate(idx):
                out[i] = emb[k]
        self.train(was_training)
        return np.stack(out)
