"""SetFit: (1) fine-tuning kontrastif ST dengan cosine-similarity loss, (2) latih Logistic Regression di atas embedding.

Referensi paper: Section 3.1 (ST fine-tuning, Classification head training, Inference) dan Section 4.4
(cosine-similarity loss, batch 16, max_seq_len 256, 1 epoch, R=20).
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from .pairs import generate_pairs


@dataclass
class SetFitConfig:
    R: int = 20                      # jumlah iterasi pasangan (paper: R=20)
    pair_mode: str = "per_sample"    # "per_sample" (kode resmi) | "per_class" (rumus teks paper)
    batch_size: int = 16             # paper Sec 4.4
    epochs: int = 1                  # paper Sec 4.4
    lr: float = 2e-5                 # paper menulis 1e-3 (lihat PAPER_TO_CODE.md, catatan #2)
    weight_decay: float = 0.01       # default sentence-transformers (AdamW)
    warmup_ratio: float = 0.1        # default sentence-transformers
    head_max_iter: int = 1000        # LogisticRegression
    seed: int = 0
    head_C: float = 1.0        
    l2_normalize: bool = False 
               # LogisticRegression
    def to_dict(self) -> dict:
        return asdict(self)


class SetFitClassifier:
    def __init__(self, encoder, cfg: SetFitConfig | None = None):
        self.encoder = encoder
        self.cfg = cfg or SetFitConfig()
        self.head: LogisticRegression | None = None
        # simpan bobot awal agar tiap split mulai dari checkpoint pretrained yang sama
        self._init_state = copy.deepcopy({k: v.detach().cpu() for k, v in encoder.state_dict().items()})
        self.last_train_info: dict = {}

    def reset(self) -> None:
        self.encoder.load_state_dict(self._init_state)
        self.head = None

    # ---- Langkah 1: fine-tuning ST secara kontrastif (Siamese) ----
    def finetune_encoder(self, texts: list[str], labels: list[int]) -> None:
        cfg = self.cfg
        pairs = generate_pairs(texts, labels, R=cfg.R, mode=cfg.pair_mode, seed=cfg.seed)
        steps_per_epoch = math.ceil(len(pairs) / cfg.batch_size)
        total_steps = steps_per_epoch * cfg.epochs
        warmup = int(cfg.warmup_ratio * total_steps)

        torch.manual_seed(cfg.seed)
        rng = random.Random(cfg.seed)
        params = [p for p in self.encoder.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (s + 1) / max(1, warmup) if s < warmup else max(0.0, (total_steps - s) / max(1, total_steps - warmup)),
        )
        use_amp = getattr(self.encoder, "amp", False) and self.encoder.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        self.encoder.train()
        losses = []
        for _ in range(cfg.epochs):
            rng.shuffle(pairs)
            for s in range(0, len(pairs), cfg.batch_size):
                batch = pairs[s : s + cfg.batch_size]
                a = self.encoder([p[0] for p in batch])
                b = self.encoder([p[1] for p in batch])
                target = torch.tensor([p[2] for p in batch], dtype=torch.float32, device=a.device)
                # CosineSimilarityLoss: MSE antara cos(u, v) dan label pasangan (1 sama kelas, 0 beda kelas)
                loss = F.mse_loss(F.cosine_similarity(a, b, dim=-1), target)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                losses.append(loss.item())
        self.encoder.eval()
        self.last_train_info = {
            "n_pairs": len(pairs),
            "steps": total_steps,
            "loss_first": float(np.mean(losses[: max(1, len(losses) // 10)])),
            "loss_last": float(np.mean(losses[-max(1, len(losses) // 10):])),
        }

    def _head_input(self, texts: list[str]) -> np.ndarray:
        emb = self.encoder.encode(texts)
        if self.cfg.l2_normalize:
            emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        return emb

    def train_head(self, texts: list[str], labels: list[int]) -> None:
        self.head = LogisticRegression(
            C=self.cfg.head_C, max_iter=self.cfg.head_max_iter, random_state=self.cfg.seed
        )
        self.head.fit(self._head_input(texts), labels)

    def fit(self, texts: list[str], labels: list[int]) -> "SetFitClassifier":
        self.reset()
        self.finetune_encoder(texts, labels)
        self.train_head(texts, labels)
        return self

    # ---- Inference: x_pred = CH(ST(x)) ----
    def predict(self, texts: list[str]) -> np.ndarray:
        assert self.head is not None, "panggil fit() dulu"
        return self.head.predict(self._head_input(texts))
