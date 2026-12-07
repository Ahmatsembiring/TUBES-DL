"""Angka target dari paper (Tabel 2, hlm. 6, SetFit-MPNet) dan aturan ambang dari panduan tugas besar."""

from __future__ import annotations

# Skor SetFit-MPNet (paraphrase-mpnet-base-v2), rata-rata 10 split acak.
PAPER_TARGETS: dict[int, dict[str, float]] = {
    8: {"sst5": 43.6, "amazon_cf": 40.3, "cr": 88.5, "emotion": 48.8, "enron_spam": 90.1, "ag_news": 82.9},
    64: {"sst5": 51.9, "amazon_cf": 61.9, "cr": 90.4, "emotion": 76.2, "enron_spam": 96.1, "ag_news": 88.0},
}
PAPER_AVG_NO_AGNEWS = {8: 62.3, 64: 75.3}  # AGNews dikeluarkan (ada di training set T-Few)
AVG_DATASETS = ["sst5", "amazon_cf", "cr", "emotion", "enron_spam"]


def achievement(result: float, paper: float) -> float:
    """Capaian = hasil / angka paper (persen)."""
    return 100.0 * result / paper


def status(ach_pct: float) -> str:
    """Status sesuai Tabel 1 panduan: >=95 Tercapai, 90-<95 Mendekati, <90 Belum mencapai ambang."""
    if ach_pct >= 95.0:
        return "Tercapai"
    if ach_pct >= 90.0:
        return "Mendekati"
    return "Belum mencapai ambang"


def thresholds(paper: float) -> tuple[float, float]:
    """(batas Mendekati 90%, batas Tercapai 95%) dalam satuan metrik."""
    return 0.90 * paper, 0.95 * paper
