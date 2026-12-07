"""Metrik evaluasi sesuai Tabel 6 paper: Accuracy, kecuali Amazon Counterfactual memakai MCC."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, matthews_corrcoef

METRIC_BY_DATASET = {
    "sst5": "accuracy",
    "amazon_cf": "mcc",
    "cr": "accuracy",
    "emotion": "accuracy",
    "enron_spam": "accuracy",
    "ag_news": "accuracy",
    "synthetic": "accuracy",
}


def compute_score(dataset: str, y_true, y_pred) -> float:
    """Skor dalam skala 0-100 (sama dengan skala di Tabel 2 paper)."""
    metric = METRIC_BY_DATASET[dataset]
    if metric == "mcc":
        return float(matthews_corrcoef(y_true, y_pred)) * 100.0
    return float(accuracy_score(y_true, y_pred)) * 100.0
