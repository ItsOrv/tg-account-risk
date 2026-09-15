"""Metrics for a heavily imbalanced early-warning problem.

ROC-AUC is reported because people ask for it, but at a 0.3% positive rate it
flatters everything. Average precision and precision@k are what decide whether
an operator's review queue is worth opening.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class Metrics:
    n_test: int
    n_positive: int
    positive_rate: float
    average_precision: float
    ap_low: float
    ap_high: float
    roc_auc: float
    precision_at_1pct: float
    recall_at_1pct: float
    lift_at_1pct: float

    def as_dict(self) -> dict:
        return asdict(self)


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k_fraction: float = 0.01):
    """Precision and recall if an operator reviews the top k_fraction by score."""
    k = max(int(round(len(scores) * k_fraction)), 1)
    top = np.argsort(scores)[::-1][:k]
    hits = int(y_true[top].sum())
    total = int(y_true.sum())
    return hits / k, (hits / total if total else 0.0)


def bootstrap_average_precision(y_true, scores, n_resamples=400, seed=0):
    """Percentile interval for AP. With a few hundred positives it is wide."""
    rng = np.random.default_rng(seed)
    values = []
    size = len(y_true)

    for _ in range(n_resamples):
        idx = rng.integers(0, size, size)
        if y_true[idx].sum() == 0:
            continue
        values.append(average_precision_score(y_true[idx], scores[idx]))

    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def evaluate(y_true: np.ndarray, scores: np.ndarray, seed: int = 0) -> Metrics:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)

    positives = int(y_true.sum())
    rate = positives / len(y_true) if len(y_true) else 0.0
    precision, recall = precision_at_k(y_true, scores)
    low, high = bootstrap_average_precision(y_true, scores, seed=seed)

    return Metrics(
        n_test=len(y_true),
        n_positive=positives,
        positive_rate=rate,
        average_precision=float(average_precision_score(y_true, scores)),
        ap_low=low,
        ap_high=high,
        roc_auc=float(roc_auc_score(y_true, scores)),
        precision_at_1pct=precision,
        recall_at_1pct=recall,
        lift_at_1pct=(precision / rate) if rate else float("nan"),
    )
