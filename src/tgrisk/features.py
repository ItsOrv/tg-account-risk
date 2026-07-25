"""Turn raw health samples into a supervised early-warning dataset.

One row per account per decision point: features from a lookback window,
label from a disjoint horizon after it. Windows are only emitted while the
account is healthy — asking whether a restricted account is about to be
restricted is not a useful question, and including those rows inflates every
metric.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .simulate import DEGRADED_LEVELS, HEALTHY_LEVELS

TRUST_ORDER = {"cooldown": 0, "restricted": 1, "cautious": 2, "trusted": 3}


@dataclass(frozen=True)
class WindowSpec:
    lookback_hours: int = 48
    horizon_hours: int = 24
    stride_hours: int = 6

    def __post_init__(self):
        for name in ("lookback_hours", "horizon_hours", "stride_hours"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


def _samples_per_hour(frame: pd.DataFrame) -> float:
    times = frame["recorded_at"].to_numpy()
    if len(times) < 2:
        raise ValueError("need at least two samples to infer the sampling rate")
    step = np.median(np.diff(times).astype("timedelta64[s]").astype(float))
    if step <= 0:
        raise ValueError("samples are not strictly ordered in time")
    return 3600.0 / step


def _window_features(window: pd.DataFrame) -> dict:
    score = window["score"].to_numpy(dtype=float)
    trust = window["trust_level"].map(TRUST_ORDER).to_numpy(dtype=float)
    flood = window["flood_count"].to_numpy(dtype=float)
    position = np.arange(len(score), dtype=float)

    # Slope over the window: a falling score is the signal we care about, and
    # the level alone does not distinguish "always been at 70" from "was 85".
    score_slope = np.polyfit(position, score, 1)[0] if len(score) > 1 else 0.0
    trust_slope = np.polyfit(position, trust, 1)[0] if len(trust) > 1 else 0.0
    half = max(len(score) // 2, 1)

    return {
        "score_mean": score.mean(),
        "score_min": score.min(),
        "score_std": score.std(),
        "score_slope": score_slope,
        "score_last": score[-1],
        "score_drop": score[:half].mean() - score[half:].mean(),
        "trust_mean": trust.mean(),
        "trust_min": trust.min(),
        "trust_slope": trust_slope,
        "cautious_share": float((trust == TRUST_ORDER["cautious"]).mean()),
        "flood_delta": flood[-1] - flood[0],
        "flood_total": flood[-1],
    }


def _history_features(levels: np.ndarray, scores: np.ndarray, per_hour: float) -> dict:
    """Everything known about the account up to the decision point.

    The recent window says how the account is doing now. It turns out that is
    not what predicts a degradation — the chain is close to memoryless, so the
    last two days look the same whether or not a jump is coming. What separates
    accounts is how restless they have been over their whole life: an account
    that keeps flapping between trusted and cautious leaves a healthy state more
    often, and eventually one of those exits lands somewhere bad.
    """
    changes = int((levels[1:] != levels[:-1]).sum()) if len(levels) > 1 else 0
    hours = max(len(levels) / per_hour, 1.0)

    return {
        "history_hours": hours,
        "history_transitions": changes,
        "history_transition_rate": changes / hours,
        "history_cautious_share": float((levels == "cautious").mean()),
        "history_score_mean": float(scores.mean()),
        "history_score_min": float(scores.min()),
    }


def build_dataset(frame: pd.DataFrame, spec: WindowSpec | None = None) -> pd.DataFrame:
    """Feature rows with a `degraded_within_horizon` label."""
    spec = spec or WindowSpec()
    frame = frame.sort_values(["account_id", "recorded_at"])
    per_hour = _samples_per_hour(frame[frame["account_id"] == frame["account_id"].iloc[0]])

    lookback = max(int(round(spec.lookback_hours * per_hour)), 2)
    horizon = max(int(round(spec.horizon_hours * per_hour)), 1)
    stride = max(int(round(spec.stride_hours * per_hour)), 1)

    healthy = set(HEALTHY_LEVELS)
    degraded = set(DEGRADED_LEVELS)
    rows = []

    for account_id, group in frame.groupby("account_id", sort=True):
        levels = group["trust_level"].astype(str).to_numpy()
        times = group["recorded_at"].to_numpy()
        total = len(group)

        for end in range(lookback, total - horizon + 1, stride):
            window = group.iloc[end - lookback: end]
            if not healthy.issuperset(set(levels[end - lookback: end])):
                continue

            future = levels[end: end + horizon]
            features = _window_features(window)
            # Only data up to the decision point, never the horizon.
            features.update(_history_features(
                levels[:end], group["score"].to_numpy(dtype=float)[:end], per_hour
            ))
            features.update(
                account_id=account_id,
                decision_at=times[end - 1],
                degraded_within_horizon=int(bool(degraded.intersection(future))),
            )
            rows.append(features)

    if not rows:
        raise ValueError("no windows produced; check lookback/horizon against the series length")

    dataset = pd.DataFrame(rows)
    return dataset.sort_values(["decision_at", "account_id"]).reset_index(drop=True)


WINDOW_FEATURES = [
    "score_mean", "score_min", "score_std", "score_slope", "score_last",
    "score_drop", "trust_mean", "trust_min", "trust_slope", "cautious_share",
    "flood_delta", "flood_total",
]

HISTORY_FEATURES = [
    "history_hours", "history_transitions", "history_transition_rate",
    "history_cautious_share", "history_score_mean", "history_score_min",
]

FEATURE_COLUMNS = WINDOW_FEATURES + HISTORY_FEATURES
