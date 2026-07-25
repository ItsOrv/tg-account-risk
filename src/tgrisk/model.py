"""Model and splits.

Two splits, because they answer different questions:

- `time`: train on the past, score the future. This is how the model would run
  in production, and it is the number to quote.
- `account`: hold out whole accounts. Catches a model that has memorised which
  account is fragile rather than learning what degradation looks like.

Both are reported. When they disagree by a lot, the model is leaking.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from .features import FEATURE_COLUMNS


@dataclass(frozen=True)
class Split:
    name: str
    train: pd.DataFrame
    test: pd.DataFrame

    def matrices(self):
        return (
            self.train[FEATURE_COLUMNS].to_numpy(),
            self.train["degraded_within_horizon"].to_numpy(),
            self.test[FEATURE_COLUMNS].to_numpy(),
            self.test["degraded_within_horizon"].to_numpy(),
        )


def time_split(dataset: pd.DataFrame, train_fraction: float = 0.6) -> Split:
    ordered = dataset.sort_values("decision_at")
    cutoff = ordered["decision_at"].quantile(train_fraction)
    train = ordered[ordered["decision_at"] <= cutoff]
    test = ordered[ordered["decision_at"] > cutoff]
    _require_positives(train, test, "time")
    return Split("time", train, test)


def account_split(dataset: pd.DataFrame, train_fraction: float = 0.6, seed: int = 0) -> Split:
    accounts = np.sort(dataset["account_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(accounts)
    cut = int(len(accounts) * train_fraction)
    train_accounts = set(accounts[:cut])

    mask = dataset["account_id"].isin(train_accounts)
    _require_positives(dataset[mask], dataset[~mask], "account")
    return Split("account", dataset[mask], dataset[~mask])


def _require_positives(train: pd.DataFrame, test: pd.DataFrame, name: str) -> None:
    for part, frame in (("train", train), ("test", test)):
        positives = int(frame["degraded_within_horizon"].sum())
        if positives == 0:
            raise ValueError(
                f"{name} split leaves no positives in {part}; "
                "simulate more accounts or raise risk_multiplier"
            )


def build_model(seed: int = 0) -> Pipeline:
    # Trees handle the raw scales fine, so no scaler. class_weight balanced
    # matters far more here: positives are well under one percent.
    return Pipeline(
        [
            (
                "gbdt",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    learning_rate=0.06,
                    max_leaf_nodes=15,
                    min_samples_leaf=40,
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.15,
                    class_weight="balanced",
                    random_state=seed,
                ),
            )
        ]
    )


def score_baseline(frame: pd.DataFrame) -> np.ndarray:
    """What you get without a model: the lower the recent health score, the worse.

    Any model that cannot beat this is not worth deploying.
    """
    return -frame["score_last"].to_numpy(dtype=float)
