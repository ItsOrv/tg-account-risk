"""How many degradation events do you need before a model beats a threshold?

The pipeline is held fixed and the event rate is swept. If average precision
stays flat at the baseline until some number of positives and only then pulls
away, that number is the answer, and it tells you whether the telemetry you
actually have is worth modelling.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .evaluate import evaluate
from .features import WindowSpec, build_dataset
from .model import account_split, build_model, score_baseline
from .simulate import SimulationConfig, simulate


@dataclass
class PowerPoint:
    risk_multiplier: float
    n_accounts: int
    n_positive: int
    model_ap: float
    baseline_ap: float
    ratio: float


def sweep(
    multipliers=(1, 5, 20, 60, 150),
    n_accounts: int = 600,
    days: int = 40,
    seeds=(0, 1, 2),
    spec: WindowSpec | None = None,
) -> pd.DataFrame:
    spec = spec or WindowSpec()
    rows = []

    for multiplier in multipliers:
        for seed in seeds:
            frame = simulate(
                SimulationConfig(
                    n_accounts=n_accounts, days=days, seed=seed,
                    risk_multiplier=float(multiplier),
                )
            )
            try:
                dataset = build_dataset(frame, spec)
                split = account_split(dataset, seed=seed)
            except ValueError:
                # Not a single positive survived the split at this rate.
                continue

            x_train, y_train, x_test, y_test = split.matrices()
            model = build_model(seed=seed)
            model.fit(x_train, y_train)

            model_metrics = evaluate(y_test, model.predict_proba(x_test)[:, 1], seed=seed)
            baseline_metrics = evaluate(y_test, score_baseline(split.test), seed=seed)

            rows.append(
                PowerPoint(
                    risk_multiplier=float(multiplier),
                    n_accounts=n_accounts,
                    n_positive=model_metrics.n_positive,
                    model_ap=model_metrics.average_precision,
                    baseline_ap=baseline_metrics.average_precision,
                    ratio=model_metrics.average_precision / baseline_metrics.average_precision
                    if baseline_metrics.average_precision > 0 else float("nan"),
                ).__dict__
            )

    if not rows:
        raise ValueError("every configuration produced zero positives")
    return pd.DataFrame(rows)


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby("risk_multiplier")
        .agg(
            positives=("n_positive", "mean"),
            model_ap=("model_ap", "mean"),
            baseline_ap=("baseline_ap", "mean"),
            ratio=("ratio", "mean"),
            runs=("model_ap", "size"),
        )
        .reset_index()
    )
