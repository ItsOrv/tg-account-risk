import numpy as np
import pandas as pd
import pytest

from tgrisk.evaluate import evaluate, precision_at_k
from tgrisk.features import WindowSpec, build_dataset
from tgrisk.model import account_split, build_model, score_baseline, time_split
from tgrisk.simulate import SimulationConfig, simulate


@pytest.fixture(scope="module")
def dataset():
    frame = simulate(SimulationConfig(n_accounts=60, days=14, seed=0, risk_multiplier=150))
    return build_dataset(frame, WindowSpec(lookback_hours=24, horizon_hours=12, stride_hours=6))


def test_time_split_does_not_leak_the_future(dataset):
    split = time_split(dataset)
    assert split.train["decision_at"].max() <= split.test["decision_at"].min()


def test_account_split_shares_no_accounts(dataset):
    split = account_split(dataset, seed=0)
    assert not set(split.train["account_id"]) & set(split.test["account_id"])


def test_splits_keep_every_row(dataset):
    for split in (time_split(dataset), account_split(dataset, seed=0)):
        assert len(split.train) + len(split.test) == len(dataset)


def test_split_refuses_to_hide_an_empty_positive_class():
    frame = pd.DataFrame(
        {
            "account_id": [0, 1] * 10,
            "decision_at": pd.date_range("2026-06-16", periods=20, freq="h", tz="UTC"),
            "degraded_within_horizon": [0] * 20,
        }
    )
    with pytest.raises(ValueError, match="no positives"):
        time_split(frame)


def test_model_beats_the_score_threshold(dataset):
    split = account_split(dataset, seed=0)
    x_train, y_train, x_test, y_test = split.matrices()

    model = build_model(seed=0)
    model.fit(x_train, y_train)

    trained = evaluate(y_test, model.predict_proba(x_test)[:, 1])
    baseline = evaluate(y_test, score_baseline(split.test))

    assert trained.average_precision > baseline.average_precision


def test_precision_at_k_finds_a_planted_signal():
    y_true = np.zeros(1000, dtype=int)
    y_true[:10] = 1
    scores = np.linspace(1, 0, 1000)

    precision, recall = precision_at_k(y_true, scores, k_fraction=0.01)
    assert precision == 1.0
    assert recall == 1.0


def test_metrics_report_the_class_balance():
    y_true = np.array([0] * 99 + [1])
    scores = np.random.default_rng(0).random(100)

    metrics = evaluate(y_true, scores)
    assert metrics.n_test == 100
    assert metrics.n_positive == 1
    assert metrics.positive_rate == pytest.approx(0.01)


def test_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(0)
    y_true = (rng.random(2000) < 0.05).astype(int)
    scores = y_true * 0.5 + rng.random(2000) * 0.5

    metrics = evaluate(y_true, scores)
    assert metrics.ap_low <= metrics.average_precision <= metrics.ap_high


def test_lift_is_one_for_random_scores():
    rng = np.random.default_rng(1)
    y_true = (rng.random(20000) < 0.02).astype(int)

    metrics = evaluate(y_true, rng.random(20000))
    assert 0.3 < metrics.lift_at_1pct < 3.0
