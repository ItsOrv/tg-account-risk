import numpy as np
import pandas as pd
import pytest

from tgrisk.features import FEATURE_COLUMNS, WindowSpec, build_dataset
from tgrisk.simulate import SimulationConfig, simulate


@pytest.fixture(scope="module")
def dataset():
    frame = simulate(SimulationConfig(n_accounts=40, days=12, seed=0, risk_multiplier=120))
    return build_dataset(frame, WindowSpec(lookback_hours=24, horizon_hours=12, stride_hours=6))


def test_every_declared_feature_is_present(dataset):
    missing = set(FEATURE_COLUMNS) - set(dataset.columns)
    assert not missing, f"declared but not produced: {sorted(missing)}"


def test_features_are_finite(dataset):
    assert np.isfinite(dataset[FEATURE_COLUMNS].to_numpy()).all()


def test_label_is_binary_and_has_both_classes(dataset):
    assert set(dataset["degraded_within_horizon"].unique()) == {0, 1}


def test_windows_are_only_emitted_while_healthy(dataset):
    """trust_min is the numeric code; cautious is 2, anything worse is below."""
    assert (dataset["trust_min"] >= 2).all()


def test_rows_are_ordered_by_decision_time(dataset):
    assert dataset["decision_at"].is_monotonic_increasing


def test_history_never_reaches_into_the_horizon():
    """history_hours must equal the time before the decision point, not after."""
    frame = simulate(SimulationConfig(n_accounts=3, days=10, seed=1))
    spec = WindowSpec(lookback_hours=24, horizon_hours=12, stride_hours=24)
    dataset = build_dataset(frame, spec)

    first = dataset.iloc[0]
    start = frame["recorded_at"].min()
    elapsed = (first["decision_at"] - start).total_seconds() / 3600
    assert first["history_hours"] == pytest.approx(elapsed + 1, abs=1.0)


def test_short_series_is_rejected():
    frame = simulate(SimulationConfig(n_accounts=2, days=1, seed=0))
    with pytest.raises(ValueError, match="no windows"):
        build_dataset(frame, WindowSpec(lookback_hours=48, horizon_hours=24))


@pytest.mark.parametrize("field", ["lookback_hours", "horizon_hours", "stride_hours"])
def test_window_spec_rejects_non_positive(field):
    with pytest.raises(ValueError, match=field):
        WindowSpec(**{field: 0})


def test_sampling_rate_needs_two_points():
    frame = pd.DataFrame(
        {
            "account_id": [0],
            "recorded_at": pd.to_datetime(["2026-06-16"], utc=True),
            "trust_level": ["trusted"],
            "score": [80.0],
            "flood_count": [0],
        }
    )
    with pytest.raises(ValueError, match="two samples"):
        build_dataset(frame)
