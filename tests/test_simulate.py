import numpy as np
import pytest

from tgrisk.simulate import (
    SCORE_STATS,
    TRUST_LEVELS,
    SimulationConfig,
    simulate,
    transition_matrix,
)


def test_transition_matrix_is_row_stochastic():
    matrix = transition_matrix()
    assert list(matrix.index) == list(TRUST_LEVELS)
    np.testing.assert_allclose(matrix.sum(axis=1).to_numpy(), 1.0, atol=1e-12)
    assert (matrix.to_numpy() >= 0).all()


def test_dwell_dominates_every_row():
    """Accounts mostly stay put; a diagonal below 0.9 means the rates are wrong."""
    matrix = transition_matrix()
    assert (np.diag(matrix.to_numpy()) > 0.9).all()


def test_simulate_shape_and_columns():
    frame = simulate(SimulationConfig(n_accounts=5, days=2, seed=0))
    assert set(frame.columns) == {
        "account_id", "recorded_at", "trust_level", "score", "flood_count", "fragility",
    }
    assert frame["account_id"].nunique() == 5
    assert len(frame) == 5 * 2 * 24


def test_simulate_is_deterministic_for_a_seed():
    left = simulate(SimulationConfig(n_accounts=4, days=2, seed=7))
    right = simulate(SimulationConfig(n_accounts=4, days=2, seed=7))
    assert left.equals(right)


def test_different_seeds_diverge():
    left = simulate(SimulationConfig(n_accounts=4, days=2, seed=1))
    right = simulate(SimulationConfig(n_accounts=4, days=2, seed=2))
    assert not left["score"].equals(right["score"])


def test_flood_counter_never_decreases():
    frame = simulate(SimulationConfig(n_accounts=10, days=5, seed=3, risk_multiplier=50))
    for _, group in frame.groupby("account_id"):
        assert group["flood_count"].is_monotonic_increasing


def test_scores_track_their_trust_level():
    frame = simulate(SimulationConfig(n_accounts=60, days=20, seed=4, risk_multiplier=80))
    means = frame.groupby("trust_level", observed=True)["score"].mean()

    for level in means.index:
        expected = SCORE_STATS[str(level)][0]
        assert abs(means[level] - expected) < 3, f"{level} drifted from the observed mean"


def test_risk_multiplier_increases_degradation():
    low = simulate(SimulationConfig(n_accounts=60, days=20, seed=5, risk_multiplier=1))
    high = simulate(SimulationConfig(n_accounts=60, days=20, seed=5, risk_multiplier=100))

    degraded = ["restricted", "cooldown"]
    assert high["trust_level"].isin(degraded).sum() > low["trust_level"].isin(degraded).sum()


def test_scores_stay_in_range():
    frame = simulate(SimulationConfig(n_accounts=20, days=5, seed=6, risk_multiplier=40))
    assert frame["score"].between(0, 100).all()


@pytest.mark.parametrize("interval", [30, 60, 120])
def test_sample_interval_controls_row_count(interval):
    frame = simulate(
        SimulationConfig(n_accounts=2, days=1, seed=0, sample_interval_minutes=interval)
    )
    assert len(frame) == 2 * int(24 * 60 / interval)
