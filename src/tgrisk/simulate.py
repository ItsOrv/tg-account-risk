"""Generate account health telemetry with a known ground truth.

The transition matrix and score distributions come from a real pool of 155
accounts sampled every five minutes for 40 days. Simulating lets us check the
pipeline against labels we control before pointing it at real telemetry, where
degradation events are rare enough that one lucky split can look like a working
model.

Degradations are rare (about 9 cautious->restricted transitions per million
samples), so the chain is advanced by sampling how long an account stays in a
state rather than by stepping through every sample and almost always staying
put. Same distribution, and it does not cost 20 million iterations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRUST_LEVELS = ("trusted", "cautious", "restricted", "cooldown")
HEALTHY_LEVELS = ("trusted", "cautious")
DEGRADED_LEVELS = ("restricted", "cooldown")

# Observed transition counts, pool of 155 accounts over 40 days.
OBSERVED_TRANSITIONS = {
    ("trusted", "cautious"): 49,
    ("trusted", "restricted"): 1,
    ("cautious", "trusted"): 109,
    ("cautious", "restricted"): 9,
    ("restricted", "cautious"): 10,
    ("restricted", "cooldown"): 7,
    ("cooldown", "restricted"): 6,
    ("cooldown", "cautious"): 1,
}

# Samples recorded at each level, i.e. how long accounts dwell there.
SAMPLES_PER_LEVEL = {
    "trusted": 265_322,
    "cautious": 1_003_233,
    "restricted": 5_644,
    "cooldown": 430,
}

# Health score, mean and standard deviation per level.
SCORE_STATS = {
    "trusted": (84.76, 3.95),
    "cautious": (70.33, 3.97),
    "restricted": (46.84, 8.05),
    "cooldown": (38.76, 0.43),
}

SOURCE_INTERVAL_MINUTES = 5
MEAN_FLOOD_STEP = 2.73


def transition_matrix() -> pd.DataFrame:
    """Row-stochastic matrix over TRUST_LEVELS, diagonal from dwell time."""
    size = len(TRUST_LEVELS)
    counts = np.zeros((size, size))
    index = {level: i for i, level in enumerate(TRUST_LEVELS)}

    for (source, target), count in OBSERVED_TRANSITIONS.items():
        counts[index[source], index[target]] = count

    for level, i in index.items():
        leaving = counts[i].sum()
        counts[i, i] = max(SAMPLES_PER_LEVEL[level] - leaving, 1.0)

    return pd.DataFrame(
        counts / counts.sum(axis=1, keepdims=True),
        index=list(TRUST_LEVELS),
        columns=list(TRUST_LEVELS),
    )


@dataclass
class SimulationConfig:
    n_accounts: int = 800
    days: int = 40
    sample_interval_minutes: int = 60
    seed: int = 0
    # Per-account multiplier on the rate of leaving a healthy level, lognormal
    # so a minority of accounts carry most of the risk. That is what the real
    # pool looks like: 23 of 155 accounts saw every flood event.
    fragility_sigma: float = 0.8
    # Scales every degradation rate. The real pool degrades so rarely that a
    # study-sized simulation yields single-digit positives; raise this to look
    # at pipeline behaviour under a heavier regime.
    risk_multiplier: float = 1.0
    transitions: pd.DataFrame = field(default_factory=transition_matrix)


def _jump_rates(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample leave probability and the distribution of where it lands."""
    leave = 1.0 - np.diag(matrix)
    destinations = matrix.copy()
    np.fill_diagonal(destinations, 0.0)
    totals = destinations.sum(axis=1, keepdims=True)
    destinations = np.divide(
        destinations, totals, out=np.zeros_like(destinations), where=totals > 0
    )
    return leave, destinations


def _walk(rng: np.random.Generator, leave, destinations, fragility, risk, steps, start):
    """Sequence of (level, duration) covering `steps` samples."""
    healthy = {TRUST_LEVELS.index(level) for level in HEALTHY_LEVELS}
    level = start
    elapsed = 0
    segments = []

    while elapsed < steps:
        rate = leave[level]
        if level in healthy:
            rate = min(rate * fragility * risk, 1.0)

        if rate <= 0:
            segments.append((level, steps - elapsed))
            break

        # Geometric holding time: how many samples until the chain moves.
        duration = int(rng.geometric(rate))
        duration = min(duration, steps - elapsed)
        segments.append((level, duration))
        elapsed += duration
        level = int(rng.choice(len(TRUST_LEVELS), p=destinations[level]))

    return segments


def simulate(config: SimulationConfig | None = None) -> pd.DataFrame:
    """One row per account per sample: trust level, health score, flood counter."""
    config = config or SimulationConfig()
    rng = np.random.default_rng(config.seed)

    per_sample = config.sample_interval_minutes / SOURCE_INTERVAL_MINUTES
    matrix = config.transitions.to_numpy()
    leave, destinations = _jump_rates(matrix)
    # Rates were measured at five-minute resolution; rescale to the output grid.
    leave = np.clip(leave * per_sample, 0.0, 1.0)

    steps = int(config.days * 24 * 60 / config.sample_interval_minutes)
    fragility = rng.lognormal(0.0, config.fragility_sigma, size=config.n_accounts)
    healthy_codes = [TRUST_LEVELS.index(level) for level in HEALTHY_LEVELS]
    degraded_codes = {TRUST_LEVELS.index(level) for level in DEGRADED_LEVELS}

    timestamps = pd.Timestamp("2026-06-16", tz="UTC") + pd.to_timedelta(
        np.arange(steps) * config.sample_interval_minutes, unit="m"
    )
    means = np.array([SCORE_STATS[level][0] for level in TRUST_LEVELS])
    deviations = np.array([SCORE_STATS[level][1] for level in TRUST_LEVELS])

    account_ids = np.repeat(np.arange(config.n_accounts), steps)
    codes = np.empty(config.n_accounts * steps, dtype=np.int8)
    floods = np.empty(config.n_accounts * steps, dtype=np.int32)

    for account in range(config.n_accounts):
        segments = _walk(
            rng, leave, destinations,
            fragility[account], config.risk_multiplier, steps,
            start=int(rng.choice(healthy_codes)),
        )
        offset = account * steps
        cursor = 0
        for level, duration in segments:
            codes[offset + cursor: offset + cursor + duration] = level
            cursor += duration

        window = codes[offset: offset + steps]
        degrading = np.isin(window, list(degraded_codes))
        increments = rng.poisson(MEAN_FLOOD_STEP * per_sample * 0.02, size=steps) * degrading
        floods[offset: offset + steps] = np.cumsum(increments)

    scores = rng.normal(means[codes], deviations[codes]).round().clip(0, 100)

    return pd.DataFrame(
        {
            "account_id": account_ids,
            "recorded_at": np.tile(timestamps, config.n_accounts),
            "trust_level": pd.Categorical.from_codes(codes, list(TRUST_LEVELS)),
            "score": scores,
            "flood_count": floods,
            "fragility": np.repeat(fragility, steps),
        }
    )
