"""Command line entry point: tgrisk simulate | build | train."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .evaluate import evaluate
from .features import FEATURE_COLUMNS, WindowSpec, build_dataset
from .model import account_split, build_model, score_baseline, time_split
from .simulate import SimulationConfig, simulate


def _simulate(args) -> pd.DataFrame:
    return simulate(
        SimulationConfig(
            n_accounts=args.accounts,
            days=args.days,
            seed=args.seed,
            risk_multiplier=args.risk_multiplier,
        )
    )


def cmd_simulate(args) -> int:
    frame = _simulate(args)
    frame.to_parquet(args.out, index=False)
    degraded = frame["trust_level"].isin(["restricted", "cooldown"])
