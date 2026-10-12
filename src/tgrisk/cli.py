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
    print(f"wrote {len(frame):,} samples to {args.out}")
    print(f"accounts that degraded: {frame.loc[degraded, 'account_id'].nunique()} / {args.accounts}")
    return 0


def cmd_build(args) -> int:
    frame = pd.read_parquet(args.samples)
    dataset = build_dataset(
        frame,
        WindowSpec(
            lookback_hours=args.lookback,
            horizon_hours=args.horizon,
            stride_hours=args.stride,
        ),
    )
    dataset.to_parquet(args.out, index=False)
    positives = int(dataset["degraded_within_horizon"].sum())
    print(f"wrote {len(dataset):,} windows to {args.out}")
    print(f"positives: {positives:,} ({positives / len(dataset):.3%})")
    return 0


def cmd_train(args) -> int:
    dataset = pd.read_parquet(args.dataset)
    results = {}

    for split in (time_split(dataset), account_split(dataset, seed=args.seed)):
        x_train, y_train, x_test, y_test = split.matrices()

        model = build_model(seed=args.seed)
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_test)[:, 1]

        results[split.name] = {
            "model": evaluate(y_test, scores, seed=args.seed).as_dict(),
            "baseline": evaluate(y_test, score_baseline(split.test), seed=args.seed).as_dict(),
        }

    print(json.dumps(results, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")

    _print_summary(results)
    return 0


def _print_summary(results: dict) -> None:
    print("\nsplit     model AP    baseline AP   lift@1%   positives")
    for name, payload in results.items():
        model, baseline = payload["model"], payload["baseline"]
        print(
            f"{name:9} {model['average_precision']:.4f}     "
            f"{baseline['average_precision']:.4f}        "
            f"{model['lift_at_1pct']:5.1f}x   {model['n_positive']}"
        )


def cmd_power(args) -> int:
    from .power import summarise, sweep

    frame = sweep(
        multipliers=tuple(args.multipliers),
        n_accounts=args.accounts,
        days=args.days,
        seeds=tuple(range(args.repeats)),
    )
    summary = summarise(frame)
    print(summary.to_string(index=False))
    if args.out:
        summary.to_csv(args.out, index=False)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tgrisk", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="generate telemetry")
    p.add_argument("--accounts", type=int, default=800)
    p.add_argument("--days", type=int, default=40)
    p.add_argument("--risk-multiplier", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="samples.parquet")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("build", help="turn samples into a labelled dataset")
    p.add_argument("--samples", default="samples.parquet")
    p.add_argument("--lookback", type=int, default=48)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--stride", type=int, default=6)
    p.add_argument("--out", default="dataset.parquet")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("train", help="fit and evaluate against the baseline")
    p.add_argument("--dataset", default="dataset.parquet")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("power", help="sweep the event rate to find the detection floor")
    p.add_argument("--multipliers", type=float, nargs="+", default=[1, 5, 20, 60, 150])
    p.add_argument("--accounts", type=int, default=600)
    p.add_argument("--days", type=int, default=40)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out")
    p.set_defaults(func=cmd_power)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
