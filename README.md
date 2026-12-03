# tg-account-risk

Can pooled Telegram account telemetry predict which accounts are about to be
restricted, early enough to do something about it?

Short answer: the pipeline works, but at the event rates a real pool produces
there are not enough degradations to build an operationally useful model. This
repo is the work that establishes that, and the sweep that says how much data
you would need.

I run a pool of ~160 accounts behind a platform of mine. Every account is
sampled for a health score and a trust level. Losing an account costs real
money, so an early-warning signal would be worth having. I wanted to know
whether the telemetry supports one before writing a job to act on it.

## What is in here

```
tgrisk simulate   generate telemetry with known ground truth
tgrisk build      turn samples into labelled windows
tgrisk train      fit, and compare against a threshold baseline
tgrisk power      sweep the event rate to find the detection floor
```

## The setup

**Data.** 155 accounts sampled every 5 minutes for 40 days: 1.27M rows, a health
score, and a trust level in `trusted / cautious / restricted / cooldown`.

Rather than publish operational telemetry, the simulator is parameterised from
it. The transition counts, dwell times, and per-level score distributions in
`simulate.py` are the measured ones:

| from → to | count | | level | samples | score mean ± sd |
|---|---|---|---|---|---|
| trusted → cautious | 49 | | trusted | 265,322 | 84.8 ± 4.0 |
| cautious → trusted | 109 | | cautious | 1,003,233 | 70.3 ± 4.0 |
| cautious → restricted | 9 | | restricted | 5,644 | 46.8 ± 8.1 |
| restricted → cooldown | 7 | | cooldown | 430 | 38.8 ± 0.4 |

Degradations are rare, so the chain is advanced by sampling holding times
instead of stepping through 20 million samples that almost always stay put.

**Task.** At each decision point, using only data up to that moment, will this
account enter `restricted` or `cooldown` in the next 24 hours? Windows are
emitted only while the account is healthy — scoring already-restricted accounts
inflates every metric and answers nothing.

**Baseline.** Rank by the most recent health score. A model that cannot beat one
`ORDER BY` is not worth deploying.

**Splits.** Both are reported. `time` trains on the past and scores the future,
which is how it would run. `account` holds out whole accounts, which catches a
model that memorised which account is fragile instead of learning what
degradation looks like.

## Results

`tgrisk power --multipliers 1 20 100 --accounts 400 --days 40 --repeats 2`

| event rate | positives | model AP | baseline AP | model / baseline |
|---|---|---|---|---|
| observed | 63 | 0.0097 | 0.0038 | 2.25× |
| 20× | 910 | 0.0793 | 0.0514 | 1.54× |
| 100× | 1894 | 0.2526 | 0.1712 | 1.48× |

Two things worth reading off this:

**The pipeline is sound.** At every rate the model beats the baseline, and
average precision climbs with the number of positives in the way it should. The
features and splits are not broken.

**The data is not enough.** At the observed rate, average precision is 0.0097 —
about 1 in 100 flagged accounts is a real catch. The bootstrap interval is wide
enough to swallow the difference. You need something like 900 degradation
events before the model is worth wiring into an operator queue; a 155-account
pool produced 23 in 40 days.

## What actually carries the signal

A first pass used only the recent 48-hour window: score level, slope, drop,
flood delta. It did not beat the baseline at all (AP 0.0044 vs 0.0050). That is
the correct result for a near-memoryless process — the last two days look the
same whether or not a jump is coming.

Adding whole-history features helped: how many trust transitions the account has
made since it entered the pool, and its transition rate per hour. What separates
accounts is not how they look right now but how restless they have been. An
account that keeps flapping between `trusted` and `cautious` leaves a healthy
state more often, and eventually one of those exits lands somewhere bad.

That is also the honest limit of the finding: the simulator encodes per-account
fragility as a latent variable, so the model recovering it is a check that the
pipeline works, not independent evidence that real accounts behave this way.

## Running it

```bash
pip install -e .

tgrisk simulate --accounts 800 --days 40 --out samples.parquet
tgrisk build --samples samples.parquet --out dataset.parquet
tgrisk train --dataset dataset.parquet
```

Tests:

```bash
pytest
```

## Licence

MIT.
