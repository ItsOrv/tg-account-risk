"""Turn raw health samples into a supervised early-warning dataset.

One row per account per decision point: features from a lookback window,
label from a disjoint horizon after it. Windows are only emitted while the
account is healthy — asking whether a restricted account is about to be
