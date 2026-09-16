"""Model and splits.

Two splits, because they answer different questions:

- `time`: train on the past, score the future. This is how the model would run
  in production, and it is the number to quote.
- `account`: hold out whole accounts. Catches a model that has memorised which
  account is fragile rather than learning what degradation looks like.
