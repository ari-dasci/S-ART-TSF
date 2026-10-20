# Benchmark & Results

The library is validated by an independent benchmark,
[`transformer-ts-ranking`](https://github.com/JJavier98/transformer-ts-ranking), that runs the
models under a fixed protocol and ranks them with the standard statistical machinery (Friedman
and Nemenyi tests, critical difference diagram). The benchmark repository holds the protocol,
the preparation scripts and the complete leaderboards, so that any result can be regenerated
from a single checkout.

## Protocol (summary)

- **Long-horizon forecasting:** ETT (four variants), exchange rate, illness and weather in the
  main ranking, electricity and traffic in a supplementary table; four horizons each.
- **Short-horizon forecasting (M4):** six frequency slices, ranked by OWA.
- **Splitting and scaling:** the chronological split is made before windowing and the scaler is
  fitted on the training span only; metrics are computed in the original scale.
- **Seeds and precision:** three seeds for trainable models, one run for the deterministic
  zero-shot models; single precision on every node.
- **Ranking:** per-task ranks averaged across datasets; incomplete models are reported
  separately, never silently dropped.

The tables and figures of the accompanying article are generated from the benchmark's persisted
results by its reporting module.
