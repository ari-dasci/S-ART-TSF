# Benchmark & Results

The library is validated by an independent benchmark that runs the models under a fixed
protocol and ranks them with the standard statistical machinery (Friedman and Nemenyi tests,
critical difference diagram). Its complete results, per dataset, horizon and seed, are on the
[complete results page](full_results.md), with one file per scenario to download. The benchmark
code, including the data preparation and the exact splits, is available from the authors on
request.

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

The [Datasets](datasets.md) page gives the source, size, period, split and horizons of every
dataset, including those of the article's agentic case study.

The tables and figures of the accompanying article are generated from the benchmark's persisted
results by its reporting module.

## Results inside the library

The ranking and the measured cost of every model ship with the library in
`s_transformers_lib/runtime_evidence.json`, exported from the benchmark's persisted results.
`recommend_models` orders its candidates by it (the short-horizon ranking for horizons up to 48
steps, the long-horizon one beyond), each model card carries its own result, and
`st.load_benchmark_evidence()` returns the whole file. The full tables are on the
[ranking page](ranking.md).
