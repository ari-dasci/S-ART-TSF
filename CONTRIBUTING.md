# Contributing to S-TransformerTS

This repository welcomes model contributions focused on correctness, reproducibility, and maintainability.

## Minimum Testing Standard Per Model

Every model contribution must satisfy the following minimum baseline.

### 1) Config and initialization

- A default config can instantiate the model.
- A representative custom config can instantiate the model.
- Invalid config values raise clear errors.

### 2) Forward contract and shape safety

- At least one successful forward pass.
- Exact output-shape assertions for the point forecast.
- Batch-size variation (at least one small and one larger batch).

### 3) Training and evaluation API

- `train_step(batch, optimizer, loss_fn, ...)` returns a valid scalar loss.
- `eval_step(batch, loss_fn, ...)` returns valid loss plus metrics/predictions according to the model API.

### 4) Robustness guard

- At least one robustness check per model:
  - numerical stability (`NaN`/`Inf` checks), or
  - invalid-input/invalid-config error-path check.

### 5) Family-specific coverage

- Encoder-decoder models: decoder overlap/time-mark contracts tested.
- Encoder-only models: direct forecasting path tested without decoder inputs.
- Continuous-time models: observation-time (`t`) contract tested.
- Probabilistic models: quantile path and quantile output-shape tests.

### Practical target size

- Suggested minimum: 12 to 20 focused tests per model.
- Complex models can exceed this when each test covers distinct behavior.
- Avoid repetitive shape-only permutations that do not add failure signal.

## Enforcement

The test suite includes an automated check in `tests/test_minimum_testing_standard.py` that validates baseline coverage patterns for every registered model.
