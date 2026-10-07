# AGENTS.md — Guidance for AI Coding Agents

> This file is written for **agentic LLMs** (Claude Code, Cursor, Copilot Workspace, Aider, and
> similar autonomous coding assistants) that are asked to *use* this library to build, train, or
> evaluate time-series forecasting models. It is a usage contract, not a development guide. If you
> are modifying the library's own source, read `CLAUDE.md` and `CONTRIBUTING.md` instead.

---

## 1. What this project is

**S-TransformerTS** (`s-transformers-lib`) is a library of **29 state-of-the-art Transformer models
for time-series forecasting**, exposed through a single, sklearn-style unified interface. Every model
— from a vanilla encoder-decoder Transformer to frequency-domain, decomposition-based, channel-
independent, irregular-time, spatio-temporal, and foundation-style architectures — is driven by the
**same four-step workflow**:

```
config object  →  create_model(name, config)  →  model.fit(train_batch, training=...)  →  model.predict(ForecastInput(...))
```

The value proposition for an agent: **you do not need per-model glue code**. Pick a model name,
build its config, and the unified `fit`/`predict` contract is identical across all families. Model-
specific behaviour (decomposition, quantiles, multi-scale outputs, ODE backbones, graph attention)
is hidden behind the same `ForecastInput` / `ForecastOutput` containers.

- **Source / docs:** <https://github.com/ari-dasci/S-TransformerTS>
- **PyPI (once published):** `pip install s-transformers-lib` — <https://pypi.org/project/s-transformers-lib/>
- **License:** MIT

---

## 2. The unified API contract (read this first)

```python
from src import create_model, get_config_class, list_models
from src import ForecastInput, TrainingConfig

# 1. Discover available models (returns canonical lowercase keys).
list_models()  # ['airformer', 'autoformer', ..., 'transformer', 'triformer']

# 2. Build a config object for the chosen model.
ConfigCls = get_config_class("patchtst")
config = ConfigCls(
    seq_len=96, pred_len=96,        # context window / forecast horizon
    enc_in=7, c_out=7,              # number of input / output channels
    d_model=256, n_heads=8, d_ff=512,
)

# 3. Instantiate via the factory (never import model classes by hand unless you must).
model = create_model("patchtst", config)

# 4. Train. The train batch is a plain dict of tensors.
train_batch = {
    "x":      x_train,        # (B, seq_len, C)         past target window
    "y":      y_train,        # (B, pred_len, C)         future target
    "x_mark": x_mark_train,   # (B, seq_len, n_feats)    time features for the input
    "y_mark": y_mark_train,   # (B, label_len+pred_len, n_feats) time features for the decoder
}
model.fit(train_batch, training=TrainingConfig(epochs=10, batch_size=32, device="cuda"))

# 5. Infer. Always pass a ForecastInput; you always get a ForecastOutput.
out = model.predict(ForecastInput(x=x_test, x_mark=x_mark_test, y_mark=y_mark_test))
prediction = out.prediction          # (B, pred_len, C) point forecast — always present
```

### `ForecastInput` fields

| Field | Required | Used by |
|---|---|---|
| `x` | **always** | every model — the past window `(B, seq_len, C)` |
| `x_mark` | common | seq2seq + any model that reads calendar/time features |
| `y` / `y_full` | training | models that need the future target during `fit` |
| `y_mark` | common | seq2seq decoders (time features for the prediction horizon) |
| `static` | special | TFT-style static covariates |
| `t` | special | continuous-time models (`contiformer`, `contiformer_fast`) |
| `x_time`, `x_mask`, `pred_time` | special | irregular-series models (`tpatchgnn`) only |
| `return_quantiles` | optional | probabilistic models (`lag_llama`, `chronos2`) |
| `return_all_scales` | optional | multi-scale models (`scaleformer`) |

### `ForecastOutput` fields

`predict()` **always** returns a `ForecastOutput`. Read `out.prediction` for the point forecast.
Optional fields: `quantiles`, `auxiliary_losses`, `multi_scale_outputs`, `metadata`.

### Hard rules for agents

1. **Use canonical lowercase names** from `list_models()` (e.g. `"itransformer"`, `"nonstationary_transformer"`, `"transformer"` for the vanilla model). Historical CamelCase aliases still work but emit `DeprecationWarning` — do not introduce them in new code.
2. **Never hardcode `.cuda()` / `.to("cuda:0")`.** Pass `device` through `TrainingConfig` and let tensors inherit the model's device. The library is written to be device-agnostic and DataParallel-ready.
3. **`enc_in` / `c_out` must match your data's channel count.** Shape mismatches here are the single most common failure.
4. **`y_mark` length is `label_len + pred_len`, not `pred_len`,** for seq2seq decoder models. Getting this wrong is the second most common failure.
5. **Always read `out.prediction`** rather than assuming a raw tensor return.

---

## 3. Choosing a model for the task

The library ships two curated tables in `README.md` — **Quick Model Selection (Best-Case Scenarios)**
and **Suggested Model Batteries**. Prefer those as the source of truth. Condensed decision guide:

| If the task is… | Start here → then try | Notes |
|---|---|---|
| General long-horizon regular multivariate forecasting | `patchtst` → `itransformer` → `fedformer` → `cats` | PatchTST is the safest default baseline. |
| Many highly-correlated variables | `itransformer` | Inverted tokenization makes cross-variate attention `O(N²)` not `O(L²)`. |
| Distribution shift / non-stationary data | `nonstationary_transformer` → `autoformer` → `scaleformer` | Preserves non-stationary structure normalization would destroy. |
| Strong seasonality + trend | `autoformer` → `fedformer` → `etsformer` | Decomposition-based families. |
| Known future covariates (calendar, promotions) | `tft` → `timexer` → `informer` | TFT also yields variable-importance scores. |
| Probabilistic / calibrated intervals | `lag_llama` → `chronos2` → `tft` | Set `return_quantiles=True` in `ForecastInput`. |
| Interpretability required | `tft` → `etsformer` → `autoformer` | |
| Very long sequences / tight VRAM | `reformer` → `triformer` → `pyraformer` | Sub-quadratic attention. |
| Irregularly sampled / missing timestamps | `tpatchgnn` → `contiformer` | Need `x_time` / `x_mask` / `pred_time` (see §4). |
| Spatio-temporal sensor networks | `airformer` → `spacetimeformer` → `triformer` | Input is `[B, T, N]` over spatial nodes. |
| Gridded Earth / weather data | `earthformer` → `spacetimeformer` | See `earthformer` note in §5. |
| Quick baseline / ablation | `transformer` (vanilla) → `informer` → `patchtst` | |

**Default recommendation when unsure:** start with `patchtst`, add `itransformer` and `fedformer`
as comparators. They cover the majority of regular-MTS cases with sane defaults.

---

## 4. Time features and the `x_mark` / `y_mark` contract

Many models read calendar/time-feature tensors (`x_mark`, `y_mark`). Some models **crash without
them** because they access the batch dict directly. As an agent, follow this rule:

> **If you do not have real time features, always pass zero-filled mark tensors of the correct shape
> rather than omitting them.** Shapes: `x_mark = (B, seq_len, n_feats)`, `y_mark = (B, label_len + pred_len, n_feats)`. A common safe choice is `n_feats = 4` (e.g. month/day/weekday/hour).

Models that **require** marks (will raise `KeyError` in training or `ValueError` in `predict` if
absent): `autoformer`, `informer`, `nonstationary_transformer`, `scaleformer`, `spacetimeformer`,
`tft`, `transformer` (vanilla), `quatformer`, `pyraformer`.

Models that **ignore** marks (encoder-only / channel-independent): `patchtst`, `cats`,
`itransformer`, `airformer`, among others — passing zeros is harmless.

Irregular-time models need a *different* input contract and are **not** drop-in replacements for the
regular-MTS models — do not route regular sampled data through them:

- `tpatchgnn` — requires `x_time`, `x_mask`, `pred_time` with patched 4-D inputs `(B, M, L, N)`.
  This is so specific it cannot run under the standard regular/M4 benchmark protocols; treat it as a
  dedicated irregular-series tool only.
- `contiformer` — continuous-time ODE model; takes an optional timestamps tensor `t` of shape `(B, T)`
  (uniform on [0, 1] when omitted) and uses the integrated ODE solver. It solves one ODE per pair of
  time steps (`T²` solves × 200 RK4 steps), so it is orders of magnitude slower than other models at
  `seq_len=96`; training memory is bounded by `use_gradient_checkpointing=True` (default).
- `contiformer_fast` — S-TransformerTS variant of ContiFormer: same model and parameters, but one ODE
  trajectory per start point (`trajectory_mode='shared'`), ~100× less compute at `seq_len=96`. Prefer
  it over `contiformer` for regular windows.

---

## 5. Per-model considerations an agent must know

These are real, verified behaviours. Account for them before training; they cause silent waste or
crashes otherwise.

### Memory / config overrides (avoid OOM on ≤ 8 GB GPUs)

| Model | Default issue | Recommended override |
|---|---|---|
| `fedformer` | Default is BERT-large scale (`hidden_size=768`, `num_hidden_layers=12`) — **OOMs at batch_size ≥ 4 on 8 GB**. | `hidden_size=256, num_hidden_layers=4, num_attention_heads=4, intermediate_size=512` |
| `patchtst` | Default `d_model=768`, `d_ff=3072` — tight above batch_size 8. | `d_model=256, n_heads=8, d_ff=512` |
| `earthformer` | Default `data_mode='auto'` can fall into 3D grid mode. | For 1D series set `data_mode='1d'` explicitly. |

For any large model on limited VRAM, enable mixed precision / gradient checkpointing through the
config when available before reducing batch size.

### Speed / inference behaviour

- **`lag_llama`** does **autoregressive** inference: `pred_len` sequential forward passes. At
  `pred_len=96` it is ~96× slower than parallel-decoding models. Budget time accordingly and prefer
  it only when its lag-conditioned probabilistic forecasts are the goal. Its `eval_step` returns
  `(float, Tensor)` (not `(float, dict)`) — do not assume a dict if you read `eval_step()` output.
- **`chronos2`** uses fast **parallel** decoding (not autoregressive), so it is cheap at inference.
  Note it currently trains from scratch — see *Foundation-style models* below.

### Shape & divisibility constraints (cause init/runtime errors)

Several models impose hard constraints between `seq_len`, `pred_len`, patch sizes, and head counts.
Violating them raises at construction or first forward — pick compatible values up front. Full detail
per model is in `docs/model_notes.md`; the agent-critical ones:

| Model | Constraint |
|---|---|
| `patchtst`, `pathformer`, `multipatchformer`, `triformer` | Patch sizes must divide `seq_len`. `triformer` cascades: `seq_len` must stay divisible through each `patch_size` in turn (e.g. 96 → 48 → 12 → 4). |
| `pathformer` | `d_model` must be even; default `d_model=16` is intentionally tiny — raise it for real capacity. |
| `multipatchformer` | `pred_len >= n_sar_steps` (default 8); `d_model` divisible by the number of scales (4); `seq_len >= max(patch_sizes)`. |
| `scaleformer` | `seq_len`, `pred_len`, `label_len` divisible by the coarsest scale; `enc_in == dec_in == c_out` when `len(scales) > 1`. |
| `crossformer` | `seg_len` must divide the sequence. |
| `pyraformer` | `seq_len` must be compatible with the pyramidal structure (divisible by the `window_size` products). |
| `etsformer` | `e_layers` must equal `d_layers`. |
| `triformer` | `hidden_size` must be divisible by `num_attention_heads`. |

### Extra runtime dependencies

Most models run on the core stack (`torch`, `einops`, `numpy`, `pandas`). A few need more:

- `contiformer` — `torchdiffeq` (ODE integration) + a `t` timestamps tensor.
- `etsformer` — `scipy` (`next_fast_len` for FFT).
- `reformer` — `reformer-pytorch`, `axial-positional-embedding`, `local-attention` (declared in the package dependencies).

If an import fails, install the missing extra under the active environment before retrying.

### Foundation-style models (`lag_llama`, `chronos2`)

These are foundation-model-style architectures (decoder-only causal lag modeling / universal patch-
token forecasting) whose practical value is highest when **initialized from pretrained weights**.
**This library currently ships *inspired* reimplementations, not the official checkpoints**, so they
**train from scratch** and will not deliver zero-shot accuracy out of the box. Implications for an
agent:

- Do not expect the published zero-shot numbers from the original Chronos-2 / Lag-Llama papers — you
  are training a same-architecture model on your own data.
- If a future release adds pretrained-checkpoint loading, prefer initializing from those weights and
  treat these models as zero-/few-shot forecasters (much lower training cost, strong cold-start).
  Re-check this section against the library version you are using.

### Probabilistic-loss flags

- For `lag_llama` and `chronos2`, `use_pinball_loss=True` **silently overrides** the loss function.
  For point-forecast benchmarking set `use_pinball_loss=False`; enable it only when you explicitly
  want quantile/pinball training, and then read `out.quantiles` with `return_quantiles=True`.

### Output shape / tuple peculiarities (handled by the API, but be aware)

- `quatformer.forward()` returns `(output, reg_loss)`; `basisformer.forward(is_training=True)`
  returns a 3-tuple. **`predict()` normalizes these for you** — always go through `predict()` and
  never call `forward(...)` directly from evaluation code.
- `airformer` exposes a `kl_weight` training knob that the base `fit()` loop does not use; it trains
  as a deterministic model regardless. Do not assume stochastic/variational behaviour.

### Excluded by design

- **`tpatchgnn`** appears in `list_models()` but is for *irregular* series only (`x_time`, `x_mask`,
  `pred_time`). It is **not** valid for standard regular-MTS forecasting and is excluded from the
  regular benchmark. Use it only for an explicit irregular-series task.

---

## 6. Sound evaluation practices (when an agent runs experiments)

If you are asked to compare or rank models, follow these to keep results valid and publication-grade:

1. **Split temporally before windowing.** The scaler and window indices must never see future data.
2. **Inverse-scale predictions before computing metrics.** MAE / RMSE / sMAPE / MASE must be in the
   original series scale, not the normalized scale.
3. **No k-fold on time series.** Use a fixed temporal split and repeat over multiple seeds
   (e.g. 42, 123, 2026); report mean ± std.
4. **Average metrics across seeds, not across datasets with different scales.** For cross-dataset
   comparison use rank-based aggregation or per-dataset normalization.
5. **Keep the comparison fair:** identical `seq_len` / `pred_len` / split / preprocessing across
   models; only the model and its architecture-specific config differ.

---

## 7. Quick troubleshooting map

| Symptom | Likely cause | Fix |
|---|---|---|
| `KeyError: 'x_mark'` / `'y_mark'` during `fit` | Model requires marks (§4) | Pass zero mark tensors of correct shape |
| `ValueError` about `x_mark_enc` in `predict` | Seq2seq model needs marks at inference | Provide `x_mark` (and `y_mark`) in `ForecastInput` |
| CUDA OOM at low batch size | Oversized default config (§5) | Apply the recommended overrides |
| Shape mismatch in encoder/decoder | `enc_in`/`c_out`/`y_mark` length wrong | Match channels; `y_mark` length = `label_len + pred_len` |
| Error at construction / first forward (assertion or reshape) | Divisibility constraint violated (§5) | Pick `seq_len`/`pred_len`/`patch_size`/head counts that satisfy the model's constraints |
| Missing-module / `ImportError` | Model needs an extra dependency (§5) | Install the extra (`torchdiffeq`, `scipy`, …) in the active env |
| Inference unexpectedly slow | Autoregressive model (`lag_llama`) | Expected — choose a parallel-decoding model if speed matters |
| `DeprecationWarning` on model name | Used a CamelCase alias | Switch to the canonical lowercase key from `list_models()` |

---

## 8. References for deeper detail

- `README.md` — model table, best-case scenarios, suggested batteries, install, quick example.
- `docs/model_notes.md` — per-model papers, reference repositories, and technical peculiarities.
- `docs/glossary.md` — terminology and abbreviations.
- `examples/` — runnable per-model demo notebooks.

When in doubt, prefer the canonical API (`create_model` + `ForecastInput`/`ForecastOutput`) over
touching any model's internals. The whole point of this library is that the unified contract is the
stable surface — build on it.
