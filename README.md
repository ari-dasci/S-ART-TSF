# S-TransformerTS

A library of Transformer models for time series forecasting.

## Overview

- 29 Transformer models implemented for time series forecasting.
- Unified training/evaluation/inference interface across model families.
- Detailed model-level API contracts, usage notes, and test status.

## Quick Navigation

- [Implemented Models](#implemented-models)
- [Quick Model Selection (Best-Case Scenarios)](#quick-model-selection-best-case-scenarios)
- [Input/Output Format by Model](#inputoutput-format-by-model)
- [Terminology Glossary](docs/glossary.md)
- [Model-Specific Notes and Peculiarities](#model-specific-notes-and-peculiarities)
- [Extended Model Notes Document](docs/model_notes.md)
- [Installation](#installation)
- [Tests](#tests)
- [Quick Example](#quick-example)

## Implemented Models

| Model | Tests | Status |
|-------|-------|--------|
| AirFormer | 70/70 | ✅ OK |
| Autoformer | 29/29 | ✅ OK |
| BasisFormer | 19/19 | ✅ OK |
| CARD | 52/52 | ✅ OK |
| CATS | 20/20 | ✅ OK |
| Chronos-2 | 20/20 | ✅ OK |
| ContiFormer | 63/63 | ✅ OK |
| Crossformer | 63/63 | ✅ OK |
| DeformableTST | 24/24 | ✅ OK |
| Earthformer | 100/100 | ✅ OK |
| ETSformer | 62/62 | ✅ OK |
| FEDformer | 38/38 | ✅ OK |
| Informer | 25/25 | ✅ OK |
| iTransformer | 52/52 | ✅ OK |
| Lag-Llama | 16/16 | ✅ OK |
| MultiPatchFormer | 54/54 | ✅ OK |
| Non-stationary Transformer | 49/49 | ✅ OK |
| PatchTST | 45/45 | ✅ OK |
| Pathformer | 48/48 | ✅ OK |
| Pyraformer | 48/48 | ✅ OK |
| Quatformer | 23/23 | ✅ OK |
| Reformer | 58/58 | ✅ OK |
| Scaleformer | 68/68 | ✅ OK |
| Spacetimeformer | 84/84 | ✅ OK |
| t-PatchGNN | 68/68 | ✅ OK |
| TFT (Temporal Fusion Transformer) | 58/58 | ✅ OK |
| TimeXer | 61/61 | ✅ OK |
| Triformer | 45/45 | ✅ OK |
| Vanilla Transformer | 47/47 | ✅ OK |

**Total: 1409+ tests passed.**

**Total models implemented: 29.**

Testing and contribution standards are documented in [CONTRIBUTING.md](CONTRIBUTING.md).

## Quick Model Selection (Best-Case Scenarios)

Use the table below to match your data type and forecasting goal to the right model. The **Data type** column indicates the kind of input each model is designed for; the **Best-case scenario** describes when it excels over alternatives.

| Model | Data type | Best-case scenario |
|-------|-----------|--------------------|
| AirFormer | Spatio-temporal | Fixed sensor/station networks (air quality, traffic) with strong inter-node spatial correlations. |
| Autoformer | Regular MTS | Long-horizon forecasting with pronounced seasonal cycles and trend; benefits from autocorrelation-based decomposition. |
| BasisFormer | Regular MTS | Forecasting where a learnable basis dictionary and bidirectional cross-attention optimally combine temporal patterns across channels. |
| CARD | Regular MTS | Multivariate series where both per-channel and cross-channel temporal dependencies need dual-path modeling simultaneously. |
| CATS | Regular MTS | Channel-independent patched forecasting with cross-attention between learnable dummy queries and input patches; query-adaptive masking for regularization. |
| Chronos-2 | Universal MTS | Zero-shot style forecasting with Chronos-2-inspired patch tokens, quantile head, and group attention for sharing information across related series/variates. |
| ContiFormer | Irregular MTS | Scientific or clinical data with non-uniform observation times where a continuous-time ODE backbone is justified. |
| Crossformer | Regular MTS | High-dimensional multivariate datasets where inter-variable dependencies are time-varying (DSW cross-dimension attention). |
| DeformableTST | Regular MTS | Variable-length inputs or heterogeneous temporal patterns; deformable attention learns sparse sampling offsets without fixed patching. |
| Earthformer | Regular MTS / ST Grid | Gridded Earth-science forecasting `[B,T,H,W,C]` (precipitation, radar); also handles standard 1D series via window attention. |
| ETSformer | Regular MTS | Forecasting requiring explicit ETS-style decomposition (level, growth, season) with built-in data augmentation. |
| FEDformer | Regular MTS | Long periodic sequences where frequency-domain sparse attention reduces memory while preserving spectral structure. |
| Informer | Regular MTS | Long-input encoder-decoder forecasting (seq_len ≥ 720) under moderate memory budget via ProbSparse attention. |
| iTransformer | Regular MTS | Large number of highly correlated variables; inverted tokenization makes cross-variate attention O(N²) instead of O(L²). |
| Lag-Llama | Universal MTS | Probabilistic lag-conditioned forecasting with decoder-only causal modeling; strong when lag structure and uncertainty quantification matter. |
| MultiPatchFormer | Regular MTS | Multi-scale multivariate patterns with semi-autoregressive decoding; suits mid-scale datasets without time marks. |
| Non-stationary Transformer | Regular MTS | Financial, economic, or sensor data with distribution drift where standard normalisation destroys non-stationary structure. |
| PatchTST | Regular MTS | Versatile long-horizon multivariate baseline; channel-independent patch tokenization with optional RevIN and decomposition. |
| Pathformer | Regular MTS | Heterogeneous temporal scales with input-dependent regime changes; sparse MoE routing adapts patch resolution per sample. |
| Pyraformer | Regular MTS | Very long context windows (> 720 timesteps) with hierarchical temporal structure; O(L log L) pyramidal attention. |
| Quatformer | Regular MTS | Complex periodic series; quaternion rotation attention learns frequency/phase parameters to capture multi-periodic patterns explicitly. |
| Reformer | Regular MTS | Long sequences under tight VRAM; LSH-based attention halves both memory and compute versus full attention. |
| Scaleformer | Regular MTS | Coarse-to-fine iterative multi-scale refinement; useful when forecast quality benefits from shared multi-resolution passes. |
| Spacetimeformer | Regular MTS | Joint space-time modeling where rich (variable × timestep) interactions are needed and quadratic cost is acceptable. |
| t-PatchGNN | Irregular MTS | Multivariate irregular data with partial/asynchronous observations, structural missingness, or non-uniform sampling rates. |
| TFT (Temporal Fusion Transformer) | Regular MTS | Business/demand forecasting with known future covariates (promotions, calendar) and need for variable importance scores. |
| TimeXer | Regular MTS | Target series driven by exogenous covariates; endogenous patch tokens + exogenous variate tokens via dedicated cross-attention. |
| Triformer | Regular MTS | Very long multivariate sequences under strict VRAM budgets; O(L) complexity with factorized variable-specific attention. |
| Vanilla Transformer | Regular MTS | Clean encoder-decoder seq2seq baselines, ablation studies, or educational setups with full O(L²) attention and no inductive bias. |

> **Data type legend:** *Regular MTS* — regularly sampled multivariate time series; *Universal MTS* — univariate/multivariate/covariate-informed tasks handled in one architecture; *Irregular MTS* — non-uniform timestamps or partial observations; *Spatio-temporal* — graph/node-based spatial structure with temporal dynamics; *ST Grid* — 2-D spatial grids [H×W] with temporal dimension.

### Suggested Model Batteries

Select a battery matching your problem type. Models are listed from recommended starting point to exploratory alternatives.

| Problem type | Recommended battery |
|---|---|
| **Long-horizon regular MTS (general)** | PatchTST → iTransformer → FEDformer → CATS |
| **Non-stationary / distribution-shift data** | Non-stationary Transformer → Autoformer → Scaleformer → Quatformer |
| **Exogenous / known-future covariates** | Chronos-2 → TimeXer → TFT → Informer |
| **Probabilistic forecasts with calibrated intervals** | Lag-Llama → Chronos-2 → TFT |
| **Interpretability required** | TFT → ETSformer → Autoformer |
| **Irregularly sampled / missing data** | t-PatchGNN → ContiFormer |
| **Spatio-temporal sensor networks** | AirFormer → Spacetimeformer → Triformer |
| **Gridded Earth / weather data** | Earthformer → Spacetimeformer → FEDformer |
| **Multi-scale / hierarchical patterns** | MultiPatchFormer → Pathformer → Scaleformer → DeformableTST |
| **Very long sequences / VRAM-constrained** | Reformer → Triformer → Pyraformer |
| **Quick benchmarking / ablation baseline** | Vanilla Transformer → Informer → PatchTST → BasisFormer |

## Input/Output Format by Model

All models follow the `BaseTransformerModel` interface and are trained/evaluated with `train_step(batch, optimizer, loss_fn)` and `eval_step(batch, loss_fn)`.

### Unified API (Recommended)

To keep usage consistent across heterogeneous architectures, prefer this contract:

1. Training: `model.train_step(batch, optimizer, loss_fn, device=...)`
2. Evaluation: `model.eval_step(batch, loss_fn, device=...)`
3. Inference: `model.predict(batch, device=...)`

`predict(batch)` is the unified entry point that adapts common batch formats to each model family (encoder-only, seq2seq, and irregular-time-series variants).

### Encoder-Decoder Models (Seq2Seq)

These models receive encoder and decoder input (with `label_len` as overlap):

| Model | forward() | Batch (train/eval) |
|-------|-----------|-------------------|
| **Autoformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **BasisFormer** | `forward(x_enc, x_mark_enc)` | `{'x': ..., 'x_mark': ..., 'y': ...}` |
| **FEDformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Informer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Non-stationary Transformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Pyraformer** | `forward(x_enc, x_mark, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Quatformer** | `forward(x_enc, x_mark_enc, x_dec?, x_mark_dec?)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Scaleformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Spacetimeformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **TFT** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec, static=...)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |
| **Vanilla Transformer** | `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` | `{'x': ..., 'x_mark': ..., 'y': ..., 'y_full': ..., 'y_mark': ...}` |

> **Note:** For these models, `y_full` is the concatenation of `[last label_len steps of x, zeros(pred_len)]` used as decoder input. `x_mark` and `y_mark` are timestamps/temporal features.

### Encoder-Only Models

These models only need the input sequence and produce the forecast directly:

| Model | forward() | Batch (train/eval) |
|-------|-----------|-------------------|
| **AirFormer** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |
| **CARD** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |
| **CATS** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **Chronos-2** | `forward(x_enc, x_mark_enc?, x_future_covariates?, group_ids?, return_quantiles?)` | `{'x': [B, T, C], 'y': [B, pred_len, C], 'x_mark': optional, 'future_covariates': optional}` |
| **ContiFormer** | `forward(x_enc, t)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **Crossformer** | `forward(x_enc)` | `{'x': [B, T, D], 'y': [B, pred_len, D]}` |
| **DeformableTST** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **Earthformer** | `forward(x)` | `{'x': ..., 'y': ...}` (see notes) |
| **ETSformer** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **iTransformer** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |
| **MultiPatchFormer** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **PatchTST** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **Pathformer** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |
| **Reformer** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **TimeXer** | `forward(x_enc, x_mark_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, C], 'x_mark': [B, T, d_mark]}` |
| **Triformer** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |

### Decoder-Only Models (Autoregressive)

These models use causal decoder-only generation and do not require explicit decoder inputs in the batch API:

| Model | forward() | Batch (train/eval) |
|-------|-----------|-------------------|
| **Lag-Llama** | `forward(x_enc, return_quantiles?)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |

### Models for Irregular Time Series

Models that handle non-uniform observations with timestamps and masks:

| Model | forward() | Batch (train/eval) |
|-------|-----------|-------------------|
| **t-PatchGNN** | `forward(x, x_time, x_mask, pred_time)` | `{'x': [B, M, L, N], 'x_time': [B, M, L, N], 'x_mask': [B, M, L, N], 'pred_time': [B, pred_len], 'y': [B, pred_len, N]}` |

## Model-Specific Notes and Peculiarities

Extended model notes are available in [docs/model_notes.md](docs/model_notes.md).

## Installation

```bash
# Clone repository
git clone https://github.com/ari-dasci/S-TransformerTS.git
cd S-TransformerTS

# Create conda environment
conda create -n S-TransformerTS python=3.11
conda activate S-TransformerTS

# Install dependencies
pip install -r requirements.txt
```

## Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run tests for specific model
python -m pytest tests/test_informer.py -v
```

## Quick Example

```python
from src.models.informer import Informer, InformerConfig

config = InformerConfig(
    seq_len=96,
    label_len=48,
    pred_len=24,
    enc_in=7,
    dec_in=7,
    c_out=7,
)
model = Informer(config)
print(model)
```

See the `examples/` folder for detailed notebooks with examples of each model.
