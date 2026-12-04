# ART-TSF

[![PyPI](https://img.shields.io/pypi/v/art-tsf)](https://pypi.org/project/art-tsf/)
[![Python](https://img.shields.io/pypi/pyversions/art-tsf)](https://pypi.org/project/art-tsf/)
[![License](https://img.shields.io/pypi/l/art-tsf)](https://github.com/ari-dasci/S-ART-TSF/blob/main/LICENSE)
[![Documentation](https://img.shields.io/readthedocs/art-tsf)](https://art-tsf.readthedocs.io)
[![GitHub release](https://img.shields.io/github/v/release/ari-dasci/S-ART-TSF)](https://github.com/ari-dasci/S-ART-TSF/releases)
[![Downloads](https://img.shields.io/pypi/dm/art-tsf)](https://pypi.org/project/art-tsf/)

**ART-TSF** (Agent-Ready Transformers for Time Series Forecasting) is a library of Transformer models
for time series forecasting, usable directly from Python or by an AI agent through its MCP server.
Documentation: <https://art-tsf.readthedocs.io>.

## Overview

- 31 models for time series forecasting: 26 task-specific Transformers trained from scratch + 5 pretrained foundation models (Chronos-2, Chronos-Bolt, Lag-Llama, TimesFM, Toto 2.0).
- Unified training/evaluation/inference interface across all model families — pretrained models expose the same `fit → predict` API; `fit()` is simply a no-op.
- Detailed model-level API contracts, usage notes, and test status.

## Quick Navigation

- [Implemented Models](#implemented-models)
- [Foundation Models (Zero-Shot, Pretrained)](#foundation-models-zero-shot-pretrained)
- [Quick Model Selection (Best-Case Scenarios)](#quick-model-selection-best-case-scenarios)
- [Input/Output Format by Model](#inputoutput-format-by-model)
- [Terminology Glossary](https://github.com/ari-dasci/S-ART-TSF/blob/main/docs/glossary.md)
- [Model-Specific Notes and Peculiarities](#model-specific-notes-and-peculiarities)
- [Extended Model Notes Document](https://github.com/ari-dasci/S-ART-TSF/blob/main/docs/model_notes.md)
- [Using the Library with an AI Agent](#using-the-library-with-an-ai-agent)
- [Installation](#installation)
- [Tests](#tests)
- [Quick Example](#quick-example)
- [Datasets](#datasets)

## Implemented Models

| Model | Tests | Status |
|-------|-------|--------|
| AirFormer | 75/75 | ✅ OK |
| Autoformer | 29/29 | ✅ OK |
| BasisFormer | 19/19 | ✅ OK |
| CARD | 52/52 | ✅ OK |
| CATS | 20/20 | ✅ OK |
| **Chronos-2** *(pretrained)* | 14/14 | ✅ OK |
| **Chronos-Bolt** *(pretrained)* | 15/15 | ✅ OK |
| ContiFormer-fast *(ART-TSF implementation of ContiFormer)* | 84/84 (65 on the ContiFormer base code) | ✅ OK |
| Crossformer | 65/65 | ✅ OK |
| DeformableTST | 24/24 | ✅ OK |
| Earthformer | 100/100 | ✅ OK |
| ETSformer | 70/70 | ✅ OK |
| FEDformer | 38/38 | ✅ OK |
| Informer | 25/25 | ✅ OK |
| iTransformer | 60/60 | ✅ OK |
| **Lag-Llama** *(pretrained)* | 18/18 | ✅ OK (forecasts equal to the official implementation's) |
| MultiPatchFormer | 61/61 | ✅ OK |
| Non-stationary Transformer | 56/56 | ✅ OK |
| PatchTST | 46/46 | ✅ OK |
| Pathformer | 48/48 | ✅ OK |
| Pyraformer | 48/48 | ✅ OK |
| Quatformer | 23/23 | ✅ OK |
| Reformer | 58/58 | ✅ OK |
| Scaleformer | 68/68 | ✅ OK |
| Spacetimeformer | 89/89 | ✅ OK |
| TFT (Temporal Fusion Transformer) | 58/58 | ✅ OK |
| **TimesFM** *(pretrained)* | 21/21 | ✅ OK |
| TimeXer | 61/61 | ✅ OK |
| **Toto 2.0** *(pretrained)* | 8/8 | ✅ OK |
| Triformer | 45/45 | ✅ OK |
| Vanilla Transformer | 47/47 | ✅ OK |

**Total: 2000+ tests passed** (full suite, including the agentic layer).

**Total models: 31** (26 trained from scratch + 5 pretrained foundation models).

> The pretrained wrappers' unit tests use stub pipelines (no download); real-weight inference is tested when the weights are cached. `fit()` is a no-op for them.

Testing and contribution standards are documented in [CONTRIBUTING.md](https://github.com/ari-dasci/S-ART-TSF/blob/main/CONTRIBUTING.md).

## Foundation Models (Zero-Shot, Pretrained)

Five official pretrained foundation models are included as baselines. They follow **exactly the same API** as the task-specific models: `fit()` → `predict()`. The only difference is that `fit()` is a no-op — no gradient update ever happens. Weights are downloaded automatically from HuggingFace on the first `predict()` call; no API key is required.

| Model | Registry key | Source | Size | Notes |
|-------|-------------|--------|------|-------|
| **Chronos-2** | `chronos2` | `amazon/chronos-2` | ~120 M params | Successor of Chronos-Bolt (Amazon, 2025). Encoder-only with group attention: by default the channels of each window are forecast **jointly** (multivariate); `multivariate=False` forecasts each channel independently. Parallel decoding; median of the quantile head used as point forecast. |
| **Chronos-Bolt** | `chronos_bolt` | `amazon/chronos-bolt-small` | ~48 M params | Predecessor of Chronos-2 (Amazon, 2024). Parallel (direct multi-step) decoding. Multi-channel via per-channel univariate inference. Other sizes: `tiny` ~9 M, `mini` ~21 M, `base` ~205 M. |
| **Lag-Llama** | `lag_llama` | `time-series-foundation-models/Lag-Llama` | ~2.5 M params | Autoregressive decoding (~pred_len× slower). Intrinsically univariate. Reproduces the official implementation (validated against it); pass calendar features as `x_mark` / `y_mark` built with `lag_llama_time_features(dates)`. Greedy decoding (default, deterministic) or `decoding="sample"` (median of `num_samples` sample paths). |
| **TimesFM** | `timesfm` | `google/timesfm-3.0-pytorch` | ~0.3 B params | Decoder-only (Google Research; 3.0 released 2026). By default the channels of each window are forecast **jointly** (attention across variates); `multivariate=False` forecasts each channel independently. Median of the 9 quantiles used as point forecast. **Weights under the TimesFM Non-Commercial License v1.0** (non-commercial, non-production use); `model_id="google/timesfm-2.5-200m-pytorch"` gives TimesFM 2.5 (univariate, Apache-2.0). Install from GitHub, see [TimesFM installation](#timesfm-installation). |
| **Toto 2.0** *(pretrained)* | `toto2` | `Datadog/Toto-2.0-22m` | ~22 M params | Natively multivariate (joint time/variate attention); quantile head (0.5 used). **Requires Python 3.12+**, which every other model supports too — see [One environment for every model](#one-environment-for-every-model) below. |

### TimesFM installation

TimesFM 3.0 is part of Google's `timesfm` package on GitHub but not of its PyPI release, so it is installed from the repository (in the library's own environment; Python 3.11+):

```bash
pip install "timesfm[torch] @ git+https://github.com/google-research/timesfm"
```

TimesFM 2.5 alone only needs `pip install "timesfm[torch]"`. Before using TimesFM 3.0, read the licence of its weights (TimesFM Non-Commercial License v1.0, linked from `google/timesfm-3.0-pytorch` on HuggingFace).

### One environment for every model

All 31 models run in a single Python 3.12 environment. Toto 2.0 (`toto2`) is the reason for the version: its upstream package (`toto-2`, distributed as `toto-models` on PyPI) **requires Python ≥3.12**, and the `pretrained` extra installs it only there. On Python 3.11 the library and the other 30 models work as usual, and calling `toto2` raises a clear `ImportError` that names the package and the Python requirement.

Also note: `pip install toto-ts` is **Toto 1.0** — not this model. Toto 2.0 is `pip install toto-models` (an umbrella package that pulls in `toto-2`, whose importable module is `toto2`).

The recipe below (verified with the full test suite, Toto 2.0 and TimesFM 3.0 included) uses [`uv`](https://docs.astral.sh/uv/):

```bash
# 1. A Python 3.12 environment (uv downloads the interpreter if needed).
uv venv .venv --python 3.12

# 2. The library with its pretrained runtime (toto-models included on 3.12), the MCP server and the tests.
#    pyproject.toml points uv at the CUDA 12.6 build of torch.
uv pip install --python .venv/bin/python -e ".[pretrained,agent,test]"

# 3. TimesFM 3.0, from GitHub (see TimesFM installation above).
uv pip install --python .venv/bin/python "timesfm[torch] @ git+https://github.com/google-research/timesfm"
```

`scripts/setup_env.sh` runs these steps. Then use Toto 2.0 like any other model:

```python
from art_tsf.models import create_model, get_config_class
from art_tsf.interfaces import ForecastInput
import torch

cfg = get_config_class("toto2")(seq_len=512, pred_len=96, enc_in=7, c_out=7, model_id="Datadog/Toto-2.0-4m")
model = create_model("toto2", config=cfg)
out = model.predict(ForecastInput(x=torch.randn(2, 512, 7)))
print(out.prediction.shape)  # (2, 96, 7)
```

### Usage — identical to any other model

```python
from art_tsf.models import create_model
from art_tsf.interfaces import ForecastInput, TrainingConfig
import torch

# Works for both foundation models and task-specific models.
model = create_model("chronos_bolt", {"pred_len": 96, "seq_len": 512})

# fit() is a no-op for pretrained models — safe to call, does nothing.
model.fit(train_loader, training=TrainingConfig(epochs=1, device="cuda"))

output = model.predict(ForecastInput(x=x_tensor), device="cuda")
pred = output.prediction  # shape (B, pred_len, C)
```

### Weight caching

Weights are stored in `~/.cache/huggingface/hub/` by default. To redirect the cache (e.g. on a shared cluster filesystem):

```bash
export HF_HOME=/path/to/shared/.hf_cache
```

Set this variable before running any script that calls `predict()` on a pretrained model. The weights are downloaded only once per machine.

### Scaling contract

Foundation models operate on **original-value** data internally (they were pre-trained on real-world scales). When used inside the benchmark pipeline, the engine injects the dataset scaler via a `_benchmark_scaler` attribute, and the model handles the inverse/forward transform automatically. If you use these models standalone without a pre-fitted scaler, pass data in its natural (unscaled) range.

## Quick Model Selection (Best-Case Scenarios)

Use the table below to match your data type and forecasting goal to the right model. The **Data type** column indicates the kind of input each model is designed for; the **Best-case scenario** describes when it excels over alternatives.

| Model | Data type | Best-case scenario |
|-------|-----------|--------------------|
| AirFormer | Spatio-temporal | Fixed sensor/station networks (air quality, traffic) with strong inter-node spatial correlations. |
| Autoformer | Regular MTS | Long-horizon forecasting with pronounced seasonal cycles and trend; benefits from autocorrelation-based decomposition. |
| BasisFormer | Regular MTS | Forecasting where a learnable basis dictionary and bidirectional cross-attention optimally combine temporal patterns across channels. |
| CARD | Regular MTS | Multivariate series where both per-channel and cross-channel temporal dependencies need dual-path modeling simultaneously. |
| CATS | Regular MTS | Channel-independent patched forecasting with cross-attention between learnable dummy queries and input patches; query-adaptive masking for regularization. |
| **Chronos-2** *(pretrained)* | Universal MTS | **Zero-shot foundation model** — the official Amazon Chronos-2 checkpoint (120 M). Joint multivariate forecasting across the channels of a window; supports covariates upstream. Offered only with its pretrained weights (`chronos2_pretrained` is an alias). |
| **Chronos-Bolt** *(pretrained)* | Universal MTS | **Zero-shot baseline** — no training required. Official Amazon pretrained model; strong univariate point forecast out of the box with parallel decoding. |
| ContiFormer-fast *(ART-TSF implementation of ContiFormer)* | Regular / irregular MTS | Scientific or clinical data with non-uniform observation times where a continuous-time ODE backbone is justified. ContiFormer's continuous-time model with one ODE trajectory per start point instead of one solve per pair of time steps (~100× less compute at `seq_len=96`); same parameters, outputs equal up to ODE discretisation error. It replaces the published implementation, too slow to train at usual window lengths, which the library does not expose (`contiformer` resolves to `contiformer_fast`). |
| Crossformer | Regular MTS | High-dimensional multivariate datasets where inter-variable dependencies are time-varying (DSW cross-dimension attention). |
| DeformableTST | Regular MTS | Variable-length inputs or heterogeneous temporal patterns; deformable attention learns sparse sampling offsets without fixed patching. |
| Earthformer | Regular MTS / ST Grid | Gridded Earth-science forecasting `[B,T,H,W,C]` (precipitation, radar); also handles standard 1D series via window attention. |
| ETSformer | Regular MTS | Forecasting requiring explicit ETS-style decomposition (level, growth, season) with built-in data augmentation. |
| FEDformer | Regular MTS | Long periodic sequences where frequency-domain sparse attention reduces memory while preserving spectral structure. |
| Informer | Regular MTS | Long-input encoder-decoder forecasting (seq_len ≥ 720) under moderate memory budget via ProbSparse attention. |
| iTransformer | Regular MTS | Large number of highly correlated variables; inverted tokenization makes cross-variate attention O(N²) instead of O(L²). |
| **Lag-Llama** *(pretrained)* | Univariate | **Zero-shot baseline** — no training required. Official pretrained weights; autoregressive decoding, best for short-horizon univariate series. Slow at long horizons (pred_len sequential passes). |
| MultiPatchFormer | Regular MTS | Multi-scale multivariate patterns with semi-autoregressive decoding; suits mid-scale datasets without time marks. |
| Non-stationary Transformer | Regular MTS | Financial, economic, or sensor data with distribution drift where standard normalisation destroys non-stationary structure. |
| PatchTST | Regular MTS | Versatile long-horizon multivariate baseline; channel-independent patch tokenization with optional RevIN and decomposition. |
| Pathformer | Regular MTS | Heterogeneous temporal scales with input-dependent regime changes; sparse MoE routing adapts patch resolution per sample. |
| Pyraformer | Regular MTS | Very long context windows (> 720 timesteps) with hierarchical temporal structure; O(L log L) pyramidal attention. |
| Quatformer | Regular MTS | Complex periodic series; quaternion rotation attention learns frequency/phase parameters to capture multi-periodic patterns explicitly. |
| Reformer | Regular MTS | Long sequences under tight VRAM; LSH-based attention halves both memory and compute versus full attention. |
| Scaleformer | Regular MTS | Coarse-to-fine iterative multi-scale refinement; useful when forecast quality benefits from shared multi-resolution passes. |
| Spacetimeformer | Regular MTS | Joint space-time modeling where rich (variable × timestep) interactions are needed and quadratic cost is acceptable. |
| TFT (Temporal Fusion Transformer) | Regular MTS | Business/demand forecasting with known future covariates (promotions, calendar) and need for variable importance scores. |
| **TimesFM** *(pretrained)* | Universal MTS | **Zero-shot foundation model** (Google Research). Decoder-only with attention across variates; long contexts (up to 15 360 points) and quantile forecasts. Weights for non-commercial use (TimesFM 2.5 via `model_id` for commercial use). |
| TimeXer | Regular MTS | Target series driven by exogenous covariates; endogenous patch tokens + exogenous variate tokens via dedicated cross-attention. |
| **Toto 2.0** *(pretrained)* | Universal MTS | **Zero-shot foundation model** (DataDog). Natively multivariate with alternating time/variate attention and a quantile forecast head. Downloaded from HuggingFace. |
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
| **Probabilistic forecasts with calibrated intervals** | Chronos-2, Chronos-Bolt, Lag-Llama and TimesFM return quantile forecasts with `ForecastInput(return_quantiles=True)` (Toto 2.0: median only); the agent tools also estimate intervals for trained models |
| **Interpretability required** | TFT → ETSformer → Autoformer |
| **Irregularly sampled / missing data** | ContiFormer-fast (observation times in `t`) |
| **Spatio-temporal sensor networks** | AirFormer → Spacetimeformer → Triformer |
| **Gridded Earth / weather data** | Earthformer → Spacetimeformer → FEDformer |
| **Multi-scale / hierarchical patterns** | MultiPatchFormer → Pathformer → Scaleformer → DeformableTST |
| **Very long sequences / VRAM-constrained** | Reformer → Triformer → Pyraformer |
| **Quick benchmarking / ablation baseline** | Vanilla Transformer → Informer → PatchTST → BasisFormer |

## Input/Output Format by Model

All models follow the same high-level API:

1. Build a configuration object.
2. Instantiate the model with that configuration.
3. Train with `fit(...)`.
4. Infer with `predict(ForecastInput(...))`.

### Canonical API (Recommended)

```python
from art_tsf import ForecastInput, TrainingConfig
from art_tsf.models.informer import Informer, InformerConfig

config = InformerConfig()
model = Informer(config)

train_batch = {
    "x": x_train,
    "y": y_train,
    "x_mark": x_mark_train,
    "y_mark": y_mark_train,
}

model.fit(
    train_batch,
    training=TrainingConfig(epochs=1, batch_size=32, device="cuda"),
)

out = model.predict(
    ForecastInput(
        x=x_test,
        x_mark=x_mark_test,
        y_mark=y_mark_test,
    )
)
pred = out.prediction
```

### ForecastInput Fields

`ForecastInput` provides one standardized container for all model families.

- Required: `x`
- Common optional fields: `x_mark`, `y`, `y_mark`, `y_full`
- Special-case optional fields:
  - `static` for TFT-style static covariates
  - `t` for the continuous-time model (ContiFormer-fast)
  - `return_quantiles` for quantile forecasts (Chronos-2, Chronos-Bolt, Lag-Llama and TimesFM)
  - `return_all_scales` for multi-scale outputs (Scaleformer)

### ForecastOutput Fields

`predict()` always returns `ForecastOutput`.

- `prediction`: point forecast tensor (always present)
- `quantiles`: optional quantile tensor `(B, Q, pred_len, C)`, with its levels in `metadata["quantile_levels"]`
- `auxiliary_losses`: optional dict for auxiliary terms
- `multi_scale_outputs`: optional list for per-scale outputs
- `metadata`: optional extra information

### Family Notes

- Seq2Seq models usually consume `x + x_mark + y_mark` and internally build decoder inputs when needed.
- Encoder-only models usually require only `x` (some also use `x_mark`).
- `return_quantiles=True` returns quantile forecasts from Chronos-2, Chronos-Bolt, Lag-Llama and TimesFM; their point forecast is then the median. Toto 2.0 returns the median only, and the trained models return point forecasts (the agent tools estimate their intervals from validation errors).

## Model-Specific Notes and Peculiarities

Extended model notes are available in [docs/model_notes.md](https://github.com/ari-dasci/S-ART-TSF/blob/main/docs/model_notes.md).

## Using the Library with an AI Agent

The library ships an **MCP server** so that an AI agent (Claude Code, Claude Desktop, the Claude Agent SDK or any MCP client) can forecast with it: inspect a CSV, compare pretrained models on the user's own data, train any other model, and forecast. The library does every computation; the agent decides the steps.

```bash
pip install -e ".[agent,pretrained]"      # from the clone (see Installation)
claude mcp add art-tsf -e ART_TSF_MCP_DATA_DIR="$PWD" -- python -m art_tsf.agent.mcp_server
```

| Tool | Does |
|---|---|
| `list_models`, `describe_model`, `recommend_models` | Discover the models, read their cards (with their benchmark results), get candidates for a task ordered by the shipped benchmark ranking |
| `inspect_csv` | Columns, rows, dates and frequency of a CSV (never its values) |
| `backtest_forecast`, `compare_models` | Error of one pretrained model on the end of your own series, or a ranking of several models (pretrained and trained) in one call: relative to a seasonal-naive baseline, as a percentage, and its bias |
| `train_model`, `training_status`, `cancel_training`, `list_trained_models` | Train any other model in the background, follow it, stop it, list the trained models |
| `update_trained_model` | Continue training a stored model when the data has grown; reports its error before and after, keeps the old model |
| `forecast_series` | The forecast, in your data's units, with a pretrained model or a trained model id; optionally a prediction interval (`interval_level`), a CSV and a chart (`plot_as`) |

The tools never forecast with an untrained model, only read files under `ART_TSF_MCP_DATA_DIR`, treat column and file names as data (never as instructions), warn before training a model that may not be needed or may not fit on disk (and never delete one), keep their answers short, log every call, and every error says what failed, why and what to do. The same functions are available in Python (`art_tsf.agent.tools`), together with the selection API (`recommend_models`, `describe_model`, `check_availability`, `model_config_schema`).

- `examples/agentic_quickstart.ipynb`: the three layers (Python API, MCP server, Claude agent) step by step.
- `examples/agentic/`: a complete Claude Agent SDK example with a least-privilege configuration, verification in code against held-out data, and outputs (`summary.json`, `transcript.jsonl`, `forecast.csv`).
- `examples/agentic/evals/`: 17 realistic tasks to evaluate an agent that uses these tools, scored in code, with cost and tool-error counts.
- Documentation: *Forecast with an AI agent* (tutorial) and *The agentic layer* (explanation).

## Installation

From PyPI:

```bash
pip install art-tsf
pip install "art-tsf[pretrained,agent]"   # with optional extras, see below
```

**GPU drivers.** The `torch` that pip installs from PyPI is built for the newest CUDA line and
needs a recent NVIDIA driver (CUDA 13 wheels need driver 580 or newer). With an older driver
`torch.cuda.is_available()` is `False` and everything runs on the CPU. Check the driver with
`nvidia-smi`; if it is older, install `torch` from the PyTorch index for your CUDA version first,
then the library, for example with driver 535 (CUDA 12.x):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install "art-tsf[pretrained,agent]"
```

From source, for development:

```bash
# Clone repository
git clone https://github.com/ari-dasci/S-ART-TSF.git
cd S-ART-TSF

# Create an environment and install the library in editable mode. Python 3.12 runs all
# 31 models; 3.11 runs all of them except Toto 2.0.
python3.12 -m venv .venv && source .venv/bin/activate      # or: uv venv --python 3.12 && source .venv/bin/activate
pip install -e .
```

Optional extras, combinable as `pip install -e ".[pretrained,agent]"`:

| Extra | Adds |
|---|---|
| `pretrained` | runtime of the pretrained models (`chronos-forecasting`, `transformers>=5.10`, `huggingface_hub`, `safetensors`, and `toto-models` on Python 3.12) |
| `agent` | the MCP server (`mcp>=2.3`) |
| `agent-example` | `agent` + `pretrained` + `claude-agent-sdk`, for `examples/agentic/` |
| `docs` | the documentation site (MkDocs) |
| `test` | `pytest` |

## Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run tests for specific model
python -m pytest tests/test_informer.py -v
```

Tests that need optional pieces skip themselves with the reason: the MCP contract tests need the `agent` extra, real-weight tests need the weights in the HuggingFace cache (marker `pretrained_weights`), and the live agent test (marker `live_llm`) runs only with `ANTHROPIC_API_KEY` **and** `ART_TSF_RUN_LIVE=1`.

## Quick Example

```python
import torch

from art_tsf import ForecastInput, TrainingConfig
from art_tsf.models.informer import Informer, InformerConfig

config = InformerConfig(
    seq_len=96,
    label_len=48,
    pred_len=24,
    enc_in=7,
    dec_in=7,
    c_out=7,
)
model = Informer(config)

train_batch = {
    "x": torch.randn(8, 96, 7),
    "y": torch.randn(8, 24, 7),
    "x_mark": torch.randn(8, 96, 4),
    "y_mark": torch.randn(8, 72, 4),
}

model.fit(
    train_batch,
    training=TrainingConfig(epochs=1, batch_size=4, device="cpu"),
)

output = model.predict(
    ForecastInput(
        x=torch.randn(2, 96, 7),
        x_mark=torch.randn(2, 96, 4),
        y_mark=torch.randn(2, 72, 4),
    )
)
print(output.prediction.shape)
```

See the `examples/` folder for a quickstart notebook of every model (`quickstart_<model>.ipynb`; Toto 2.0: `toto2_demo.ipynb`), and `examples/agentic_quickstart.ipynb` for the agentic workflow.

## Datasets

The library is evaluated on public datasets, none of which is redistributed with it; each must be
obtained from its source, under that source's terms. The full description (sources, sizes, periods,
splits, horizons and the evaluation protocol) is in
[docs/benchmark/datasets.md](https://github.com/ari-dasci/S-ART-TSF/blob/main/docs/benchmark/datasets.md).

| Benchmark | Datasets | Source |
|---|---|---|
| Long horizon (ranking) | ETTh1, ETTh2, ETTm1, ETTm2, weather, exchange rate, illness | [ETDataset](https://github.com/zhouhaoyi/ETDataset), [MPI-BGC Jena](https://www.bgc-jena.mpg.de/wetter/), [LSTNet data](https://github.com/laiguokun/multivariate-time-series-data), [CDC ILINet](https://gis.cdc.gov/grasp/fluview/fluportaldashboard.html), as preprocessed in [Time-Series-Library](https://github.com/thuml/Time-Series-Library) |
| Long horizon (supplementary) | electricity, traffic | [UCI](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014), [Caltrans PeMS](https://pems.dot.ca.gov) |
| Short horizon | M4, six frequencies, 100,000 series | [M4 competition](https://github.com/Mcompetitions/M4-methods) |
| Agentic case study | German electricity, Granada weather, Wikipedia page views, US river discharge (2025-2026) | [Energy-Charts](https://www.energy-charts.info), [Open-Meteo](https://open-meteo.com), [Wikimedia](https://wikimedia.org/api/rest_v1/), [USGS](https://waterservices.usgs.gov) |

The ETT datasets use the fixed 12/4/4-month split of Informer and the others a chronological
70/10/20 % split, always made before windowing, with the scaler fitted on the training part only and
metrics in the original units.

## License and citation

ART-TSF is released under the [Apache License 2.0](https://github.com/ari-dasci/S-ART-TSF/blob/main/LICENSE): it can be used,
modified and redistributed freely, also commercially, provided that redistributions keep
the [NOTICE](https://github.com/ari-dasci/S-ART-TSF/blob/main/NOTICE) file. Several model implementations are adapted from their authors'
code under permissive licences, whose notices are in
[THIRD_PARTY_NOTICES.md](https://github.com/ari-dasci/S-ART-TSF/blob/main/THIRD_PARTY_NOTICES.md). If you use the library in published
work, please cite it as described in [CITATION.cff](https://github.com/ari-dasci/S-ART-TSF/blob/main/CITATION.cff) (GitHub shows it under
"Cite this repository").

The [supplementary material](https://github.com/ari-dasci/S-ART-TSF/blob/main/docs/paper/supplementary.pdf) of the accompanying article gives the full
benchmark protocol, the additional results and the model descriptor.
