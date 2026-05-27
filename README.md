# S-TransformerTS

A library of Transformer models for time series forecasting.

## Implemented Models

| Model | Tests | Status |
|-------|-------|--------|
| AirFormer | 70/70 | ✅ OK |
| Autoformer | 29/29 | ✅ OK |
| BasisFormer | ✓ | ✅ OK |
| CARD | 52/52 | ✅ OK |
| CATS | ✓ | ✅ OK |
| Chronos-2 | ✓ | ✅ OK |
| ContiFormer | 63/63 | ✅ OK |
| Crossformer | 63/63 | ✅ OK |
| DeformableTST | ✓ | ✅ OK |
| Earthformer | 100/100 | ✅ OK |
| ETSformer | 70/70 | ✅ OK |
| FEDformer | 38/38 | ✅ OK |
| Informer | 25/25 | ✅ OK |
| iTransformer | 60/60 | ✅ OK |
| Lag-Llama | ✓ | ✅ OK |
| MultiPatchFormer | 61/61 | ✅ OK |
| Non-stationary Transformer | 53/53 | ✅ OK |
| PatchTST | 45/45 | ✅ OK |
| Pathformer | 48/48 | ✅ OK |
| Pyraformer | 48/48 | ✅ OK |
| Quatformer | ✓ | ✅ OK |
| Reformer | 58/58 | ✅ OK |
| Scaleformer | 67/67 | ✅ OK |
| Spacetimeformer | 89/89 | ✅ OK |
| t-PatchGNN | 68/68 | ✅ OK |
| TFT (Temporal Fusion Transformer) | 58/58 | ✅ OK |
| TimeXer | 61/61 | ✅ OK |
| Triformer | 45/45 | ✅ OK |
| Vanilla Transformer | 47/47 | ✅ OK |

**Total: 1318+ tests passed.**

**Total models implemented: 29.**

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
| **Lag-Llama** | `forward(x_enc, return_quantiles?)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **MultiPatchFormer** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **PatchTST** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **Pathformer** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |
| **Reformer** | `forward(x_enc)` | `{'x': [B, T, C], 'y': [B, pred_len, C]}` |
| **TimeXer** | `forward(x_enc, x_mark_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, C], 'x_mark': [B, T, d_mark]}` |
| **Triformer** | `forward(x_enc)` | `{'x': [B, T, N], 'y': [B, pred_len, N]}` |

### Models for Irregular Time Series

Models that handle non-uniform observations with timestamps and masks:

| Model | forward() | Batch (train/eval) |
|-------|-----------|-------------------|
| **t-PatchGNN** | `forward(x, x_time, x_mask, pred_time)` | `{'x': [B, M, L, N], 'x_time': [B, M, L, N], 'x_mask': [B, M, L, N], 'pred_time': [B, pred_len], 'y': [B, pred_len, N]}` |

## Model-Specific Notes and Peculiarities

### BasisFormer
- [Paper](https://arxiv.org/abs/2310.11650) — *BasisFormer: Attention-based Time Series Forecasting with Learnable and Interpretable Basis* (Zelin Ni et al., NeurIPS 2023).
- Learns a **basis dictionary** from historical data and uses **bidirectional cross-attention** (BCAB) to represent input series as linear combinations of learned basis functions.
- **Coefficient network** (Coefnet) applies a stack of BCABs + scoring layer to compute channel-specific combination coefficients.
- Uses **z-score normalization** per instance (subtract mean, divide by std).
- Returns **(output, entropy_loss, smoothness_loss)** during training — `train_step` adds auxiliary losses to criterion.
- Key parameters: `basis_nums`, `block_nums`, `bottle`, `map_bottleneck`, `tau`, `is_ms`.
- Requires time marks (`x_mark`).

### CATS
- [Paper](https://arxiv.org/abs/2403.01673) — *CATS: Enhancing Multivariate Time Series Forecasting by Constructing Auxiliary Time Series as Exogenous Variables* (Jiecheng Lu et al., ICML 2024).
- **Channel-independent** model: treats each channel separately (B*C batching) for scalability.
- Uses **learnable dummy queries** (pseudo-future tokens) that cross-attend to patched input via a decoder.
- **Query Adaptive Masking (QAM)**: linearly increasing dropout probability across the query sequence for regularization.
- **RevIN** for instance normalization + z-score within patching.
- Key parameters: `patch_len`, `stride`, `d_model`, `n_heads`, `n_layers`, `qam_start`, `qam_end`.
- **Does not require time marks or decoder input**: encoder-only model.

### Chronos-2
- [Paper](https://arxiv.org/abs/2510.15821) — *Chronos-2: From Univariate to Universal Forecasting* (Abdul Fatir Ansari et al., 2025).
- [Reference repository](https://github.com/amazon-science/chronos-forecasting).
- **Implementation fidelity:** this library includes a **Chronos-2-inspired implementation**, not a strict 1:1 reproduction of Amazon's official `chronos-forecasting` codebase.
- What is kept faithful: patch-token pipeline, time/value/mask patch features, temporal attention + group attention, and direct quantile forecasting head.
- What is intentionally adapted to this library: local `BaseTransformerModel` API (`train_step/eval_step/predict`), lightweight module split, and dependency-free workflow focused on local/easy usage.
- Implements a **Chronos-2-inspired architecture** with patch tokenization, temporal self-attention, and **group attention** to share information among related series.
- Uses patch-level token features `[time_encoding, values, validity_mask]`, aligned with the Chronos-2 design principle for robust handling of missing/irregular values.
- Produces **multi-quantile forecasts** (`quantiles=(0.1, 0.5, 0.9)` by default) and returns median (or quantile mean fallback) as the point forecast.
- Supports optional future covariates through query-token conditioning and optional pinball loss regularization during training.
- Key parameters: `input_patch_size`, `input_patch_stride`, `output_patch_size`, `max_output_patches`, `quantiles`, `use_group_attention`, `use_revin`.

### DeformableTST
- [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/a0b1082fc7823c4c68abcab4fa850e9c-Paper-Conference.pdf) — *DeformableTST: Transformer for Time Series Forecasting with Deformable Attention* (Luo et al., NeurIPS 2024).
- Uses **1-D deformable attention** that learns sparse sampling offsets from reference points along the temporal axis, attending only to the most informative time positions.
- **Hierarchical multi-stage** architecture: Conv1d stem → multiple stages (each with stacked LPU + DAttention + ConvFFN blocks) → FlattenHead.
- **Channel-independent**: each variate processed separately (B*M batching).
- Features **LayerScale**, **DropPath** (stochastic depth), and optional **Local Perception Unit (LPU)**.
- **RevIN** for adaptive normalization.
- Key parameters: `dims`, `depths`, `heads` (lists per stage), `offset_range_factor`, `n_groups`, `stem_ratio`, `drop_path_rate`.
- **Does not require time marks or decoder input**: encoder-only model.

### AirFormer
- [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/26676) — *AirFormer: Predicting Nationwide Air Quality in China with Transformers* (Yuxuan Liang et al., 2023).
- Designed for **spatio-temporal data** (e.g., air quality).
- Uses **Causal Temporal MSA** + **Spatial MSA** in dual-path.
- Input is `[B, T, N]` where N are sensors/spatial nodes.
- Does not require time marks.

### Autoformer
- [Paper](https://proceedings.neurips.cc/paper/2021/hash/bcc0d400288793e8bdcd7c19a8ac0c2b-Abstract.html) — *Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting* (Haixu Wu et al., 2021).
- Implements **Auto-Correlation** instead of standard attention (series decomposition into trend + seasonality).
- Uses **Series Decomposition** with moving average (`moving_avg`) at each layer.
- Does not use standard positional encoding; uses `DataEmbedding_wo_pos`.
- Requires `label_len` for the decoder.

### CARD
- [Paper](https://arxiv.org/abs/2305.12095) — *CARD: Channel Aligned Robust Blend Transformer for Time Series Forecasting* (Wang Xue et al., 2024).
- Uses **patch embedding** with dual attention pathways (channel-wise and token-wise).
- Applies **Instance Normalization** optionally (`use_statistic=True`).
- Key parameters: `patch_len`, `stride`, `dp_rank` (dual-path rank), `merge_size`, `alpha`.
- Input is `[B, T, N]`.

### ContiFormer
- [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9328208f88ec69420031647e6ff97727-Abstract-Conference.html) — *ContiFormer: Continuous-Time Transformer for Irregular Time Series Modeling* (Yuqi Chen et al., 2023).
- Integrates **Neural ODE** with continuous-time attention.
- Requires a **timestamps** tensor `t` of shape `[B, T]` as the second argument to `forward()`.
- Supports different ODE solvers: `rk4`, `euler`, `midpoint` (configured via `method_ode`).
- More computationally expensive than other models due to ODE integration.
- Needs the `torchdiffeq` dependency or integrated ODE solver.

### Crossformer
- [Paper](https://openreview.net/forum?id=vSVLM2j9eie) — *Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting* (Yunhao Zhang et al., 2023).
- Uses **DSW (Dimension-Segment-Wise) embedding** that segments each variable into windows.
- Implements **Two-Stage Attention**: first cross-dimension, then cross-time.
- Hierarchical encoder-decoder architecture with downsampling.
- Input is `[B, T, D]` where D are dimensions/variables.
- The `seg_len` (segment length) must properly divide the sequence.

### Earthformer
- [Paper](https://proceedings.neurips.cc/paper/2022/hash/a2affd71d15e8fedffe18d0219f4837a-Abstract-Conference.html) — *Earthformer: Exploring Space-Time Transformers for Earth System Forecasting* (Zhihan Gao et al., 2022).
- Supports **two operation modes**:
  - **1D** (`data_mode="1d"`): standard time series `[B, T, C]` → `[B, pred_len, C]` with **Window Attention**.
  - **3D** (`data_mode="3d"`): spatio-temporal data `[B, T, H, W, C]` → `[B, pred_len, H, W, C]` with **Cuboid Attention**.
  - **Auto** (`data_mode="auto"`): automatically chooses based on `input_height` and `input_width` (if both are 1 → 1D, else → 3D).
- In 3D mode: key parameters `cuboid_size`, `cross_cuboid_size`, `downsample_scale_3d`, `input_height`, `input_width`.
- In 1D mode: key parameters `window_size`, `downsample_scale_1d`.
- Uses `InitialEncoder` (conv) → `Encoder` → `Decoder` → `FinalDecoder` (conv) with final temporal projection.

### ETSformer
- [Paper](https://arxiv.org/abs/2202.01381) — *ETSformer: Exponential Smoothing Transformers for Time-series Forecasting* (Gerald Woo et al., 2022).
- Implements **Exponential Smoothing Attention (ESA)** to capture trend and **Frequency Attention (FA)** for seasonality.
- Decomposes series into **level**, **growth**, and **season** components following classical ETS framework.
- **Does not require decoder input or time marks**: only needs `x` (encoder input).
- **Constraint**: `e_layers` must equal `d_layers`.
- Parameter `K` controls how many dominant frequencies FourierLayer retains (default 3).
- Includes **data augmentation** during training (jitter/scale/shift controlled by `std`).
- Default feedforward activation is `sigmoid` (instead of usual `relu`/`gelu`).
- Dependencies: `einops`, `scipy` (for `next_fast_len` in FFT).

### FEDformer
- [Paper](https://proceedings.mlr.press/v162/zhou22g.html) — *FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting* (Tian Zhou et al., 2022).
- Supports two variants: **Fourier** (`version="Fourier"`) and **Wavelets** (`version="Wavelets"`).
- Uses frequency-domain attention (FEB/FEA for Fourier, WEB/WEA for Wavelets).
- Includes series decomposition similar to Autoformer.
- The `modes` parameter controls how many frequency modes are retained (Fourier) and `L` controls Wavelet resolution.
- Requires `label_len` for the decoder.

### Informer
- [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/17325) — *Informer: Beyond efficient transformer for long sequence time-series forecasting* (Haoyi Zhou et al., 2021).
- Supports two attention types: **ProbSparse** (`attn_type="prob"`) and **Full** (`attn_type="full"`).
- Requires `label_len` for decoder input (part of the input sequence that overlaps with the forecast).
- Supports distillation (`distil=True`) to progressively reduce dimensions in the encoder.
- Time marks (`x_mark`, `y_mark`) are used for temporal embedding (`timeF`, `fixed`, `learned`).

### iTransformer
- [Paper](https://arxiv.org/abs/2310.06625) — *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting* (Yong Liu et al., 2024).
- **Inverts the Transformer**: treats each **variate (channel)** as a token instead of each time step.
- Self-attention captures **multivariate correlations** (cross-variate) while FFN learns nonlinear representations per variate.
- Uses **Instance Normalization** internally (`use_norm=True`): subtracts mean and divides by std before encoder, reverts after projection.
- **Does not require decoder input, time marks, or positional encoding**: is a pure encoder-only model.
- Inverted embedding: `Linear(seq_len, d_model)` maps full lookback window of each variate to a token.
- Final projection: `Linear(d_model, pred_len)` generates forecast directly per variate.
- Lightweight and efficient: attention complexity is `O(N²)` where N = number of variates (typically small).

### Lag-Llama
- [Paper](https://arxiv.org/abs/2310.08278) — *Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting* (Kashif Rasul et al., 2024).
- [Reference repository](https://github.com/time-series-foundation-models/lag-llama).
- **Implementation fidelity:** this library includes a **Lag-Llama-inspired implementation**, not a strict 1:1 reproduction of the official codebase.
- Core ideas preserved: lagged target covariates, causal decoder-only Transformer blocks, RMSNorm + RoPE-ready attention, and probabilistic quantile outputs.
- Adapted to local API: unified `BaseTransformerModel` flow (`train_step/eval_step/predict`) with lightweight dependencies and direct multivariate handling.
- Produces quantile forecasts (`quantiles=(0.1, 0.5, 0.9)` by default) and uses median as point forecast when `0.5` is included.
- Key parameters: `lags_seq`, `n_layer`, `n_head`, `n_embd_per_head`, `scaling`, `quantiles`, `use_pinball_loss`.
- **Does not require decoder input or time marks**: encoder-only API with autoregressive horizon generation.

### MultiPatchFormer
- [Paper](https://www.nature.com/articles/s41598-024-82417-4) — *A multiscale model for multivariate time series forecasting* (Vahid Naghashi et al., 2025).
- Uses **4 patch embeddings at different scales** (`patch_sizes=(8, 16, 24, 32)`) to capture patterns at multiple temporal resolutions.
- **Temporal encoder** (channel-independent): each channel processed independently with causal self-attention over patch tokens.
- **Channel encoder** (channel-wise): single attention layer where K and V come from Conv1d transformation of x, capturing cross-channel interactions.
- **Semi-autoregressive decoder** (`n_sar_steps=8`): 8 sequential linear projections where each step conditions on all previous predictions.
- **Instance Normalization** internal (always active): subtracts mean and divides by std; reverts after prediction.
- **Does not require decoder input or time marks**: encoder-only model.
- Constraint: `pred_len` must be >= `n_sar_steps` (default 8). `d_model` must be divisible by number of scales (4).
- `seq_len` must be >= `max(patch_sizes)` (default 32).

### Non-stationary Transformer
- [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4054556fcaa934b0bf76da52cf4f92cb-Abstract-Conference.html) — *Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting* (Yong Liu et al., 2022).
- Addresses the **over-stationarization problem**: normalizing input improves convergence but loses non-stationary information.
- Learns **de-stationarization factors** with two MLPs (Projectors):
  - **τ (tau)**: positive scalar that rescales attention scores (`exp(MLP(x_raw, std))`).
  - **δ (delta)**: additive shift vector to scores (`MLP(x_raw, mean)`).
- **De-stationary Attention**: `scores = Q·K^T * τ + δ` before softmax, restoring non-stationary information.
- Implemented with `F.scaled_dot_product_attention` (SDPA/FlashAttention): absorbs τ into Q,K via √τ and passes δ·scale as `attn_mask`.
- Standard encoder-decoder architecture with DSAttention mechanism injected in all layers.
- Requires `label_len`, `x_mark`, `y_mark` (time features) like Informer/Autoformer/FEDformer.
- Projector parameters: `p_hidden_dims=(256, 256)`, `p_hidden_layers=2`.
- Clamping of τ (`clamp(-5, 5)` before `exp()`) for numerical stability with extreme values.

### PatchTST
- [Paper](https://arxiv.org/abs/2211.14730) — *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (Yuqi Nie et al., 2022).
- Divides time series into **patches** (length `patch_len` with configurable stride).
- Supports **RevIN** (Reversible Instance Normalization, `revin=True`) for adaptive normalization.
- Supports **series decomposition** (`decomposition=True`) with configurable kernel.
- Is **channel-independent**: processes each variable independently and aggregates at the end.
- Does not require time marks or decoder input.

### Pathformer
- [Paper](https://arxiv.org/abs/2402.05956) — *Pathformer: Multi-scale Transformers with Adaptive Pathways for Time Series Forecasting* (Peng Chen et al., 2024).
- Implements **Adaptive Multi-Scale (AMS)** layers based on **Mixture-of-Experts** (MoE) with sparse routing.
- Each AMS layer contains multiple experts, each a **TransformerLayer with different patch_size**, capturing patterns at different temporal scales.
- **Multi-Scale Router**: decomposes input (Fourier top-k + multi-kernel MA) and uses **noisy top-K gating** to select K best experts per sample.
- **Dual attention per expert**:
  - **Intra-Patch Attention**: within each patch, with **WeightGenerator** producing K/V weights specific per channel (node-specific).
  - **Inter-Patch Attention**: between patches, standard multi-head with positional encoding.
- **RevIN** (`revin=True`): reversible instance normalization.
- **Balance Loss**: auxiliary MoE loss (`balance_loss_coef=1e-2`) for uniform expert usage. Automatically added in `train_step`.
- `d_model=16` by default (very small compared to other models). `d_ff=64`.
- **Constraint**: all `patch_size` in `patch_size_list` must divide `seq_len` exactly. `d_model` must be even (n_heads=2 in intra-attention).
- `patch_size_list` is tuple of tuples: each sub-tuple defines expert patch sizes in that layer.
- `k=2` selects 2 best experts per sample (sparse MoE).
- **Does not require decoder input or time marks**: encoder-only model.

### Quatformer
- [Paper](https://dl.acm.org/doi/10.1145/3534678.3539234) — *Learning to Rotate: Quaternion Transformer for Complicated Periodical Time Series Forecasting* (Chen et al., KDD 2022).
- **Quaternion Rotation Attention**: splits Q/K into 4 quaternion components, applies sin/cos rotations with learnable **omega** (frequency) and **theta** (phase) parameters before the dot-product.
- **Decoupling variant** (`DecouplingLearningToRotateAttentionLayer`): uses **learnable inducing points** to reduce attention complexity to O(L) via two-stage cross-attention.
- **TrendNorm**: detrend → scale → polynomial re-trend normalization with learnable coefficients.
- **Regularization**: `train_step` adds `lambda_1 * omegas_penalty + lambda_2 * thetas_penalty` to the main forecasting loss for smooth frequency learning.
- Standard **encoder-decoder** architecture (like Autoformer/Informer) with `DataEmbedding_wo_pos` and **series decomposition**.
- Key parameters: `n_periods`, `period_type` (variant/invariant), `lambda_1`, `lambda_2`, `moving_avg`, `order`.
- Requires `label_len`, time marks (`x_mark`, `y_mark`). Decoder input auto-constructed if not provided.

### Pyraformer
- [Paper](https://iclr.cc/virtual/2022/poster/6827) — *Pyraformer: Low-Complexity Pyramidal Attention for Long-Range Time Series Modeling and Forecasting* (Shi Zhan Liu et al., 2022).
- Implements **Pyramidal Attention** with multi-scale hierarchical structure.
- Key parameters: `window_size` (pyramidal attention window size) and `inner_size` (pyramidal graph internal connections).
- Requires `seq_len` to be compatible with pyramidal structure (divisible by `window_size` products).
- Requires `label_len` for the decoder.

### Reformer
- [Paper](https://arxiv.org/abs/2001.04451) — *Reformer: The Efficient Transformer* (Nikita Kitaev et al., 2020).
- Implements **LSH (Locality-Sensitive Hashing) Attention** that reduces complexity from O(L²) to O(L·log L).
- **Shared Q/K**: queries and keys share same projection. Queries are normalized (L2) to avoid trivial self-match.
- **Random Rotation Hashing**: query vectors projected onto random hyperplanes; `argmax([r, -r])` assigns bucket ID. Multiple hashing rounds (`n_hashes=4`) for robustness.
- **Sorted Chunked Attention**: after hashing, tokens sorted by bucket and attended in fixed-size chunks (`chunk_len=32`). `n_chunks_before/after` extends context with adjacent keys/values.
- **Multi-hash merging**: outputs from each hashing round combined by confidence weighting (logsumexp weighting).
- **Reversible Layers** (`use_reversible=True`): two streams `(x1, x2)` updated as: `y1 = x1 + Attn(LN(x2))`, `y2 = x2 + FF(LN(y1))`. Reduces activation storage from O(N) to O(1).
- **Chunked Feed-Forward** (`ff_chunk_size > 0`): processes FFN in chunks to reduce VRAM peak.
- Supports `attention_type='full'` as O(L²) alternative using `F.scaled_dot_product_attention`.
- **Gradient Checkpointing** optional (`use_gradient_checkpointing=True`).
- **Does not require decoder input or time marks**: encoder-only model.

### Scaleformer
- [Paper](https://arxiv.org/abs/2206.04038) — *Scaleformer: Iterative Multi-scale Refining Transformers for Time Series Forecasting* (Amin Shabani et al., 2023).
- **Iterative multi-scale framework** that refines forecast from coarsest to finest resolution with **shared encoder-decoder weights**.
- **Multi-scale loop**: input processed at multiple scales (e.g. `scales=[8, 4, 2, 1]`). At each scale, previous decoder output interpolated and used as initialization.
- **Cross-scale normalization**: subtracts mean (and optionally divides by std `use_stdev_norm=True`) from encoder+forecast concatenation before embedding; reverts after decoder.
- **Scale-aware embeddings**:
  - **Positional**: sinusoidal table stride-adapted to current scale for multi-resolution positional coherence.
  - **Temporal**: additional feature `1/scale - 0.5` concatenated to time features for identifying scale.
  - **Decoder indicator**: extra channel (0 = label, 0.5/1.0 = forecast) distinguishing known vs. predicted tokens.
- **Downsampling**: `avg_pool1d` with kernel/stride = scale. **Upsampling**: `F.interpolate(mode='linear')` with dynamic factor between consecutive scales.
- **Multi-scale constraint**: `enc_in == dec_in == c_out` when `len(scales) > 1` (output of one scale feeds input of next).
- `seq_len`, `pred_len`, and `label_len` must be divisible by coarsest scale.
- `return_all_scales=True` in `forward()` returns predictions at each scale (useful for multi-scale loss).
- Requires `label_len`, `x_mark`, `y_mark` (time features) like Informer/Autoformer.

### Spacetimeformer
- [Paper](https://arxiv.org/abs/2109.12218) — *Long-Range Transformers for Dynamic Spatiotemporal Forecasting* (Grigsby et al., 2021).
- Reformulates multivariate forecasting as a **spatio-temporal sequence** where each token = value of **single variate** at given timestep.
- Sequence flattened from `(B, L, N)` to `(B, L×N, 1)`, enabling `O((L×N)²)` complexity attention capturing joint spatial-temporal dependencies.
- **Quadruple embedding**: Time2Vec (temporal covariates) + positional embedding + space embedding (identifies variate/channel) + given embedding (marks known vs. unknown values).
- **Dual attention per layer**: each encoder/decoder layer has **local attention** (per-variable, independent) and **global attention** (over all tokens). Individually configurable: `global_self_attn`, `local_self_attn`, `global_cross_attn`, `local_cross_attn` — each can be `"full"` or `"none"`.
- **Time windowing**: `attn_time_windows > 1` partitions sequence into temporal windows reducing quadratic cost. `use_shifted_time_windows=True` applies alternating offsets (SWIN-style) in odd layers.
- **Temporal mode**: `embed_method="temporal"` disables spatio-temporal flattening and recovers standard encoder-decoder Transformer. Requires `local_*_attn="none"`.
- **Output projections**: `forecaster` (forecast), `reconstructor` (context reconstruction, auxiliary), `classifier` (spatial variable classification, auxiliary with decoupled gradient).
- Supports **ablations**: `use_val=False`, `use_time=False`, `use_space=False`, `use_given=False` to disable embedding components.
- `d_qk` and `d_v` control projection dimensions for Q/K and V per head (separate from `d_model`).
- **Optional convolutional downsampling**: `initial_downsample_convs` (in embedding) and `intermediate_downsample_convs` (between encoder layers).
- Requires `label_len`, `x_mark`, `y_mark` (time features). Encoder-decoder architecture.

### t-PatchGNN
- [Paper](https://openreview.net/pdf?id=UZlMXUGI6e) — *Irregular Multivariate Time Series Forecasting: A Transformable Patching Graph Neural Networks Approach* (Zhang et al., ICML 2024).
- Designed for **irregular time series**: observations with non-uniform timestamps and partially observed variates.
- **Transformable patching**: divides each univariate irregular series into patches with **unified temporal horizon** but different number of observations per patch.
- **TTCN (Time-adaptive Temporal Convolution Network)**: network with input-generated filters that aggregates irregular observations from each patch to fixed-dimension vector, respecting observation mask.
- **Learnable Time Encoding**: `scale(t) || sin(periodic(t))` — learnable temporal encoding for non-uniform timestamps.
- **Temporal Transformer**: self-attention between patches of each variate (models inter-patch dependencies).
- **Time-adaptive Graph Structure Learning (GSL)**: learns **time-varying graph structure** `(B, M, N, N)` via static node vectors + dynamic gating based on hidden states.
- **Multi-hop GCN**: graph diffusion with adaptive adjacency matrix modeling inter-variate spatial dependencies.
- **Iterative architecture**: Transformer + GCN layers stacked with **residual connections** (from 2nd layer onward).
- **Temporal aggregation**: `outlayer="Linear"` (flatten + projection) or `outlayer="CNN"` (Conv1d over patches).
- **MLP decoder**: encoder representation repeated for each forecast timestep, concatenated with target timestep temporal encoding, 3-layer MLP produces per-variate forecast.
- **Input**: `x (B, M, L, N)` patch values, `x_time (B, M, L, N)` timestamps [0,1], `x_mask (B, M, L, N)` binary mask, `pred_time (B, pred_len)` forecast timestamps.
- **Does not require Seq2Seq-style decoder input**: encoder-only model with MLP decoder.
- Supports `c_out != enc_in` via additional linear projection.
- Supports **gradient checkpointing** for Transformer layers (`use_gradient_checkpointing=True`).

### TFT (Temporal Fusion Transformer)
- [Paper](https://arxiv.org/abs/1912.09363) — *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting* (Lim et al., 2021).
- Combines high-precision forecasting with **interpretability**: inspect which variates and time steps are most relevant.
- **Gated Residual Network (GRN)**: base block applying `LayerNorm(skip + GLU(ELU(W₁x + W₂c)))` with optional skip projection.
- **Gated Linear Unit (GLU)**: learned gating `σ(Wx) ⊙ (Wx)` suppressing irrelevant components.
- **Variable Selection Network (VSN)**: selects most relevant variates at each timestep via softmax-weighted GRN per variate, with optional static context injection.
- **Static Covariate Encoder**: produces 4 context vectors from static variates (or learned parameters if `n_static=0`):
  - `cs_vsn` → injected in temporal VSNs.
  - `cs_enrich` → injected in static enrichment post-LSTM.
  - `cs_h`, `cs_c` → initialization of LSTM hidden/cell state.
- **LSTM Encoder-Decoder**: processes historical sequence (observed + known) and future (known only), propagating hidden states.
- **Interpretable Multi-Head Attention**: variant where all heads share same V projection and outputs are **averaged** (not concatenated), aiding interpretability. Uses `F.scaled_dot_product_attention(is_causal=True)`.
- **Post-attention**: GRN + GateAddNorm with skip connections to previous temporal features.
- **Input format**: encoder-decoder with `x_mark`/`y_mark` (time features). Accepts optional `static` `(B, n_static)` for static covariates.
- Supports **gradient checkpointing** (`use_gradient_checkpointing=True`).

### TimeXer
- [Paper](https://arxiv.org/abs/2402.19072) — *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables* (Wang et al., NeurIPS 2024).
- Designed for **forecasting with exogenous variables**: divides endogenous variates into **patches** and treats each exogenous variate as a **token at variate level** (inverted embedding).
- **Global learnable token** per endogenous variate acting as bridge between endogenous and exogenous information via **cross-attention**.
- **Two modes**: `features="M"` (multivariate: all variates are simultaneously endogenous and exogenous) and `features="MS"` (last variate is endogenous target; rest are exogenous).
- **Instance Normalization** (RevIN-style): subtracts mean and divides by std; reverts after prediction.
- Encoder combines **self-attention** over endogenous patches (including global token) and **cross-attention** where global token queries exogenous tokens.
- **Does not require decoder input**: encoder-only model. Time marks (`x_mark`) concatenated as additional exogenous tokens.
- Uses `F.scaled_dot_product_attention`. Supports **gradient checkpointing** (`use_gradient_checkpointing=True`).

### Triformer
- [Paper](https://arxiv.org/abs/2204.13767) — *Triformer: Triangular, Variable-Specific Attentions for Long Sequence Multivariate Time Series Forecasting* (Cirstea et al., IJCAI 2022).
- **Linear O(L) complexity** via **triangular multi-resolution pyramidal structure**: each layer divides sequence into patches and summarizes each patch to single token via temporal attention.
- **Variable-specific weights** via factorized `WeightGenerator`: generates distinct K/V projection matrices per variate (node) using learnable low-rank memory `P · memory · Q`, avoiding full-rank matrix storage.
- **Patch attention** with **gating carry-over**: information flows between sequential patches via gating networks `tanh(MLP₁(out)) * sigmoid(MLP₂(out))`.
- **Skip connections** at each resolution level: each layer directly contributes to final forecast via accumulated skip projections.
- `patch_sizes=(2, 4, 3)` defines multi-resolution structure. With `seq_len=96`: 96→48→12→4 tokens.
- **Constraint**: `seq_len` must progressively divide by each `patch_size` in cascade.
- `hidden_size` must be divisible by `num_attention_heads`.
- `factorized=True` activates variable-specific weights; `factorized=False` uses shared weights.
- **Does not require decoder input or time marks**: encoder-only model.
- Uses `F.scaled_dot_product_attention`. Supports **gradient checkpointing** (`use_gradient_checkpointing=True`).

### Vanilla Transformer
- [Paper](https://arxiv.org/abs/1706.03762) — *Attention Is All You Need* (Vaswani et al., NeurIPS 2017).
- **Encoder-decoder** architecture adapted for time series forecasting.
- **Full O(L²) self-attention** in encoder (no causal mask) and **causal self-attention + cross-attention** in decoder.
- Feed-forward based on **Conv1d** (kernel_size=1) with configurable activation (`relu`/`gelu`).
- **DataEmbedding**: TokenEmbedding (Conv1d) + PositionalEmbedding (sinusoidal) + TemporalEmbedding (time features).
- Supports `embed_type`: `"timeF"` (linear over continuous features), `"fixed"` (fixed sinusoidal), `"learned"` (learnable).
- `num_hidden_layers` controls encoder layers, `num_decoder_layers` controls decoder layers.
- Requires `label_len`, `x_mark`, `y_mark` (time features). Standard encoder-decoder format.
- Uses `F.scaled_dot_product_attention` with `is_causal=True` in decoder self-attention.
- Supports **gradient checkpointing** (`use_gradient_checkpointing=True`).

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
