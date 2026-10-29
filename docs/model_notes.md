## Model-Specific Notes and Peculiarities

High-level best-case scenarios are summarized in [README.md](https://github.com/ari-dasci/S-TransformerTS/blob/main/README.md) under Quick Model Selection. This document focuses on technical notes, papers, and reference repositories.
Recurring terminology and abbreviations are defined in [glossary.md](glossary.md).

### AirFormer
- [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/26676) — *AirFormer: Predicting Nationwide Air Quality in China with Transformers* (Yuxuan Liang et al., 2023).
- [Reference repository](https://github.com/yoshall/AirFormer).
- Designed for **spatio-temporal data** (e.g., air quality).
- Uses **Causal Temporal MSA** + **Spatial MSA** in dual-path.
- Input is `[B, T, N]` where N are sensors/spatial nodes.
- Does not require time marks.

### Autoformer
- [Paper](https://proceedings.neurips.cc/paper/2021/hash/bcc0d400288793e8bdcd7c19a8ac0c2b-Abstract.html) — *Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting* (Haixu Wu et al., 2021).
- [Reference repository](https://github.com/thuml/Autoformer).
- Implements **Auto-Correlation** instead of standard attention (series decomposition into trend + seasonality).
- Uses **Series Decomposition** with moving average (`moving_avg`) at each layer.
- Does not use standard positional encoding; uses `DataEmbedding_wo_pos`.
- Requires `label_len` for the decoder.

### BasisFormer
- [Paper](https://arxiv.org/abs/2310.11650) — *BasisFormer: Attention-based Time Series Forecasting with Learnable and Interpretable Basis* (Zelin Ni et al., NeurIPS 2023).
- [Reference repository](https://github.com/nzl5116190/Basisformer).
- Learns a **basis dictionary** from historical data and uses **bidirectional cross-attention** (BCAB) to represent input series as linear combinations of learned basis functions.
- **Coefficient network** (Coefnet) applies a stack of BCABs + scoring layer to compute channel-specific combination coefficients.
- Uses **z-score normalization** per instance (subtract mean, divide by std).
- Returns **(output, entropy_loss, smoothness_loss)** during training — `train_step` adds auxiliary losses to criterion.
- Key parameters: `basis_nums`, `block_nums`, `bottle`, `map_bottleneck`, `tau`, `is_ms`.
- Requires time marks (`x_mark`).

### CARD
- [Paper](https://arxiv.org/abs/2305.12095) — *CARD: Channel Aligned Robust Blend Transformer for Time Series Forecasting* (Wang Xue et al., 2024).
- [Reference repository](https://github.com/wxie9/CARD).
- Uses **patch embedding** with dual attention pathways (channel-wise and token-wise).
- Applies **Instance Normalization** optionally (`use_statistic=True`).
- Key parameters: `patch_len`, `stride`, `dp_rank` (dual-path rank), `merge_size`, `alpha`.
- Input is `[B, T, N]`.

### CATS
- [Paper](https://arxiv.org/abs/2403.01673) — *CATS: Enhancing Multivariate Time Series Forecasting by Constructing Auxiliary Time Series as Exogenous Variables* (Jiecheng Lu et al., ICML 2024).
- [Reference repository](https://github.com/dongbeank/CATS).
- **Channel-independent** model: treats each channel separately (B*C batching) for scalability.
- Uses **learnable dummy queries** (pseudo-future tokens) that cross-attend to patched input via a decoder.
- **Query Adaptive Masking (QAM)**: linearly increasing dropout probability across the query sequence for regularization.
- **RevIN** for instance normalization + z-score within patching.
- Key parameters: `patch_len`, `stride`, `d_model`, `n_heads`, `n_layers`, `qam_start`, `qam_end`.
- **Does not require time marks or decoder input**: encoder-only model.

### Chronos-2
- [Paper](https://arxiv.org/abs/2510.15821) — *Chronos-2: From Univariate to Universal Forecasting* (Abdul Fatir Ansari et al., 2025).
- [Reference repository](https://github.com/amazon-science/chronos-forecasting).
- **Pretrained foundation model, zero-shot.** The library wraps the official `Chronos2Pipeline` (`chronos-forecasting>=2.0`) with the official weights `amazon/chronos-2` (120 M parameters); it is not a re-implementation and `fit()` is a no-op. There is no from-scratch variant.
- By default the channels of each window are forecast **jointly** (`multivariate=True`), so group attention shares information across them; `multivariate=False` forecasts every channel independently.
- The point forecast is the median (0.5 quantile). Checkpoint limits (from its `config.json`): context up to 8192 steps, 1024 steps predicted natively.
- Install: `pip install "s-transformers-lib[pretrained]"`. Weights (about 0.5 GB) download on the first `predict()`.

### Chronos-Bolt
- [Paper](https://arxiv.org/abs/2403.07815) — *Chronos: Learning the Language of Time Series* (Abdul Fatir Ansari et al., TMLR 2024). Chronos-Bolt is Amazon's faster follow-up of Chronos and the predecessor of Chronos-2; it has no separate paper.
- **Pretrained foundation model, zero-shot.** Wraps the official `ChronosBoltPipeline` (`chronos-forecasting`) with weights `amazon/chronos-bolt-{tiny,mini,small,base}` (9 M / 21 M / 48 M / 205 M parameters; `small` by default).
- Every channel is forecast as an independent univariate series; the point forecast is the median quantile.
- Checkpoint limits (`chronos-bolt-small`): context up to 2048 steps, 64 steps predicted natively; longer horizons are extrapolated autoregressively.
- Fast enough on CPU: the agentic example (`examples/agentic/`) uses it.

### ContiFormer-fast
- The library's implementation of ContiFormer, registered as `contiformer_fast`. The published implementation is not exposed (its one ODE solve per pair of time steps makes it too slow to train at usual window lengths); `contiformer` resolves to `contiformer_fast`, and the original code remains only as the base it builds on.
- [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9328208f88ec69420031647e6ff97727-Abstract-Conference.html) — *ContiFormer: Continuous-Time Transformer for Irregular Time Series Modeling* (Yuqi Chen et al., 2023).
- [Reference repository](https://github.com/microsoft/physiopro).
- Integrates **Neural ODE** with continuous-time attention.
- Accepts an optional **timestamps** tensor `t` of shape `[B, T]` (`ForecastInput.t`); evenly spaced times are used when it is omitted.
- Supports different ODE solvers: `rk4`, `euler`, `midpoint` (configured via `method_ode`); the solver is built in (no `torchdiffeq` dependency).
- Training memory is bounded by gradient checkpointing of the ODE solve (`use_gradient_checkpointing=True` by default).
- All pairs that start at the same observation lie on one ODE trajectory, so it integrates one trajectory per start point (forward and backward sweeps) instead of T² independent solves. Same model and parameters as the published ContiFormer; outputs agree with it to about 5e-7.
- About 80x faster per training step than the published implementation at `seq_len=96` and with a fraction of the memory; on a GPU the sweeps are replayed from CUDA graphs (`use_cuda_graphs=True`).
- Requires `approximate_method='last'` and `regularize=False`.

### Crossformer
- [Paper](https://openreview.net/forum?id=vSVLM2j9eie) — *Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting* (Yunhao Zhang et al., 2023).
- [Reference repository](https://github.com/Thinklab-SJTU/Crossformer).
- Uses **DSW (Dimension-Segment-Wise) embedding** that segments each variable into windows.
- Implements **Two-Stage Attention**: first cross-dimension, then cross-time.
- Hierarchical encoder-decoder architecture with downsampling.
- Input is `[B, T, D]` where D are dimensions/variables.
- The `seg_len` (segment length) must properly divide the sequence.

### DeformableTST
- [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/a0b1082fc7823c4c68abcab4fa850e9c-Paper-Conference.pdf) — *DeformableTST: Transformer for Time Series Forecasting with Deformable Attention* (Luo et al., NeurIPS 2024).
- [Reference repository](https://github.com/luodhhh/DeformableTST).
- Uses **1-D deformable attention** that learns sparse sampling offsets from reference points along the temporal axis, attending only to the most informative time positions.
- **Hierarchical multi-stage** architecture: Conv1d stem → multiple stages (each with stacked LPU + DAttention + ConvFFN blocks) → FlattenHead.
- **Channel-independent**: each variate processed separately (B*M batching).
- Features **LayerScale**, **DropPath** (stochastic depth), and optional **Local Perception Unit (LPU)**.
- **RevIN** for adaptive normalization.
- Key parameters: `dims`, `depths`, `heads` (lists per stage), `offset_range_factor`, `n_groups`, `stem_ratio`, `drop_path_rate`.
- **Does not require time marks or decoder input**: encoder-only model.

### Earthformer
- [Paper](https://proceedings.neurips.cc/paper/2022/hash/a2affd71d15e8fedffe18d0219f4837a-Abstract-Conference.html) — *Earthformer: Exploring Space-Time Transformers for Earth System Forecasting* (Zhihan Gao et al., 2022).
- [Reference repository](https://github.com/amazon-science/earth-forecasting-transformer).
- Supports **two operation modes**:
  - **1D** (`data_mode="1d"`): standard time series `[B, T, C]` → `[B, pred_len, C]` with **Window Attention**.
  - **3D** (`data_mode="3d"`): spatio-temporal data `[B, T, H, W, C]` → `[B, pred_len, H, W, C]` with **Cuboid Attention**.
  - **Auto** (`data_mode="auto"`): automatically chooses based on `input_height` and `input_width` (if both are 1 → 1D, else → 3D).
- In 3D mode: key parameters `cuboid_size`, `cross_cuboid_size`, `downsample_scale_3d`, `input_height`, `input_width`.
- In 1D mode: key parameters `window_size`, `downsample_scale_1d`.
- Uses `InitialEncoder` (conv) → `Encoder` → `Decoder` → `FinalDecoder` (conv) with final temporal projection.

### ETSformer
- [Paper](https://arxiv.org/abs/2202.01381) — *ETSformer: Exponential Smoothing Transformers for Time-series Forecasting* (Gerald Woo et al., 2022).
- [Reference repository](https://github.com/salesforce/ETSformer).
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
- [Reference repository](https://github.com/MAZiqing/FEDformer).
- Supports two variants: **Fourier** (`version="Fourier"`) and **Wavelets** (`version="Wavelets"`).
- Uses frequency-domain attention (FEB/FEA for Fourier, WEB/WEA for Wavelets).
- Includes series decomposition similar to Autoformer.
- The `modes` parameter controls how many frequency modes are retained (Fourier) and `L` controls Wavelet resolution.
- Requires `label_len` for the decoder.

### Informer
- [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/17325) — *Informer: Beyond efficient transformer for long sequence time-series forecasting* (Haoyi Zhou et al., 2021).
- [Reference repository](https://github.com/zhouhaoyi/Informer2020).
- Supports two attention types: **ProbSparse** (`attn_type="prob"`) and **Full** (`attn_type="full"`).
- Requires `label_len` for decoder input (part of the input sequence that overlaps with the forecast).
- Supports distillation (`distil=True`) to progressively reduce dimensions in the encoder.
- Time marks (`x_mark`, `y_mark`) are used for temporal embedding (`timeF`, `fixed`, `learned`).

### iTransformer
- [Paper](https://arxiv.org/abs/2310.06625) — *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting* (Yong Liu et al., 2024).
- [Reference repository](https://github.com/thuml/iTransformer).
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
- **Pretrained foundation model, zero-shot.** Loads the official weights (`time-series-foundation-models/Lag-Llama`, `model.safetensors`) into a local decoder-only backbone; `fit()` is a no-op. There is no from-scratch variant. The former name `lag_llama_pretrained` is an alias.
- Reproduces the official inference and was validated against the reference implementation on the same inputs (equal forecasts). The settings are the checkpoint's own (`lag-llama.ckpt` hyper-parameters): 8 layers, 9 heads of 16 dimensions, 84 lags (0-based, up to 1092 steps back), robust scaling (median and interquartile range, recomputed every step over the history so far), 6 calendar features, a context of 32 positions and a Student-t output head.
- Univariate: every channel is forecast as its own series, autoregressively (one forward pass per step), so long horizons are slow on CPU. `decoding="greedy"` (default, the official single-pass mode) appends the Student-t mean at each step and is deterministic; `decoding="sample"` runs `num_samples` sample paths (the official default; much slower) and returns their median.
- Calendar features: pass `x_mark` / `y_mark` built with `lag_llama_time_features(dates)`; without them they are zeros (the model never saw that in training) and a warning is issued.
- Quantiles: `return_quantiles=True` gives the Student-t quantiles of each step (greedy) or the quantiles of the sample paths.
- Before October 2026 the wrapper used the wrong number of heads, lags shifted by one step, no calendar features, a different scaler and the wrong output head, and its forecasts were far off; results produced with it should be discarded.
- Install: `pip install "s-transformers-lib[pretrained]"` (needs `safetensors` and `huggingface_hub`).

### MultiPatchFormer
- [Paper](https://www.nature.com/articles/s41598-024-82417-4) — *A multiscale model for multivariate time series forecasting* (Vahid Naghashi et al., 2025).
- [Reference repository](https://github.com/thuml/Time-Series-Library).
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
- [Reference repository](https://github.com/thuml/Nonstationary_Transformers).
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
- [Reference repository](https://github.com/yuqonie98/PatchTST).
- Divides time series into **patches** (length `patch_len` with configurable stride).
- Supports **RevIN** (Reversible Instance Normalization, `revin=True`) for adaptive normalization.
- Supports **series decomposition** (`decomposition=True`) with configurable kernel.
- Is **channel-independent**: processes each variable independently and aggregates at the end.
- Does not require time marks or decoder input.

### Pathformer
- [Paper](https://arxiv.org/abs/2402.05956) — *Pathformer: Multi-scale Transformers with Adaptive Pathways for Time Series Forecasting* (Peng Chen et al., 2024).
- [Reference repository](https://github.com/decisionintelligence/pathformer).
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

### Pyraformer
- [Paper](https://iclr.cc/virtual/2022/poster/6827) — *Pyraformer: Low-Complexity Pyramidal Attention for Long-Range Time Series Modeling and Forecasting* (Shi Zhan Liu et al., 2022).
- [Reference repository](https://github.com/ant-research/Pyraformer).
- Implements **Pyramidal Attention** with multi-scale hierarchical structure.
- Key parameters: `window_size` (pyramidal attention window size) and `inner_size` (pyramidal graph internal connections).
- Requires `seq_len` to be compatible with pyramidal structure (divisible by `window_size` products).
- Requires `label_len` for the decoder.

### Quatformer
- [Paper](https://dl.acm.org/doi/10.1145/3534678.3539234) — *Learning to Rotate: Quaternion Transformer for Complicated Periodical Time Series Forecasting* (Chen et al., KDD 2022).
- [Reference repository](https://github.com/DAMO-DI-ML/KDD2022-Quatformer).
- **Quaternion Rotation Attention**: splits Q/K into 4 quaternion components, applies sin/cos rotations with learnable **omega** (frequency) and **theta** (phase) parameters before the dot-product.
- **Decoupling variant** (`DecouplingLearningToRotateAttentionLayer`): uses **learnable inducing points** to reduce attention complexity to O(L) via two-stage cross-attention.
- **TrendNorm**: detrend → scale → polynomial re-trend normalization with learnable coefficients.
- **Regularization**: `train_step` adds `lambda_1 * omegas_penalty + lambda_2 * thetas_penalty` to the main forecasting loss for smooth frequency learning.
- Standard **encoder-decoder** architecture (like Autoformer/Informer) with `DataEmbedding_wo_pos` and **series decomposition**.
- Key parameters: `n_periods`, `period_type` (variant/invariant), `lambda_1`, `lambda_2`, `moving_avg`, `order`.
- Requires `label_len`, time marks (`x_mark`, `y_mark`). Decoder input auto-constructed if not provided.

### Reformer
- [Paper](https://arxiv.org/abs/2001.04451) — *Reformer: The Efficient Transformer* (Nikita Kitaev et al., 2020).
- [Reference repository](https://github.com/google/trax/tree/master/trax/models/reformer).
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
- [Reference repository](https://github.com/BorealisAI/scaleformer).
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
- [Reference repository](https://github.com/QData/spacetimeformer).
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
- [Reference repository](https://github.com/usail-hkust/t-PatchGNN).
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
- [Reference repository](https://github.com/google-research/google-research/tree/master/tft).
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

### TimesFM
- [Paper](https://arxiv.org/abs/2310.10688) — *A decoder-only foundation model for time-series forecasting* (Abhimanyu Das, Weihao Kong, Rajat Sen and Yichen Zhou, ICML 2024).
- [Reference repository](https://github.com/google-research/timesfm).
- **Pretrained foundation model, zero-shot.** The library wraps Google's official TimesFM 3.0 forecaster (`timesfm3.torch.TimesFM3Evaluator`, the class Google uses for zero-shot benchmark evaluation, with its defaults) and the weights `google/timesfm-3.0-pytorch` (about 0.3 B parameters); it is not a re-implementation and `fit()` is a no-op.
- By default the channels of each window are forecast **jointly** (`multivariate=True`, attention across variates; more than 32 channels are processed in chunks of 32); `multivariate=False` forecasts every channel independently.
- The point forecast is the median of the 9 quantiles (0.1 to 0.9). Context up to 15 360 points.
- **Licence of the weights: TimesFM Non-Commercial License v1.0** (non-commercial, non-production use). `model_id="google/timesfm-2.5-200m-pytorch"` selects TimesFM 2.5 instead (about 200 M parameters, univariate, Apache-2.0).
- Install: TimesFM 3.0 is not in the PyPI release of `timesfm`; `pip install "timesfm[torch] @ git+https://github.com/google-research/timesfm"`. Weights (about 1.2 GB) download on the first `predict()`.

### TimeXer
- [Paper](https://arxiv.org/abs/2402.19072) — *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables* (Wang et al., NeurIPS 2024).
- [Reference repository](https://github.com/thuml/TimeXer).
- Designed for **forecasting with exogenous variables**: divides endogenous variates into **patches** and treats each exogenous variate as a **token at variate level** (inverted embedding).
- **Global learnable token** per endogenous variate acting as bridge between endogenous and exogenous information via **cross-attention**.
- **Two modes**: `features="M"` (multivariate: all variates are simultaneously endogenous and exogenous) and `features="MS"` (last variate is endogenous target; rest are exogenous).
- **Instance Normalization** (RevIN-style): subtracts mean and divides by std; reverts after prediction.
- Encoder combines **self-attention** over endogenous patches (including global token) and **cross-attention** where global token queries exogenous tokens.
- **Does not require decoder input**: encoder-only model. Time marks (`x_mark`) concatenated as additional exogenous tokens.
- Uses `F.scaled_dot_product_attention`. Supports **gradient checkpointing** (`use_gradient_checkpointing=True`).

### Toto 2.0
- Datadog's Toto 2.0, successor of *Toto: Time Series Optimized Transformer for Observability* (Ben Cohen et al., 2024). [Repository](https://github.com/DataDog/toto).
- **Pretrained foundation model, zero-shot**, natively multivariate (attention over time and over variates); 4 M to 2.5 B parameters (`Datadog/Toto-2.0-22m` by default).
- Needs **Python 3.12+** and its own package (`toto-models`, installed by the `pretrained` extra on Python 3.12, where all 32 models run in one environment); `check_availability("toto2")` says what is missing.
- The context is read in 32-step patches; a context whose length is not a multiple of 32 is left-padded with unobserved positions.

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
