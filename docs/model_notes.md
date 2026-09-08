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
- **Implementation fidelity:** this library includes a **Chronos-2-inspired implementation**, not a strict 1:1 reproduction of Amazon's official `chronos-forecasting` codebase.
- What is kept faithful: patch-token pipeline, time/value/mask patch features, temporal attention + group attention, and direct quantile forecasting head.
- What is intentionally adapted to this library: local `BaseTransformerModel` API (`train_step/eval_step/predict`), lightweight module split, and dependency-free workflow focused on local/easy usage.
- Implements a **Chronos-2-inspired architecture** with patch tokenization, temporal self-attention, and **group attention** to share information among related series.
- Uses patch-level token features `[time_encoding, values, validity_mask]`, aligned with the Chronos-2 design principle for robust handling of missing/irregular values.
- Produces **multi-quantile forecasts** (`quantiles=(0.1, 0.5, 0.9)` by default) and returns median (or quantile mean fallback) as the point forecast.
- Supports optional future covariates through query-token conditioning and optional pinball loss regularization during training.
- Key parameters: `input_patch_size`, `input_patch_stride`, `output_patch_size`, `max_output_patches`, `quantiles`, `use_group_attention`, `use_revin`.

### ContiFormer
- [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9328208f88ec69420031647e6ff97727-Abstract-Conference.html) — *ContiFormer: Continuous-Time Transformer for Irregular Time Series Modeling* (Yuqi Chen et al., 2023).
- [Reference repository](https://github.com/microsoft/physiopro).
- Integrates **Neural ODE** with continuous-time attention.
- Requires a **timestamps** tensor `t` of shape `[B, T]` as the second argument to `forward()`.
- Supports different ODE solvers: `rk4`, `euler`, `midpoint` (configured via `method_ode`).
- More computationally expensive than other models due to ODE integration.
- Needs the `torchdiffeq` dependency or integrated ODE solver.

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
- **Implementation fidelity:** this library includes a **Lag-Llama-inspired implementation**, not a strict 1:1 reproduction of the official codebase.
- Core ideas preserved: lagged target covariates, causal decoder-only Transformer blocks, RMSNorm + RoPE-ready attention, and probabilistic quantile outputs.
- Adapted to local API: unified `BaseTransformerModel` flow (`train_step/eval_step/predict`) with lightweight dependencies and direct multivariate handling.
- Produces quantile forecasts (`quantiles=(0.1, 0.5, 0.9)` by default) and uses median as point forecast when `0.5` is included.
- Key parameters: `lags_seq`, `n_layer`, `n_head`, `n_embd_per_head`, `scaling`, `quantiles`, `use_pinball_loss`.
- **Does not require decoder input or time marks**: encoder-only API with autoregressive horizon generation.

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
