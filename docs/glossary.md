# Terminology Glossary

This glossary explains recurring terms used across [README.md](https://github.com/ari-dasci/S-TransformerTS/blob/main/README.md) and [model_notes.md](model_notes.md). The focus is practical meaning rather than paper-specific derivations.

## Terms

- **AMS (Adaptive Multi-Scale)**: A mechanism that routes inputs through experts operating at different temporal scales, so the model can adapt resolution to the sample.
- **Auto-Correlation**: A replacement for standard dot-product attention that emphasizes repeated temporal patterns and periodic dependencies.
- **BCAB (Bidirectional Cross-Attention Block)**: A block that exchanges information between two sequences in both directions, often used to match learned basis functions with input features.
- **Causal attention**: Attention that can only use the current token and past tokens, never future ones. This is what makes autoregressive generation possible.
- **Causal Temporal MSA**: Multi-head self-attention applied along the time axis with a causal mask, so each timestep only sees previous timesteps.
- **Cross-attention**: Attention where queries come from one sequence and keys/values come from another, typically used to inject context or decoder conditioning.
- **Cuboid Attention**: A space-time attention pattern that groups tokens into 3D cuboids instead of attending over the whole grid at once.
- **DSW (Dimension-Segment-Wise) embedding**: An embedding strategy that segments each variable into local windows before cross-variable interaction.
- **FlashAttention / SDPA**: In this repo, usually refers to `torch.nn.functional.scaled_dot_product_attention`, the optimized native PyTorch attention kernel.
- **Full attention**: Standard dense attention where every token can attend to every allowed token under the mask.
- **GSL (Graph Structure Learning)**: A module that learns the adjacency or connectivity pattern between variables instead of assuming a fixed graph.
- **LSH attention**: Locality-Sensitive Hashing attention, which clusters similar tokens into buckets to reduce the cost of long-sequence attention.
- **MLP (Multi-Layer Perceptron)**: A feed-forward neural subnetwork, usually the nonlinear block that follows attention.
- **MoE (Mixture-of-Experts)**: A design where several expert subnetworks exist in parallel and a router selects which ones process each sample or token.
- **MSA (Multi-Head Self-Attention)**: Self-attention split into multiple heads so the model can learn different interaction patterns in parallel.
- **Neural ODE**: A model component where hidden states evolve according to an ordinary differential equation, useful for irregularly sampled time series.
- **Patch / patching**: Splitting a long sequence into smaller contiguous chunks before embedding and attention.
- **ProbSparse attention**: Informer's sparse attention mechanism that keeps only the most informative queries to reduce memory and computation.
- **QAM (Query Adaptive Masking)**: A regularization strategy that applies stronger masking or dropout to selected query positions, often increasing across the future horizon.
- **Quantile forecast**: A probabilistic forecast that predicts values at specified probability levels such as 0.1, 0.5, and 0.9 rather than only a single point estimate.
- **RevIN (Reversible Instance Normalization)**: A normalization layer that standardizes each sample independently and then restores the original scale after prediction.
- **RMSNorm**: Root Mean Square Normalization, a lighter alternative to LayerNorm that normalizes by RMS magnitude without subtracting the mean.
- **RoPE (Rotary Positional Embedding)**: A positional encoding technique that injects position through rotations in attention space instead of additive embeddings.
- **Semi-autoregressive decoding**: A decoding strategy that predicts the forecast in several sequential blocks rather than generating one step at a time or all steps at once.
- **Spatial MSA**: Multi-head self-attention applied across variables, nodes, or spatial positions rather than across time.
- **Time2Vec**: A time encoding method that combines a linear time component with periodic components to represent temporal information.
- **TTCN (Time-adaptive Temporal Convolution Network)**: A temporal convolution whose filters depend on timestamps, making it suitable for irregularly sampled observations.
- **TrendNorm**: A normalization scheme that explicitly removes and later restores trend information instead of treating all variation as stationary noise.
- **Window Attention**: Attention restricted to a local time window rather than the entire sequence, reducing complexity and emphasizing locality.