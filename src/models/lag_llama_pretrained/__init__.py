"""
Lag-Llama pretrained: zero-shot univariate foundation model wrapper.

Loads the official Lag-Llama weights from HuggingFace
(``time-series-foundation-models/Lag-Llama``, ``model.safetensors``) and
exposes them through the unified benchmark API.  No GluonTS, no PyTorch
Lightning, no API key required.

Architecture highlights:
    - LLaMA decoder (d_model=144, 8 layers, 8 heads, d_ff=512, SwiGLU)
    - RMSNorm + RoPE positional encoding
    - 90 fixed lags → input_dim=92 (90 lags + 2 static features)
    - Student-t output head (loc / scale / df projections)
    - Autoregressive decoding: pred_len sequential forward passes
    - Multi-channel handled per-channel (intrinsically univariate)
"""

from .config import LagLlamaPretrainedConfig
from .model import LagLlamaPretrained

__all__ = [
    "LagLlamaPretrained",
    "LagLlamaPretrainedConfig",
]
