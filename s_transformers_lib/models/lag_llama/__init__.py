"""
Lag-Llama: zero-shot univariate foundation model wrapper (official weights).

Lag-Llama is meant to be used as a pretrained foundation model, so the
library offers it only with its official weights (``fit()`` is a no-op).
``lag_llama_pretrained`` is accepted as an alias of ``lag_llama``, and the
former class names ``LagLlamaPretrained`` / ``LagLlamaPretrainedConfig`` are
kept as aliases for backward compatibility.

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

from .config import LagLlamaConfig
from .model import LagLlama

# Backward-compatible names (the wrapper used to be ``lag_llama_pretrained``).
LagLlamaPretrained = LagLlama
LagLlamaPretrainedConfig = LagLlamaConfig

__all__ = [
    "LagLlama",
    "LagLlamaConfig",
    "LagLlamaPretrained",
    "LagLlamaPretrainedConfig",
]
