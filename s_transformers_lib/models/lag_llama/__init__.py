"""
Lag-Llama: zero-shot univariate foundation model wrapper (official weights).

Lag-Llama is meant to be used as a pretrained foundation model, so the
library offers it only with its official weights (``fit()`` is a no-op).
``lag_llama_pretrained`` is accepted as an alias of ``lag_llama``, and the
former class names ``LagLlamaPretrained`` / ``LagLlamaPretrainedConfig`` are
kept as aliases for backward compatibility.

Loads the official Lag-Llama weights from HuggingFace
(``time-series-foundation-models/Lag-Llama``, ``model.safetensors``) and
reproduces the official inference (validated against the reference
implementation) through the unified benchmark API. No GluonTS, no PyTorch
Lightning, no API key required.

Architecture (the released checkpoint's hyper-parameters):
    - LLaMA decoder: width 144 (9 heads x 16), 8 layers, SwiGLU MLP of 512
    - RMSNorm + rotary position embeddings, causal attention over 32 positions
    - 84 lags (0-based, up to 1092 steps back) + log1p(|loc|), log(scale)
      + 6 calendar features = 92 inputs per position; robust scaling
    - Student-t output head (df / loc / scale)
    - Autoregressive decoding: pred_len sequential forward passes
    - Multi-channel inputs are forecast per channel (intrinsically univariate)

Pass calendar features as ``x_mark`` / ``y_mark`` built with
:func:`lag_llama_time_features`.
"""

from .config import LagLlamaConfig
from .model import LagLlama, lag_llama_time_features

# Backward-compatible names (the wrapper used to be ``lag_llama_pretrained``).
LagLlamaPretrained = LagLlama
LagLlamaPretrainedConfig = LagLlamaConfig

__all__ = [
    "LagLlama",
    "LagLlamaConfig",
    "LagLlamaPretrained",
    "LagLlamaPretrainedConfig",
    "lag_llama_time_features",
]
