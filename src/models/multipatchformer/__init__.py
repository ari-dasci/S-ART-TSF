"""
MultiPatchFormer — A Multi-Scale Multi-Patch Transformer for time series forecasting.

Paper: https://www.nature.com/articles/s41598-024-82417-4

Exports:
* :class:`MultiPatchFormerConfig` — configuration dataclass.
* :class:`MultiPatchFormer` — the full model.
* :class:`MultiScalePatchEmbedding` — multi-scale patch embedding.
* :class:`MultiHeadAttention` — SDPA-based multi-head attention.
* :class:`FeedForward` — position-wise feed-forward network.
* :class:`EncoderLayer` — temporal / channel-wise encoder layer.
"""

from .config import MultiPatchFormerConfig
from .model import MultiPatchFormer
from .embed import MultiScalePatchEmbedding
from .encoder import (
    MultiHeadAttention,
    FeedForward,
    EncoderLayer,
)
