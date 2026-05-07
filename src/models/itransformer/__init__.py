"""
iTransformer — Inverted Transformers Are Effective for Time Series Forecasting.

Paper: https://arxiv.org/abs/2310.06625

Exports:
* :class:`iTransformerConfig` — configuration dataclass.
* :class:`iTransformer` — the full model.
* :class:`InvertedEmbedding` — variate-as-token embedding.
* :class:`MultiHeadAttention` — SDPA-based multi-head attention.
* :class:`FeedForward` — Conv1d-based feed-forward network.
* :class:`EncoderLayer`, :class:`Encoder` — encoder components.
"""

from .config import iTransformerConfig
from .model import iTransformer
from .embed import InvertedEmbedding
from .encoder import (
    MultiHeadAttention,
    FeedForward,
    EncoderLayer,
    Encoder,
)
