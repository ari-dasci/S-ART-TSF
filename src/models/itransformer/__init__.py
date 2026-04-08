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

from src.models.itransformer.config import iTransformerConfig
from src.models.itransformer.model import iTransformer
from src.models.itransformer.embed import InvertedEmbedding
from src.models.itransformer.encoder import (
    MultiHeadAttention,
    FeedForward,
    EncoderLayer,
    Encoder,
)
