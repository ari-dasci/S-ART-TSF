"""
Quatformer: Quaternion Transformer for Time Series Forecasting.

KDD 2022 — Chen et al.
Paper: "Learning to Rotate: Quaternion Transformer for Complicated
       Periodical Time Series Forecasting"
GitHub: https://github.com/DAMO-DI-ML/KDD2022-Quatformer
"""

from .config import QuatformerConfig
from .model import Quatformer
from .attention import (
    QuaternionAttention,
    LearningToRotateAttentionLayer,
    DecouplingLearningToRotateAttentionLayer,
)
from .embed import (
    TokenEmbedding,
    TimeFeatureEmbedding,
    DataEmbeddingWithoutPosition,
)
from .blocks import (
    TrendNorm,
    SeriesDecomp,
    QuatEncoderLayer,
    QuatEncoder,
    QuatDecoderLayer,
    QuatDecoder,
)

__all__ = [
    "Quatformer",
    "QuatformerConfig",
    "QuaternionAttention",
    "LearningToRotateAttentionLayer",
    "DecouplingLearningToRotateAttentionLayer",
    "TokenEmbedding",
    "TimeFeatureEmbedding",
    "DataEmbeddingWithoutPosition",
    "TrendNorm",
    "SeriesDecomp",
    "QuatEncoderLayer",
    "QuatEncoder",
    "QuatDecoderLayer",
    "QuatDecoder",
]
