"""
Quatformer: Quaternion Transformer for Time Series Forecasting.

KDD 2022 — Chen et al.
Paper: "Learning to Rotate: Quaternion Transformer for Complicated
       Periodical Time Series Forecasting"
GitHub: https://github.com/DAMO-DI-ML/KDD2022-Quatformer
"""

from src.models.quatformer.config import QuatformerConfig
from src.models.quatformer.model import Quatformer
from src.models.quatformer.attention import (
    QuaternionAttention,
    LearningToRotateAttentionLayer,
    DecouplingLearningToRotateAttentionLayer,
)
from src.models.quatformer.embed import (
    TokenEmbedding,
    TimeFeatureEmbedding,
    DataEmbeddingWithoutPosition,
)
from src.models.quatformer.blocks import (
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
