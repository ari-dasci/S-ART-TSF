"""
Crossformer — Transformer Utilizing Cross-Dimension Dependency for
Multivariate Time Series Forecasting (ICLR 2023).

This sub-package provides:

* :class:`CrossformerConfig` — configuration dataclass.
* :class:`Crossformer` — the full model.
* :class:`DSWEmbedding` — Dimension-Segment-Wise embedding.
* :class:`FullAttention` / :class:`AttentionLayer` / :class:`TwoStageAttentionLayer` — attention modules.
* :class:`SegMerging` / :class:`ScaleBlock` / :class:`Encoder` — encoder components.
* :class:`DecoderLayer` / :class:`Decoder` — decoder components.
"""

from src.models.crossformer.config import CrossformerConfig
from src.models.crossformer.model import Crossformer
from src.models.crossformer.embed import DSWEmbedding
from src.models.crossformer.attention import (
    FullAttention,
    AttentionLayer,
    TwoStageAttentionLayer,
)
from src.models.crossformer.encoder import (
    SegMerging,
    ScaleBlock,
    Encoder,
)
from src.models.crossformer.decoder import DecoderLayer, Decoder

__all__ = [
    "CrossformerConfig",
    "Crossformer",
    "DSWEmbedding",
    "FullAttention",
    "AttentionLayer",
    "TwoStageAttentionLayer",
    "SegMerging",
    "ScaleBlock",
    "Encoder",
    "DecoderLayer",
    "Decoder",
]
