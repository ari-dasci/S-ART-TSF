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

from .config import CrossformerConfig
from .model import Crossformer
from .embed import DSWEmbedding
from .attention import (
    FullAttention,
    AttentionLayer,
    TwoStageAttentionLayer,
)
from .encoder import (
    SegMerging,
    ScaleBlock,
    Encoder,
)
from .decoder import DecoderLayer, Decoder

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
