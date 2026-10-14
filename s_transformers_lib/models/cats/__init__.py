"""
CATS: Cross-Attention-only Time Series transformer (Kim et al., NeurIPS 2024).

NeurIPS 2024 — Dong et al.
Paper: https://arxiv.org/abs/2405.16877
GitHub: https://github.com/dongbeank/CATS
"""

from .config import CATSConfig
from .model import CATS
from .attention import MultiheadCrossAttention
from .modules import GEGLU, QueryAdaptiveMasking, DummyEmbedding, Projection
from .decoder import DecoderLayer, Decoder

__all__ = [
    "CATS",
    "CATSConfig",
    "MultiheadCrossAttention",
    "GEGLU",
    "QueryAdaptiveMasking",
    "DummyEmbedding",
    "Projection",
    "DecoderLayer",
    "Decoder",
]
