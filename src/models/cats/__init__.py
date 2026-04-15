"""
CATS: Context-Aware Time Series Forecasting via Cross-Attention Only.

NeurIPS 2024 — Dong et al.
Paper: https://arxiv.org/abs/2405.16877
GitHub: https://github.com/dongbeank/CATS
"""

from src.models.cats.config import CATSConfig
from src.models.cats.model import CATS
from src.models.cats.attention import MultiheadCrossAttention
from src.models.cats.modules import GEGLU, QueryAdaptiveMasking, DummyEmbedding, Projection
from src.models.cats.decoder import DecoderLayer, Decoder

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
