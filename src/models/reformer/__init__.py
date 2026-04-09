"""
Reformer: The Efficient Transformer.

ICLR 2020 – Kitaev, Kaiser & Levskaya
Paper:     https://arxiv.org/abs/2001.04451
Reference: https://github.com/google/trax/tree/master/trax/models/reformer
"""

from src.models.reformer.config import ReformerConfig
from src.models.reformer.model import Reformer
from src.models.reformer.attention import LSHAttention, FullAttention
from src.models.reformer.embed import DataEmbedding, PositionalEncoding
from src.models.reformer.encoder import (
    ChunkedFeedForward,
    ReversibleBlock,
    StandardBlock,
    ReformerEncoder,
)

__all__ = [
    'Reformer', 'ReformerConfig',
    'LSHAttention', 'FullAttention',
    'DataEmbedding', 'PositionalEncoding',
    'ChunkedFeedForward', 'ReversibleBlock', 'StandardBlock', 'ReformerEncoder',
]
