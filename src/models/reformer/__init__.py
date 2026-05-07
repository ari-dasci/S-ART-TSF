"""
Reformer: The Efficient Transformer.

ICLR 2020 – Kitaev, Kaiser & Levskaya
Paper:     https://arxiv.org/abs/2001.04451
Reference: https://github.com/google/trax/tree/master/trax/models/reformer
"""

from .config import ReformerConfig
from .model import Reformer
from .attention import LSHAttention, FullAttention
from .embed import DataEmbedding, PositionalEncoding
from .encoder import (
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
