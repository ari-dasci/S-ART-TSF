"""AirFormer model package.

Exports the main model class, its configuration, and all sub-modules
used internally (embedding, attention, encoder blocks, stochastic model).
"""

from .config import AirFormerConfig
from .model import AirFormer
from .embed import TokenEmbedding
from .attention import (
    TemporalAttention,
    SpatialAttention,
    PreNorm,
    FeedForward,
)
from .encoder import (
    CT_MSA,
    DS_MSA,
    AirFormerBlock,
    LatentLayer,
    StochasticModel,
)

__all__ = [
    'AirFormerConfig',
    'AirFormer',
    'TokenEmbedding',
    'TemporalAttention',
    'SpatialAttention',
    'PreNorm',
    'FeedForward',
    'CT_MSA',
    'DS_MSA',
    'AirFormerBlock',
    'LatentLayer',
    'StochasticModel',
]
