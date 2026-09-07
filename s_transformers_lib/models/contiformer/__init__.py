"""ContiFormer model package.

Exports the main model class, its configuration, and all sub-modules
used internally (ODE components, attention, encoder).
"""

from .config import ContiFormerConfig
from .model import ContiFormer
from .ode import (
    ConcatLinear,
    ConcatSquashLinear,
    TimeVariableODE,
    build_fc_odefunc,
)
from .attention import (
    ODELinear,
    InterpLinear,
    MultiHeadAttention,
    ScaledDotProductAttention,
    PositionwiseFeedForward,
)
from .encoder import Encoder, EncoderLayer

__all__ = [
    "ContiFormer",
    "ContiFormerConfig",
    "ConcatLinear",
    "ConcatSquashLinear",
    "TimeVariableODE",
    "build_fc_odefunc",
    "ODELinear",
    "InterpLinear",
    "MultiHeadAttention",
    "ScaledDotProductAttention",
    "PositionwiseFeedForward",
    "Encoder",
    "EncoderLayer",
]
