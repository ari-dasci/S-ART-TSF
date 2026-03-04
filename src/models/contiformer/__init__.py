"""ContiFormer model package.

Exports the main model class, its configuration, and all sub-modules
used internally (ODE components, attention, encoder).
"""

from src.models.contiformer.config import ContiFormerConfig
from src.models.contiformer.model import ContiFormer
from src.models.contiformer.ode import (
    ConcatLinear,
    ConcatSquashLinear,
    TimeVariableODE,
    build_fc_odefunc,
)
from src.models.contiformer.attention import (
    ODELinear,
    InterpLinear,
    MultiHeadAttention,
    ScaledDotProductAttention,
    PositionwiseFeedForward,
)
from src.models.contiformer.encoder import Encoder, EncoderLayer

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
