"""ContiFormer-fast model package.

ContiFormer with one ODE trajectory per start point instead of one solve per
pair of time steps (S-TransformerTS variant).
"""

from .config import ContiFormerFastConfig
from .model import ContiFormerFast

__all__ = [
    "ContiFormerFast",
    "ContiFormerFastConfig",
]
