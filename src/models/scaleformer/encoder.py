"""
Standard Transformer encoder for Scaleformer's base backbone.

The encoder is shared across *all* scales – the multi-scale logic lives in
``model.py``.
"""

from typing import List, Optional

import torch
import torch.nn as nn

from src.models.scaleformer.attention import MultiHeadAttention


class EncoderLayer(nn.Module):
    """Pre-LN Transformer encoder layer: self-attention → FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Self-attention with residual
        residual = x
        x = self.norm1(x)
        x = residual + self.dropout(self.self_attn(x, x, x, attn_mask=attn_mask))
        # FFN with residual
        residual = x
        x = self.norm2(x)
        x = residual + self.ffn(x)
        return x


class Encoder(nn.Module):
    """Stack of ``EncoderLayer`` modules with a final layer-norm."""

    def __init__(self, layers: List[EncoderLayer], d_model: int):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        return self.norm(x)
