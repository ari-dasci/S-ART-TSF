"""
Standard Transformer encoder for Scaleformer's base backbone.

The encoder is shared across *all* scales – the multi-scale logic lives in
``model.py``.
"""

from typing import List, Optional

import torch
import torch.nn as nn

from .attention import MultiHeadAttention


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
        """Create self-attention, the feed-forward and two norms.

        Args:
            d_model: Model width.
            n_heads: Number of heads.
            d_ff: Feed-forward width.
            dropout: Dropout probability.
            activation: ``"gelu"`` or anything else for ReLU.
        """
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
        """Pre-norm self-attention and feed-forward, each residual.

        Args:
            x: Input ``(B, L, d_model)``.
            attn_mask: Optional attention mask.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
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
        """Store the layers and create the final norm.

        Args:
            layers: Encoder layers.
            d_model: Model width.
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Run every layer, then the final norm.

        Args:
            x: Input ``(B, L, d_model)``.
            attn_mask: Optional attention mask.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        return self.norm(x)
