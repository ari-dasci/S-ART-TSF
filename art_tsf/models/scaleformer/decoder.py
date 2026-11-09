"""
Standard Transformer decoder for Scaleformer's base backbone.

Shared across all scales – the multi-scale loop is in ``model.py``.
"""

from typing import List, Optional

import torch
import torch.nn as nn

from .attention import MultiHeadAttention


class DecoderLayer(nn.Module):
    """Pre-LN Transformer decoder layer: causal self-attn → cross-attn → FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        """Create causal self-attention, cross-attention, the feed-forward and three norms.

        Args:
            d_model: Model width.
            n_heads: Number of heads.
            d_ff: Feed-forward width.
            dropout: Dropout probability.
            activation: ``"gelu"`` or anything else for ReLU.
        """
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_mask: Optional[torch.Tensor] = None,
        cross_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pre-norm causal self-attention, cross-attention and feed-forward, each residual.

        Args:
            x: Decoder input ``(B, L_dec, d_model)``.
            memory: Encoder output ``(B, L_enc, d_model)``.
            self_mask: Optional extra self-attention mask.
            cross_mask: Optional cross-attention mask.

        Returns:
            Tensor ``(B, L_dec, d_model)``.
        """
        # Causal self-attention
        residual = x
        x = self.norm1(x)
        x = residual + self.dropout(
            self.self_attn(x, x, x, attn_mask=self_mask, is_causal=True)
        )
        # Cross-attention (query=decoder, key/value=encoder)
        residual = x
        x = self.norm2(x)
        x = residual + self.dropout(
            self.cross_attn(x, memory, memory, attn_mask=cross_mask)
        )
        # FFN
        residual = x
        x = self.norm3(x)
        x = residual + self.ffn(x)
        return x


class Decoder(nn.Module):
    """Stack of ``DecoderLayer`` modules with final layer-norm + projection."""

    def __init__(
        self,
        layers: List[DecoderLayer],
        d_model: int,
        c_out: int,
    ):
        """Store the layers and create the final norm and projection.

        Args:
            layers: Decoder layers.
            d_model: Model width.
            c_out: Number of output channels.
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_mask: Optional[torch.Tensor] = None,
        cross_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run every layer, normalise and project to the output channels.

        Args:
            x: Decoder input ``(B, L_dec, d_model)``.
            memory: Encoder output ``(B, L_enc, d_model)``.
            self_mask: Optional extra self-attention mask.
            cross_mask: Optional cross-attention mask.

        Returns:
            Tensor ``(B, L_dec, c_out)``.
        """
        for layer in self.layers:
            x = layer(x, memory, self_mask=self_mask, cross_mask=cross_mask)
        x = self.norm(x)
        return self.projection(x)
