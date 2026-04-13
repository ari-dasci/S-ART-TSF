"""Decoder components for the Vanilla Transformer model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class DecoderLayer(nn.Module):
    """Single Transformer decoder layer: causal self-attention + cross-attention + FFN."""

    def __init__(
        self,
        self_attention: nn.Module,
        cross_attention: nn.Module,
        d_model: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: torch.Tensor, cross: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:     (B, L_dec, d_model)  — decoder tokens
            cross: (B, L_enc, d_model)  — encoder output

        Returns:
            x: (B, L_dec, d_model)
        """
        # Causal self-attention + residual + norm
        x = x + self.dropout(self.self_attention(x, x, x))
        x = self.norm1(x)

        # Cross-attention + residual + norm
        x = x + self.dropout(self.cross_attention(x, cross, cross))
        y = x = self.norm2(x)

        # Position-wise FFN + residual + norm
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm3(x + y)


class Decoder(nn.Module):
    """Stack of Transformer decoder layers with optional gradient checkpointing."""

    def __init__(
        self,
        layers: list[nn.Module],
        norm_layer: nn.Module | None = None,
        projection: nn.Module | None = None,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection
        self.use_gradient_checkpointing = use_gradient_checkpointing

    def forward(self, x: torch.Tensor, cross: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:     (B, L_dec, d_model) — decoder input
            cross: (B, L_enc, d_model) — encoder output

        Returns:
            x: (B, L_dec, c_out) if projection else (B, L_dec, d_model)
        """
        for layer in self.layers:
            if self.use_gradient_checkpointing and self.training:
                x = checkpoint(layer, x, cross, use_reentrant=False)
            else:
                x = layer(x, cross)

        if self.norm is not None:
            x = self.norm(x)
        if self.projection is not None:
            x = self.projection(x)
        return x
