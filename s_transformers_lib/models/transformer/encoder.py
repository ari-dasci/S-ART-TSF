"""Encoder components for the Vanilla Transformer model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class EncoderLayer(nn.Module):
    """Single Transformer encoder layer: self-attention + feed-forward."""

    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        """Create the feed-forward and normalisation layers around the attention.

        Args:
            attention: Self-attention layer.
            d_model: Model width.
            d_ff: Feed-forward width (default ``4 * d_model``).
            dropout: Dropout probability.
            activation: ``"relu"`` or anything else for GELU.
        """
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            x: (B, L, d_model)
        """
        # Self-attention + residual + norm
        new_x = self.attention(x, x, x)
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)

        # Position-wise feed-forward + residual + norm
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class Encoder(nn.Module):
    """Stack of Transformer encoder layers with optional gradient checkpointing."""

    def __init__(
        self,
        layers: list[nn.Module],
        norm_layer: nn.Module | None = None,
        use_gradient_checkpointing: bool = False,
    ):
        """Store the layers and the optional final norm.

        Args:
            layers: Encoder layers.
            norm_layer: Applied after the last layer, if given.
            use_gradient_checkpointing: Recompute each layer in the backward pass.
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.use_gradient_checkpointing = use_gradient_checkpointing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            x: (B, L, d_model)
        """
        for layer in self.layers:
            if self.use_gradient_checkpointing and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)

        if self.norm is not None:
            x = self.norm(x)
        return x
