"""Decoder layers for Informer model"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoderLayer(nn.Module):
    """Single decoder layer with self-attention, cross-attention, and feed-forward"""
    
    def __init__(
        self,
        self_attention: nn.Module,
        cross_attention: nn.Module,
        d_model: int,
        d_ff: int = None,
        dropout: float = 0.1,
        activation: str = "relu"
    ):
        """Initialize decoder layer.

        Args:
            self_attention: Self-attention module.
            cross_attention: Cross-attention module.
            d_model: Model dimensionality.
            d_ff: Feed-forward hidden dimension (default: ``4 * d_model``).
            dropout: Dropout rate.
            activation: Activation function name (``'relu'`` or ``'gelu'``).
        """
        super().__init__()
        
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(
            in_channels=d_model, 
            out_channels=d_ff, 
            kernel_size=1
        )
        self.conv2 = nn.Conv1d(
            in_channels=d_ff, 
            out_channels=d_model, 
            kernel_size=1
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(
        self,
        x: torch.Tensor,
        cross: torch.Tensor,
        x_mask: torch.Tensor = None,
        cross_mask: torch.Tensor = None
    ):
        """
        Args:
            x: Decoder input (batch, seq_len, d_model)
            cross: Encoder output (batch, src_len, d_model)
            x_mask: Self-attention mask
            cross_mask: Cross-attention mask
        Returns:
            output: (batch, seq_len, d_model)
        """
        # Self-attention
        x = x + self.dropout(
            self.self_attention(x, x, x, attn_mask=x_mask)[0]
        )
        x = self.norm1(x)

        # Cross-attention
        x = x + self.dropout(
            self.cross_attention(x, cross, cross, attn_mask=cross_mask)[0]
        )
        x = self.norm2(x)

        # Feed-forward
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class Decoder(nn.Module):
    """Decoder with multiple layers"""
    
    def __init__(self, layers: list, norm_layer: nn.Module = None):
        """Initialize decoder with multiple layers.

        Args:
            layers: List of :class:`DecoderLayer` instances.
            norm_layer: Optional normalization layer.
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(
        self,
        x: torch.Tensor,
        cross: torch.Tensor,
        x_mask: torch.Tensor = None,
        cross_mask: torch.Tensor = None
    ):
        """
        Args:
            x: Decoder input (batch, seq_len, d_model)
            cross: Encoder output (batch, src_len, d_model)
            x_mask: Self-attention mask
            cross_mask: Cross-attention mask
        Returns:
            output: (batch, seq_len, d_model)
        """
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask)

        if self.norm is not None:
            x = self.norm(x)

        return x
