"""Decoder layers for Autoformer"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
from src.models.autoformer.decomp import series_decomp


class DecoderLayer(nn.Module):
    """
    Autoformer decoder layer with the progressive decomposition architecture
    """
    def __init__(
        self,
        self_attention,
        cross_attention,
        d_model,
        c_out,
        d_ff=None,
        moving_avg=25,
        dropout=0.1,
        activation="relu"
    ):
        """Initialize Autoformer decoder layer.

        Args:
            self_attention: Self-attention module.
            cross_attention: Cross-attention module.
            d_model: Model dimensionality.
            c_out: Number of output channels.
            d_ff: Feed-forward hidden dimension (default: ``4 * d_model``).
            moving_avg: Kernel size for series decomposition.
            dropout: Dropout rate.
            activation: Activation function name (``'relu'`` or ``'gelu'``).
        """
        super(DecoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1, bias=False)
        self.decomp1 = series_decomp(moving_avg)
        self.decomp2 = series_decomp(moving_avg)
        self.decomp3 = series_decomp(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Conv1d(
            in_channels=d_model,
            out_channels=c_out,
            kernel_size=3,
            stride=1,
            padding=1,
            padding_mode='circular',
            bias=False
        )
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None):
        """
        Args:
            x: [batch_size, seq_len, d_model] - decoder input
            cross: [batch_size, seq_len_enc, d_model] - encoder output
            x_mask: Optional self-attention mask
            cross_mask: Optional cross-attention mask
            
        Returns:
            x: [batch_size, seq_len, d_model] - seasonal part
            residual_trend: [batch_size, seq_len, c_out] - trend part
        """
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask
        )[0])
        x, trend1 = self.decomp1(x)

        x = x + self.dropout(self.cross_attention(
            x, cross, cross,
            attn_mask=cross_mask
        )[0])
        x, trend2 = self.decomp2(x)

        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        x, trend3 = self.decomp3(x + y)

        residual_trend = trend1 + trend2 + trend3
        residual_trend = self.projection(residual_trend.permute(0, 2, 1)).transpose(1, 2)

        return x, residual_trend


class Decoder(nn.Module):
    """
    Autoformer decoder
    """
    def __init__(self, layers, norm_layer=None, projection=None):
        """Initialize Autoformer decoder.

        Args:
            layers: List of :class:`DecoderLayer` instances.
            norm_layer: Optional normalization layer.
            projection: Optional output projection layer.
        """
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross, x_mask=None, cross_mask=None, trend=None):
        """
        Args:
            x: [batch_size, seq_len, d_model] - decoder input
            cross: [batch_size, seq_len_enc, d_model] - encoder output
            x_mask: Optional self-attention mask
            cross_mask: Optional cross-attention mask
            trend: [batch_size, seq_len, c_out] - initial trend
            
        Returns:
            x: [batch_size, seq_len, d_model] - seasonal part
            trend: [batch_size, seq_len, c_out] - accumulated trend
        """
        for layer in self.layers:
            x, residual_trend = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask)
            trend = trend + residual_trend

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)

        return x, trend
