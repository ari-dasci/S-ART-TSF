"""Encoder layers for Autoformer"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
from src.models.autoformer.decomp import series_decomp


class EncoderLayer(nn.Module):
    """
    Autoformer encoder layer with the progressive decomposition architecture
    """
    def __init__(
        self, 
        attention, 
        d_model, 
        d_ff=None, 
        moving_avg=25, 
        dropout=0.1, 
        activation="relu"
    ):
        """Initialize Autoformer encoder layer.

        Args:
            attention: Attention module (e.g. :class:`AutoCorrelationLayer`).
            d_model: Model dimensionality.
            d_ff: Feed-forward hidden dimension (default: ``4 * d_model``).
            moving_avg: Kernel size for series decomposition.
            dropout: Dropout rate.
            activation: Activation function name (``'relu'`` or ``'gelu'``).
        """
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1, bias=False)
        self.decomp1 = series_decomp(moving_avg)
        self.decomp2 = series_decomp(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        """
        Args:
            x: [batch_size, seq_len, d_model]
            attn_mask: Optional attention mask
            
        Returns:
            x: [batch_size, seq_len, d_model]
            attn: attention weights
        """
        new_x, attn = self.attention(
            x, x, x,
            attn_mask=attn_mask
        )
        x = x + self.dropout(new_x)
        x, _ = self.decomp1(x)
        
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        res, _ = self.decomp2(x + y)
        
        return res, attn


class Encoder(nn.Module):
    """
    Autoformer encoder
    """
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        """Initialize Autoformer encoder.

        Args:
            attn_layers: List of :class:`EncoderLayer` instances.
            conv_layers: Optional list of convolutional layers.
            norm_layer: Optional normalization layer.
        """
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        """
        Args:
            x: [batch_size, seq_len, d_model]
            attn_mask: Optional attention mask
            
        Returns:
            x: [batch_size, seq_len, d_model]
            attns: List of attention weights
        """
        attns = []
        if self.conv_layers is not None:
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                x, attn = attn_layer(x, attn_mask=attn_mask)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns
