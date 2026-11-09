"""Embedding layers for Autoformer"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional
import math

from ...data.time_features import FREQ_MAP


class PositionalEmbedding(nn.Module):
    """Standard positional embedding"""
    def __init__(self, d_model, max_len=5000):
        """Initialize sinusoidal positional embedding.

        Args:
            d_model: Model dimensionality.
            max_len: Maximum sequence length supported.
        """
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """Return the positional encodings for the length of ``x``.

        Args:
            x: Input ``(B, L, ...)`` (only its length is used).

        Returns:
            Tensor ``(1, L, d_model)``.
        """
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    """Token embedding using Conv1d"""
    def __init__(self, c_in, d_model):
        """Initialize 1-D convolution token embedding.

        Args:
            c_in: Number of input channels.
            d_model: Model dimensionality (output channels).
        """
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in, 
            out_channels=d_model,
            kernel_size=3, 
            padding=padding, 
            padding_mode='circular', 
            bias=False
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        """Project the input channels to ``d_model`` with a 1D convolution over time.

        Args:
            x: Input ``(B, L, c_in)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    """Fixed positional embedding"""
    def __init__(self, c_in, d_model):
        """Initialize fixed (non-trainable) sinusoidal embedding.

        Args:
            c_in: Number of input categories.
            d_model: Embedding dimensionality.
        """
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        """Look up the fixed embeddings of integer indices (no gradient).

        Args:
            x: Integer indices ``(...)``.

        Returns:
            Tensor ``(..., d_model)``.
        """
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    """Temporal embedding for time features"""
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        """Initialize temporal embedding for calendar features.

        Args:
            d_model: Embedding dimensionality.
            embed_type: ``'fixed'`` for non-trainable, otherwise trainable.
            freq: Frequency granularity (``'h'``, ``'t'``, ``'d'``, etc.).
        """
        super(TemporalEmbedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        """Sum the hour, weekday, day and month embeddings (and minute, if present).

        Args:
            x: Calendar marks ``(B, L, >=4)`` ordered month, day, weekday, hour[, minute].

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        x = x.long()

        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    """Time feature embedding using linear projection"""
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        """Initialize linear time-feature embedding.

        Args:
            d_model: Output embedding dimensionality.
            embed_type: Embedding type identifier.
            freq: Frequency granularity determining input dimension.
        """
        super(TimeFeatureEmbedding, self).__init__()

        d_inp = FREQ_MAP[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x):
        """Project the time features to ``d_model``.

        Args:
            x: Time features ``(B, L, n_time_features)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        return self.embed(x)


class DataEmbedding_wo_pos(nn.Module):
    """
    Data embedding WITHOUT positional encoding
    This is used in Autoformer as the series-wise connection inherently contains sequential information
    """
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        """Initialize data embedding without positional encoding.

        Args:
            c_in: Number of input channels.
            d_model: Model dimensionality.
            embed_type: Type of temporal embedding (``'fixed'``, ``'timeF'``, etc.).
            freq: Frequency granularity for temporal embedding.
            dropout: Dropout rate.
        """
        super(DataEmbedding_wo_pos, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type, freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        """
        Args:
            x: [batch_size, seq_len, c_in]
            x_mark: Optional[batch_size, seq_len, d_mark] - time features
        Returns:
            embedded: [batch_size, seq_len, d_model]
        """
        if x_mark is None:
            return self.dropout(self.value_embedding(x))
        else:
            return self.dropout(self.value_embedding(x) + self.temporal_embedding(x_mark))
