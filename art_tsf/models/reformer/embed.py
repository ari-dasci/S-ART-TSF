"""Embedding layers for the Reformer model."""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 5000):
        """Precompute the fixed sinusoidal table.

        Args:
            d_model: Model width.
            max_len: Longest supported sequence.
        """
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the sinusoidal positional encoding to ``x``.

        Args:
            x: Input ``(B, L, D)``.

        Returns:
            Tensor ``(B, L, D)``.
        """
        return x + self.pe[:, :x.size(1)]


class DataEmbedding(nn.Module):
    """Continuous value embedding with positional encoding for time series."""

    def __init__(self, c_in: int, d_model: int, dropout: float = 0.1):
        """Create the linear value embedding and the positional encoding.

        Args:
            c_in: Number of input channels.
            d_model: Model width.
            dropout: Dropout on the embedding.
        """
        super().__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.position_encoding = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, C) raw input time series
        Returns:
            (B, L, d_model) embedded representation
        """
        x = self.value_embedding(x)
        x = self.position_encoding(x)
        return self.dropout(x)
