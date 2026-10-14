"""
Inverted embedding for iTransformer.

Instead of embedding time steps, iTransformer embeds each variate's
entire lookback window into a d_model-dimensional representation.

Input  ``(B, seq_len, N)``  →  permute  →  ``(B, N, seq_len)``
→  Linear(seq_len, d_model)  →  ``(B, N, d_model)``
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InvertedEmbedding(nn.Module):
    """
    Maps each variate's lookback window to a ``d_model``-dim token.

    Args:
        seq_len: Length of the input sequence (lookback window).
        d_model: Embedding dimension.
        dropout: Dropout probability.
    """

    def __init__(self, seq_len: int, d_model: int, dropout: float = 0.1):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.projection = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ``(B, seq_len, N)`` — raw multivariate input.

        Returns:
            ``(B, N, d_model)`` — one token per variate.
        """
        # (B, seq_len, N) → (B, N, seq_len) → (B, N, d_model)
        x = x.permute(0, 2, 1)
        x = self.projection(x)
        return self.dropout(x)
