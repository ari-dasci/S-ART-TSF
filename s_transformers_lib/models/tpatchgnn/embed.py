"""Embedding modules for t-PatchGNN."""

import math

import torch
import torch.nn as nn


class LearnableTimeEncoding(nn.Module):
    """
    Learnable time encoding: ``scale(t) || sin(periodic(t))``.

    Maps scalar timestamps ``(..., 1)`` to ``te_dim``-dimensional vectors.
    """

    def __init__(self, te_dim: int):
        """Create the linear and periodic projections of the time stamps.

        Args:
            te_dim: Output width (1 linear + ``te_dim - 1`` periodic components).
        """
        super().__init__()
        self.te_scale = nn.Linear(1, 1)
        self.te_periodic = nn.Linear(1, te_dim - 1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (..., 1) timestamps.
        Returns:
            (..., te_dim) time encoding.
        """
        out_scale = self.te_scale(t)
        out_periodic = torch.sin(self.te_periodic(t))
        return torch.cat([out_scale, out_periodic], dim=-1)


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512):
        """Precompute the fixed sinusoidal table.

        Args:
            d_model: Model width.
            max_len: Longest supported sequence.
        """
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            (B, L, d_model) with positional encoding added.
        """
        return x + self.pe[:, : x.size(1), :]
