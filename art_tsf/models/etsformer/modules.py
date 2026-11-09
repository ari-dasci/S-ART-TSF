"""
Modules for ETSformer.

Contains the embedding and feedforward modules.

Based on: https://github.com/salesforce/ETSformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ETSEmbedding(nn.Module):
    """1-D convolution embedding for raw time-series input."""

    def __init__(self, c_in: int, d_model: int, dropout: float = 0.1):
        """Create the causal convolution that embeds the input.

        Args:
            c_in: Number of input channels.
            d_model: Model width.
            dropout: Dropout probability.
        """
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=2,
            bias=False,
        )
        self.dropout = nn.Dropout(p=dropout)
        nn.init.kaiming_normal_(self.conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ``(B, T, C_in)``
        Returns:
            ``(B, T, d_model)``
        """
        # Conv1d expects (B, C, T)
        out = self.conv(x.permute(0, 2, 1))[..., :-2]
        return self.dropout(out.transpose(1, 2))


class Feedforward(nn.Module):
    """Position-wise feedforward with configurable activation."""

    def __init__(
        self,
        d_model: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "sigmoid",
    ):
        """Create the two bias-free linear layers.

        Args:
            d_model: Model width.
            dim_feedforward: Hidden width.
            dropout: Dropout probability.
            activation: Name of a ``torch.nn.functional`` activation (default ``"sigmoid"``).
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=False)
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=False)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = getattr(F, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ``linear2(dropout(activation(linear1(x))))`` and dropout.

        Args:
            x: Input ``(..., d_model)``.

        Returns:
            Tensor ``(..., d_model)``.
        """
        x = self.linear2(self.dropout1(self.activation(self.linear1(x))))
        return self.dropout2(x)
