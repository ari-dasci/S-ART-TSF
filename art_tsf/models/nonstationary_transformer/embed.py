"""Embedding layers for Non-stationary Transformer."""

import math
import torch
import torch.nn as nn

from ...data.time_features import FREQ_MAP


class PositionalEmbedding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        """Precompute the fixed sinusoidal table.

        Args:
            d_model: Model width.
            max_len: Longest supported sequence.
        """
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        ).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return positional encoding for sequence length of *x*.

        Args:
            x: (B, L, ...)
        Returns:
            (1, L, d_model)
        """
        return self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):
    """1-D convolution token embedding."""

    def __init__(self, c_in: int, d_model: int) -> None:
        """Create the circular 1D convolution that embeds the values.

        Args:
            c_in: Number of input channels.
            d_model: Model width.
        """
        super().__init__()
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, C)
        Returns:
            (B, L, d_model)
        """
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class TimeFeatureEmbedding(nn.Module):
    """Linear projection of continuous time features."""

    def __init__(self, d_model: int, freq: str = "h") -> None:
        """Create the linear embedding of the time features.

        Args:
            d_model: Model width.
            freq: Data frequency; sets the number of time features (``FREQ_MAP``).
        """
        super().__init__()
        d_inp = FREQ_MAP[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed the time features linearly.

        Args:
            x: Time features ``(B, T, n_time_features)``.

        Returns:
            Tensor ``(B, T, d_model)``.
        """
        return self.embed(x)


class DataEmbedding(nn.Module):
    """Token + positional + temporal embedding."""

    def __init__(
        self,
        c_in: int,
        d_model: int,
        freq: str = "h",
        dropout: float = 0.1,
    ) -> None:
        """Create the value, positional and time-feature embeddings.

        Args:
            c_in: Number of input channels.
            d_model: Model width.
            freq: Data frequency (number of time features).
            dropout: Dropout on the summed embedding.
        """
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TimeFeatureEmbedding(d_model=d_model, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, C) value features.
            x_mark: (B, L, T) time features.
        Returns:
            (B, L, d_model)
        """
        out = (
            self.value_embedding(x)
            + self.temporal_embedding(x_mark)
            + self.position_embedding(x)
        )
        return self.dropout(out)
