"""Embedding layers for the Vanilla Transformer model"""

import math
import torch
import torch.nn as nn

from ...data.time_features import FREQ_MAP


class PositionalEmbedding(nn.Module):
    """Sinusoidal positional encoding (non-trainable)."""

    def __init__(self, d_model: int, max_len: int = 5000):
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
        """Return the positional encodings for the length of ``x``.

        Args:
            x: Input ``(B, L, ...)`` (only its length is used).

        Returns:
            Tensor ``(1, L, d_model)``.
        """
        return self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):
    """Project raw input features to d_model via Conv1d."""

    def __init__(self, c_in: int, d_model: int):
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
        """Embed the values with a kernel-3 circular convolution over time.

        Args:
            x: Input ``(B, L, c_in)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        # x: (B, L, C) -> conv expects (B, C, L)
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class FixedEmbedding(nn.Module):
    """Fixed sinusoidal embedding for calendar features."""

    def __init__(self, c_in: int, d_model: int):
        """Create a frozen embedding table filled with sinusoids.

        Args:
            c_in: Number of categories.
            d_model: Model width.
        """
        super().__init__()
        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float()
            * -(math.log(10000.0) / d_model)
        ).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)
        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Look up the fixed sinusoidal vectors (no gradient).

        Args:
            x: Integer categories ``(...)``.

        Returns:
            Tensor ``(..., d_model)``.
        """
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    """Calendar-based temporal embedding (month, day, weekday, hour)."""

    def __init__(self, d_model: int, embed_type: str = "fixed", freq: str = "h"):
        """Create one embedding per calendar component.

        Args:
            d_model: Model width.
            embed_type: ``"fixed"`` for frozen sinusoidal tables, otherwise learned.
            freq: Data frequency; ``"t"`` adds a minute component.
        """
        super().__init__()
        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == "fixed" else nn.Embedding

        if freq == "t":
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sum the embeddings of month, day, weekday, hour (and minute).

        Args:
            x: Calendar marks ``(B, L, >=4)`` ordered month, day, weekday, hour[, minute].

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        x = x.long()
        minute_x = (
            self.minute_embed(x[:, :, 4]) if hasattr(self, "minute_embed") else 0.0
        )
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])
        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    """Continuous time-feature embedding via a linear layer."""

    def __init__(self, d_model: int, embed_type: str = "timeF", freq: str = "h"):
        """Create the linear embedding of the continuous time features.

        Args:
            d_model: Model width.
            embed_type: Unused (kept for a uniform signature).
            freq: Data frequency; sets the number of time features (``FREQ_MAP``).
        """
        super().__init__()
        d_inp = FREQ_MAP[freq]
        self.embed = nn.Linear(d_inp, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed the time features linearly.

        Args:
            x: Time features ``(B, L, n_time_features)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        return self.embed(x)


class DataEmbedding(nn.Module):
    """Combines token, positional, and temporal embeddings."""

    def __init__(
        self,
        c_in: int,
        d_model: int,
        embed_type: str = "fixed",
        freq: str = "h",
        dropout: float = 0.1,
    ):
        """Create the value, positional and temporal embeddings.

        Args:
            c_in: Number of input channels.
            d_model: Model width.
            embed_type: ``"timeF"`` for continuous time features, else calendar embeddings.
            freq: Data frequency.
            dropout: Dropout on the summed embedding.
        """
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)

        if embed_type == "timeF":
            self.temporal_embedding = TimeFeatureEmbedding(
                d_model=d_model, embed_type=embed_type, freq=freq
            )
        else:
            self.temporal_embedding = TemporalEmbedding(
                d_model=d_model, embed_type=embed_type, freq=freq
            )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor) -> torch.Tensor:
        """Sum the value, positional and (if ``x_mark`` is given) temporal embeddings.

        Args:
            x: Values ``(B, L, c_in)``.
            x_mark: Time marks ``(B, L, n_marks)``, or ``None``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            x = (
                self.value_embedding(x)
                + self.position_embedding(x)
                + self.temporal_embedding(x_mark)
            )
        return self.dropout(x)
