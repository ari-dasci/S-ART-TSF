"""Embedding modules for Quatformer."""

import math

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """1-D causal convolution for value embedding."""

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
        """Embed the values with a kernel-3 circular convolution over time.

        Args:
            x: Input ``(B, L, c_in)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class TimeFeatureEmbedding(nn.Module):
    """Linear projection of continuous time features."""

    freq_map = {"h": 4, "t": 5, "s": 6, "m": 1, "a": 1, "w": 2, "d": 3, "b": 3}

    def __init__(self, d_model: int, freq: str = "h") -> None:
        """Create the linear embedding of the continuous time features.

        Args:
            d_model: Model width.
            freq: Data frequency; sets the number of time features.
        """
        super().__init__()
        d_inp = self.freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed the time features linearly.

        Args:
            x: Time features ``(B, L, n_time_features)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        return self.embed(x)


class FixedEmbedding(nn.Module):
    """Sinusoidal (non-learnable) embedding for calendar features."""

    def __init__(self, c_in: int, d_model: int) -> None:
        """Create a frozen embedding table filled with sinusoids.

        Args:
            c_in: Number of categories.
            d_model: Model width.
        """
        super().__init__()
        w = torch.zeros(c_in, d_model).float()
        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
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
    """Calendar-component embedding (month, day, weekday, hour, [minute])."""

    def __init__(
        self, d_model: int, embed_type: str = "fixed", freq: str = "h"
    ) -> None:
        """Create one embedding per calendar component.

        Args:
            d_model: Model width.
            embed_type: ``"fixed"`` for frozen sinusoidal tables, otherwise learned.
            freq: Data frequency; ``"t"`` adds a minute component.
        """
        super().__init__()
        Embed = FixedEmbedding if embed_type == "fixed" else nn.Embedding
        self.hour_embed = Embed(24, d_model)
        self.weekday_embed = Embed(7, d_model)
        self.day_embed = Embed(32, d_model)
        self.month_embed = Embed(13, d_model)
        if freq == "t":
            self.minute_embed = Embed(4, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sum the embeddings of month, day, weekday, hour (and minute).

        Args:
            x: Calendar marks ``(B, L, >=4)`` ordered month, day, weekday, hour[, minute].

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(self, "minute_embed") else 0.0
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])
        return hour_x + weekday_x + day_x + month_x + minute_x


class DataEmbeddingWithoutPosition(nn.Module):
    """Token + temporal embedding (no positional encoding), as used by
    Quatformer which relies on quaternion rotation for position info."""

    def __init__(
        self,
        c_in: int,
        d_model: int,
        embed_type: str = "fixed",
        freq: str = "h",
        dropout: float = 0.1,
    ) -> None:
        """Create the value and temporal embeddings.

        Args:
            c_in: Number of input channels.
            d_model: Model width.
            embed_type: ``"timeF"`` for continuous time features, else calendar embeddings.
            freq: Data frequency.
            dropout: Dropout on the summed embedding.
        """
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        if embed_type != "timeF":
            self.temporal_embedding = TemporalEmbedding(
                d_model=d_model, embed_type=embed_type, freq=freq,
            )
        else:
            self.temporal_embedding = TimeFeatureEmbedding(
                d_model=d_model, freq=freq,
            )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor) -> torch.Tensor:
        """Sum the value and temporal embeddings and apply dropout.

        Args:
            x: Values ``(B, L, c_in)``.
            x_mark: Time marks ``(B, L, n_marks)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        return self.dropout(
            self.value_embedding(x) + self.temporal_embedding(x_mark)
        )
