"""
Scale-aware embeddings for Scaleformer.

Key adaptations from the original paper:
  - **PositionalEmbedding_ScaleAware**: strides the sinusoidal table by the
    current scale so that positions stay semantically consistent across
    resolutions.
  - **TemporalEmbedding_ScaleAware**: appends a learnable 1/scale signal so
    the model can distinguish which scale it is operating at.
  - **ScaleAwareDataEmbedding**: combines token, positional, and temporal
    embeddings.  For the decoder it also adds a binary channel that marks
    whether each position is an observed *label* token or a *forecast* token.
"""

import math
from typing import Optional

import torch
import torch.nn as nn


# ──────────────────────────── Token Embedding ─────────────────────────────


class TokenEmbedding(nn.Module):
    """1-D convolution that maps raw features to *d_model* channels."""

    def __init__(self, c_in: int, d_model: int):
        """Create the circular 1D convolution that embeds the values.

        Args:
            c_in: Number of input channels.
            d_model: Model width.
        """
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        nn.init.kaiming_normal_(
            self.conv.weight, mode="fan_in", nonlinearity="leaky_relu"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed the values with a kernel-3 circular convolution over time.

        Args:
            x: Input ``(B, L, c_in)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        # x: (B, L, C)
        return self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B, L, d_model)


# ──────────────────── Scale-Aware Positional Embedding ────────────────────


class ScaleAwarePositionalEmbedding(nn.Module):
    """Sinusoidal positional encoding that is *strided* by the current scale.

    For a given ``scale`` the encoding picks positions
    ``scale, 2·scale, 3·scale, …`` from the pre-computed table so that
    neighbouring positions at a coarser scale correspond to *proportionally
    farther* entries – exactly as in the Scaleformer paper.
    """

    def __init__(self, d_model: int, max_len: int = 5000):
        """Precompute the fixed sinusoidal table.

        Args:
            d_model: Model width.
            max_len: Longest supported sequence.
        """
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor, scale: int = 1) -> torch.Tensor:
        """Return positional encodings strided by ``scale`` (positions ``scale, 2*scale, ...``).

        Args:
            x: Input ``(B, L, ...)`` (only its length is used).
            scale: Stride between the positions of consecutive steps.

        Returns:
            Tensor ``(1, L, d_model)``.
        """
        L = x.size(1)
        return self.pe[:, scale : L * scale + 1 : scale]  # (1, L, d_model)


# ──────────────────── Scale-Aware Temporal Embedding ──────────────────────


class ScaleAwareTemporalEmbedding(nn.Module):
    """Linear projection of time features with an extra 1/scale channel.

    This lets the model differentiate the current scale even when the raw
    temporal features are identical.
    """

    def __init__(self, d_model: int, n_time_features: int = 4):
        """Create the projection of the time features plus the scale channel.

        Args:
            d_model: Model width.
            n_time_features: Number of time features (one scale channel is added).
        """
        super().__init__()
        # +1 for the additional scale channel
        self.proj = nn.Linear(n_time_features + 1, d_model, bias=False)

    def forward(
        self, x_mark: torch.Tensor, scale: int = 1
    ) -> torch.Tensor:
        """
        Args:
            x_mark: (B, L, n_time_features)
            scale:  current integer scale.
        Returns:
            (B, L, d_model)
        """
        B, L, _ = x_mark.shape
        # Append a constant 1/scale - 0.5 feature (matches the reference)
        scale_feat = torch.full(
            (B, L, 1), 1.0 / scale - 0.5,
            device=x_mark.device, dtype=x_mark.dtype,
        )
        return self.proj(torch.cat([x_mark, scale_feat], dim=-1))


# ─────────────────── Scale-Aware Data Embedding ──────────────────────────


class ScaleAwareDataEmbedding(nn.Module):
    """Combines token + positional + temporal embeddings (all scale-aware).

    For the *decoder* (``is_decoder=True``) an extra input channel is
    concatenated to the raw features that indicates whether each time-step
    is a known label (0) or a forecast placeholder (0.5 at the first scale,
    1.0 at later scales).
    """

    def __init__(
        self,
        c_in: int,
        d_model: int,
        n_time_features: int = 4,
        dropout: float = 0.1,
        is_decoder: bool = False,
    ):
        """Create the token, positional and temporal embeddings.

        Args:
            c_in: Number of input channels.
            d_model: Model width.
            n_time_features: Number of time features.
            dropout: Dropout on the summed embedding.
            is_decoder: Add the extra "known label / placeholder" input channel.
        """
        super().__init__()
        self.is_decoder = is_decoder
        actual_c_in = c_in + 1 if is_decoder else c_in
        self.token_embed = TokenEmbedding(actual_c_in, d_model)
        self.pos_embed = ScaleAwarePositionalEmbedding(d_model)
        self.temp_embed = ScaleAwareTemporalEmbedding(d_model, n_time_features)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        x_mark: torch.Tensor,
        scale: int = 1,
        first_scale: int = 1,
        label_len_scaled: int = 0,
    ) -> torch.Tensor:
        """
        Args:
            x:          (B, L, C)  raw value features.
            x_mark:     (B, L, n_time_features)  temporal features.
            scale:      current scale.
            first_scale: coarsest scale.
            label_len_scaled: label_len // scale – length of the known part.
        """
        if self.is_decoder:
            # Append decoder indicator channel
            indicator = torch.ones(
                x.size(0), x.size(1), 1, device=x.device, dtype=x.dtype
            )
            indicator[:, :label_len_scaled, :] = 0.0
            if scale == first_scale:
                indicator[:, label_len_scaled:, :] = 0.5
            else:
                indicator[:, label_len_scaled:, :] = 1.0
            x = torch.cat([x, indicator], dim=-1)

        v = self.token_embed(x)
        p = self.pos_embed(x, scale)
        t = self.temp_embed(x_mark, scale)
        return self.dropout(v + p + t)
