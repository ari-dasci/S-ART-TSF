"""
ETSformer encoder.

The encoder decomposes the input sequence into three learnable
components per layer:

* **Growth** — captured by Exponential Smoothing Attention (ESA).
* **Season** — captured by Frequency Attention (FA / Fourier layer).
* **Level** — updated via an auxiliary exponential smoothing step.

Based on: https://github.com/salesforce/ETSformer
Paper: https://arxiv.org/abs/2202.01381
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.fft as fft
from einops import rearrange, reduce, repeat

from .modules import Feedforward
from .exponential_smoothing import ExponentialSmoothing


# ======================================================================
# Growth layer (Exponential Smoothing Attention)
# ======================================================================

class GrowthLayer(nn.Module):
    """Captures the *growth* (trend) component via exponential smoothing.

    Projects input to multi-head space, computes first differences,
    and applies learnable exponential smoothing.

    Args:
        d_model: Model dimension.
        nhead: Number of attention heads.
        d_head: Per-head dimension (default ``d_model // nhead``).
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_head: int | None = None,
        dropout: float = 0.1,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.d_head = d_head or (d_model // nhead)
        self.d_model = d_model
        self.nhead = nhead

        assert self.d_head * self.nhead == self.d_model, (
            "d_model must be divisible by nhead"
        )

        self.z0 = nn.Parameter(torch.randn(self.nhead, self.d_head))
        self.in_proj = nn.Linear(self.d_model, self.d_head * self.nhead)
        self.es = ExponentialSmoothing(self.d_head, self.nhead, dropout=dropout)
        self.out_proj = nn.Linear(self.d_head * self.nhead, self.d_model)

    def forward(
        self, inputs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            inputs: ``(B, T, d_model)``
        Returns:
            output: ``(B, T+1, d_model)``  (one extra step from the prepended z0)
            growth_attn: Exponential weight kernel ``(1, T, nhead, 1)`` or ``None``
        """
        b, t, d = inputs.shape
        values = self.in_proj(inputs).view(b, t, self.nhead, -1)

        # Prepend z0 then take differences → (B, T, H, D)
        values = torch.cat(
            [repeat(self.z0, "h d -> b 1 h d", b=b), values], dim=1
        )
        values = values[:, 1:] - values[:, :-1]

        out = self.es(values)

        # Prepend v0 so output has length T+1
        out = torch.cat(
            [repeat(self.es.v0, "1 1 h d -> b 1 h d", b=b), out], dim=1
        )
        out = rearrange(out, "b t h d -> b t (h d)")
        out = self.out_proj(out)

        growth_attn = self.es.get_exponential_weight(t, inputs.device)[1]
        return out, growth_attn


# ======================================================================
# Fourier layer (Frequency Attention)
# ======================================================================

class FourierLayer(nn.Module):
    """Captures the *seasonal* component in the frequency domain.

    Selects the top-K dominant frequencies via FFT, then extrapolates
    them to ``seq_len + pred_len`` for the decoder.

    Args:
        d_model: Model dimension.
        pred_len: Prediction horizon.
        k: Number of top frequencies to retain.
        low_freq: Index of the lowest frequency to consider (skip DC).
    """

    def __init__(
        self,
        d_model: int,
        pred_len: int,
        k: int | None = None,
        low_freq: int = 1,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len
        self.k = k
        self.low_freq = low_freq

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, None]:
        """
        Args:
            x: ``(B, T, d_model)``
        Returns:
            extrapolated: ``(B, T + pred_len, d_model)``
            attn: ``None`` (placeholder for interface compatibility)
        """
        b, t, d = x.shape
        x_freq = fft.rfft(x, dim=1)

        if t % 2 == 0:
            x_freq = x_freq[:, self.low_freq:-1]
            f = fft.rfftfreq(t, device=x.device)[self.low_freq:-1]
        else:
            x_freq = x_freq[:, self.low_freq:]
            f = fft.rfftfreq(t, device=x.device)[self.low_freq:]

        x_freq, index_tuple = self._topk_freq(x_freq)
        f = repeat(f, "f -> b f d", b=x_freq.size(0), d=x_freq.size(2))
        f = rearrange(f[index_tuple], "b f d -> b f () d")

        return self._extrapolate(x_freq, f, t), None

    # ------------------------------------------------------------------

    def _extrapolate(
        self,
        x_freq: torch.Tensor,
        f: torch.Tensor,
        t: int,
    ) -> torch.Tensor:
        """Reconstruct time-domain signal for ``t + pred_len`` steps."""
        x_freq = torch.cat([x_freq, x_freq.conj()], dim=1)
        f = torch.cat([f, -f], dim=1)

        t_val = rearrange(
            torch.arange(t + self.pred_len, dtype=torch.float, device=x_freq.device),
            "t -> () () t ()",
        )

        amp = rearrange(x_freq.abs() / t, "b f d -> b f () d")
        phase = rearrange(x_freq.angle(), "b f d -> b f () d")

        x_time = amp * torch.cos(2 * math.pi * f * t_val + phase)
        return reduce(x_time, "b f t d -> b t d", "sum")

    def _topk_freq(
        self, x_freq: torch.Tensor
    ) -> Tuple[torch.Tensor, tuple]:
        """Select top-K frequencies per (batch, feature) pair."""
        values, indices = torch.topk(
            x_freq.abs(), self.k, dim=1, largest=True, sorted=True
        )
        mesh_a, mesh_b = torch.meshgrid(
            torch.arange(x_freq.size(0), device=x_freq.device),
            torch.arange(x_freq.size(2), device=x_freq.device),
            indexing="ij",
        )
        index_tuple = (mesh_a.unsqueeze(1), indices, mesh_b.unsqueeze(1))
        x_freq = x_freq[index_tuple]
        return x_freq, index_tuple


# ======================================================================
# Level layer
# ======================================================================

class LevelLayer(nn.Module):
    """Updates the *level* component via exponential smoothing.

    Both growth and seasonality are projected to ``c_out`` and used
    as auxiliary signals when smoothing the level.

    Args:
        d_model: Model dimension.
        c_out: Number of output channels (= number of ES heads).
        dropout: Dropout probability.
    """

    def __init__(self, d_model: int, c_out: int, dropout: float = 0.1):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.d_model = d_model
        self.c_out = c_out

        self.es = ExponentialSmoothing(1, self.c_out, dropout=dropout, aux=True)
        self.growth_pred = nn.Linear(self.d_model, self.c_out)
        self.season_pred = nn.Linear(self.d_model, self.c_out)

    def forward(
        self,
        level: torch.Tensor,
        growth: torch.Tensor,
        season: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            level: ``(B, T, c_out)``  — raw input projected to c_out
            growth: ``(B, T, d_model)``
            season: ``(B, T, d_model)``
        Returns:
            ``(B, T, c_out)``
        """
        b, t, _ = level.shape
        growth = self.growth_pred(growth).view(b, t, self.c_out, 1)
        season = self.season_pred(season).view(b, t, self.c_out, 1)
        level = level.view(b, t, self.c_out, 1)
        out = self.es(level - season, aux_values=growth)
        out = rearrange(out, "b t h d -> b t (h d)")
        return out


# ======================================================================
# Encoder layer & Encoder
# ======================================================================

class EncoderLayer(nn.Module):
    """Single ETSformer encoder block.

    Applies Growth → Season → Level decomposition followed by
    feedforward residual processing.

    Args:
        d_model: Model dimension.
        nhead: Number of attention heads.
        c_out: Output channels.
        seq_len: Input sequence length.
        pred_len: Prediction horizon (needed by FourierLayer).
        k: Top-K frequencies.
        dim_feedforward: Hidden dimension in the FFN.
        dropout: Dropout probability.
        activation: FFN activation function name.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        c_out: int,
        seq_len: int,
        pred_len: int,
        k: int,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        activation: str = "sigmoid",
        layer_norm_eps: float = 1e-5,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.c_out = c_out
        self.seq_len = seq_len
        self.pred_len = pred_len
        dim_feedforward = dim_feedforward or 4 * d_model
        self.dim_feedforward = dim_feedforward

        self.growth_layer = GrowthLayer(d_model, nhead, dropout=dropout)
        self.seasonal_layer = FourierLayer(d_model, pred_len, k=k)
        self.level_layer = LevelLayer(d_model, c_out, dropout=dropout)

        self.ff = Feedforward(d_model, dim_feedforward, dropout=dropout, activation=activation)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        res: torch.Tensor,
        level: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """
        Args:
            res: Residual representation ``(B, T, d_model)``.
            level: Level component ``(B, T, c_out)``.
        Returns:
            res, level, growth, season, season_attn, growth_attn
        """
        season, season_attn = self._season_block(res)
        # Remove the extrapolated future steps from the residual path
        res = res - season[:, : -self.pred_len]

        growth, growth_attn = self._growth_block(res)
        # growth has length T+1 due to prepended z0; take [1:]
        res = self.norm1(res - growth[:, 1:])
        res = self.norm2(res + self.ff(res))

        level = self.level_layer(level, growth[:, :-1], season[:, : -self.pred_len])

        return res, level, growth, season, season_attn, growth_attn

    def _growth_block(self, x: torch.Tensor):
        """Apply the growth (exponential-smoothing attention) layer and dropout.

        Args:
            x: Residual ``(B, T, d_model)``.

        Returns:
            ``(growth, growth_attn)``.
        """
        x, growth_attn = self.growth_layer(x)
        return self.dropout1(x), growth_attn

    def _season_block(self, x: torch.Tensor):
        """Apply the seasonal (Fourier) layer and dropout.

        Args:
            x: Residual ``(B, T, d_model)``.

        Returns:
            ``(season, season_attn)``.
        """
        x, season_attn = self.seasonal_layer(x)
        return self.dropout2(x), season_attn


class Encoder(nn.Module):
    """Stack of :class:`EncoderLayer` blocks."""

    def __init__(self, layers: List[EncoderLayer]):
        """Store the encoder layers.

        Args:
            layers: Encoder layers, applied in order.
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(
        self,
        res: torch.Tensor,
        level: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> Tuple[
        torch.Tensor,
        List[torch.Tensor],
        List[torch.Tensor],
        List,
        List,
    ]:
        """Run every encoder layer, collecting growth and season components.

        Args:
            res: Embedded residual ``(B, T, d_model)``.
            level: Raw input series ``(B, T, C)`` (the level component).
            attn_mask: Passed to every layer.

        Returns:
            ``(level, growths, seasons, season_attns, growth_attns)``, the lists
            holding one entry per layer.
        """
        growths: List[torch.Tensor] = []
        seasons: List[torch.Tensor] = []
        season_attns: List = []
        growth_attns: List = []

        for layer in self.layers:
            res, level, growth, season, season_attn, growth_attn = layer(
                res, level, attn_mask=attn_mask
            )
            growths.append(growth)
            seasons.append(season)
            season_attns.append(season_attn)
            growth_attns.append(growth_attn)

        return level, growths, seasons, season_attns, growth_attns
