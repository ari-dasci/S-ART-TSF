"""
ETSformer decoder.

The decoder receives the per-layer growth and season components from
the encoder and produces the final prediction horizon.

* **Growth** is projected into the future via a learnable *damping factor*.
* **Season** is already extrapolated to ``seq_len + pred_len`` by the
  Fourier layer; the decoder simply slices the last ``pred_len`` steps.

Based on: https://github.com/salesforce/ETSformer
Paper: https://arxiv.org/abs/2202.01381
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from einops import repeat


# ======================================================================
# Damping layer
# ======================================================================

class DampingLayer(nn.Module):
    """Applies learnable exponential damping to project growth forward.

    Each head learns a damping factor ``phi in (0, 1)`` so that
    step *h* into the future is scaled by ``sum_{i=1}^{h} phi^i``.

    Args:
        pred_len: Prediction horizon.
        nhead: Number of heads.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        pred_len: int,
        nhead: int,
        dropout: float = 0.1,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.pred_len = pred_len
        self.nhead = nhead
        self._damping_factor = nn.Parameter(torch.randn(1, nhead))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x: Last growth step ``(B, 1, d_model)``.
        Returns:
            damped: ``(B, pred_len, d_model)``
            damping_factors: ``(pred_len, nhead)``
        """
        x = repeat(x, "b 1 d -> b t d", t=self.pred_len)
        b, t, d = x.shape

        powers = torch.arange(self.pred_len, device=self._damping_factor.device) + 1
        powers = powers.view(self.pred_len, 1)
        damping_factors = self.damping_factor ** powers
        damping_factors = damping_factors.cumsum(dim=0)  # (pred_len, nhead)

        x = x.view(b, t, self.nhead, -1)
        x = self.dropout(x) * damping_factors.unsqueeze(-1)
        x = x.view(b, t, d)

        return x, damping_factors

    @property
    def damping_factor(self) -> torch.Tensor:
        """Damping coefficient ``phi`` constrained to (0, 1)."""
        return torch.sigmoid(self._damping_factor)


# ======================================================================
# Decoder layer & Decoder
# ======================================================================

class DecoderLayer(nn.Module):
    """Single ETSformer decoder block.

    Projects one encoder layer's growth and season into the
    prediction horizon.

    Args:
        d_model: Model dimension.
        nhead: Number of attention heads.
        c_out: Number of output channels.
        pred_len: Prediction horizon.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        c_out: int,
        pred_len: int,
        dropout: float = 0.1,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.c_out = c_out
        self.pred_len = pred_len

        self.growth_damping = DampingLayer(pred_len, nhead, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)

    def forward(
        self,
        growth: torch.Tensor,
        season: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Args:
            growth: ``(B, T+1, d_model)`` — growth from encoder.
            season: ``(B, T + pred_len, d_model)`` — extrapolated season.
        Returns:
            growth_horizon: ``(B, pred_len, d_model)``
            season_horizon: ``(B, pred_len, d_model)``
            growth_damping: ``(pred_len, nhead)`` or ``None``
        """
        growth_horizon, growth_damping = self.growth_damping(growth[:, -1:])
        growth_horizon = self.dropout1(growth_horizon)

        seasonal_horizon = season[:, -self.pred_len :]

        return growth_horizon, seasonal_horizon, growth_damping


class Decoder(nn.Module):
    """Stack of :class:`DecoderLayer` blocks.

    Aggregates growth and season horizons across layers and projects
    from ``d_model`` to ``c_out``.
    """

    def __init__(self, layers: List[DecoderLayer]):
        """Stack the decoder layers and add the output projection.

        Args:
            layers: Decoder layers (all with the same ``d_model``, ``c_out``,
                ``pred_len`` and ``nhead``).
        """
        super().__init__()
        self.d_model = layers[0].d_model
        self.c_out = layers[0].c_out
        self.pred_len = layers[0].pred_len
        self.nhead = layers[0].nhead

        self.layers = nn.ModuleList(layers)
        self.pred = nn.Linear(self.d_model, self.c_out)

    def forward(
        self,
        growths: List[torch.Tensor],
        seasons: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, List]:
        """
        Args:
            growths: Per-layer growth tensors from the encoder.
            seasons: Per-layer season tensors from the encoder.
        Returns:
            growth_pred: ``(B, pred_len, c_out)``
            season_pred: ``(B, pred_len, c_out)``
            growth_dampings: List of damping factors per layer.
        """
        growth_repr: List[torch.Tensor] = []
        season_repr: List[torch.Tensor] = []
        growth_dampings: List = []

        for idx, layer in enumerate(self.layers):
            growth_horizon, season_horizon, growth_damping = layer(
                growths[idx], seasons[idx]
            )
            growth_repr.append(growth_horizon)
            season_repr.append(season_horizon)
            growth_dampings.append(growth_damping)

        growth_repr_sum = sum(growth_repr)
        season_repr_sum = sum(season_repr)

        return (
            self.pred(growth_repr_sum),
            self.pred(season_repr_sum),
            growth_dampings,
        )
