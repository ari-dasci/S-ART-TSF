"""Time-feature engineering utilities for time-series Transformers.

This module provides:

* :data:`FREQ_MAP` — canonical mapping from frequency codes to the number of
  calendar features to extract.
* :func:`extract_time_features` — derive calendar columns from a
  ``pd.DatetimeIndex`` (month, day, weekday, hour, minute).
* :func:`cyclical_encode` — encode periodic integers as *(sin, cos)* pairs.
* :class:`Time2Vec` — learnable periodic time-embedding (``nn.Module``).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
#  Canonical frequency map
# --------------------------------------------------------------------------- #

FREQ_MAP: dict[str, int] = {
    "s": 6,  # second  → [month, day, weekday, hour, minute, second]
    "t": 5,  # minute  → [month, day, weekday, hour, minute]
    "h": 4,  # hourly  → [month, day, weekday, hour]
    "d": 3,  # daily   → [month, day, weekday]
    "b": 3,  # business day
    "w": 2,  # weekly  → [month, week-of-year]
    "m": 1,  # monthly → [month]
    "a": 1,  # annual  → [month]
}
"""Maps a pandas-style frequency code to the number of time features."""


# --------------------------------------------------------------------------- #
#  Calendar feature extraction
# --------------------------------------------------------------------------- #

def extract_time_features(
    dates: "np.ndarray | list",
    freq: str = "h",
) -> np.ndarray:
    """Extract calendar features from an array of datetime-like objects.

    The returned features are **normalised to roughly [-0.5, 0.5]** so they
    can be fed directly into a linear projection layer.

    Args:
        dates (array-like): 1-D sequence of ``datetime``-like objects (anything that
            ``pd.DatetimeIndex`` can wrap).
        freq (str): Frequency code (key in :data:`FREQ_MAP`).

    Returns:
        np.ndarray: Shape ``(len(dates), FREQ_MAP[freq])``, float32.
    """
    import pandas as pd

    idx = pd.DatetimeIndex(dates)
    freq = freq.lower()
    features: list[np.ndarray] = []

    # Always include month (normalised to ~[-0.5, 0.5])
    features.append((idx.month - 1) / 11.0 - 0.5)

    if freq in ("s", "t", "h", "d", "b"):
        features.append((idx.day - 1) / 30.0 - 0.5)
        features.append(idx.weekday / 6.0 - 0.5)

    if freq == "w":
        features.append(idx.isocalendar().week.to_numpy(dtype=np.float32) / 52.0 - 0.5)

    if freq in ("s", "t", "h"):
        features.append(idx.hour / 23.0 - 0.5)

    if freq in ("s", "t"):
        features.append(idx.minute / 59.0 - 0.5)

    if freq == "s":
        features.append(idx.second / 59.0 - 0.5)

    result = np.stack(features, axis=-1).astype(np.float32)
    return result


# --------------------------------------------------------------------------- #
#  Cyclical encoding
# --------------------------------------------------------------------------- #

def cyclical_encode(
    values: "np.ndarray | torch.Tensor",
    period: float,
) -> "tuple[np.ndarray, np.ndarray] | tuple[torch.Tensor, torch.Tensor]":
    """Encode periodic integer values as *(sin, cos)* pairs.

    Args:
        values (array-like): Integer or float values to encode (e.g. hour-of-day, month).
        period (float): The full period (e.g. 24 for hours, 12 for months).

    Returns:
        (sin, cos): Two arrays / tensors of the same shape as *values*.
    """
    if isinstance(values, torch.Tensor):
        angle = 2.0 * torch.pi * values.float() / period
        return torch.sin(angle), torch.cos(angle)

    values = np.asarray(values, dtype=np.float32)
    angle = 2.0 * np.pi * values / period
    return np.sin(angle), np.cos(angle)


# --------------------------------------------------------------------------- #
#  Time2Vec  (learnable periodic embedding)
# --------------------------------------------------------------------------- #

class Time2Vec(nn.Module):
    r"""Learnable periodic time-embedding (Kazemi et al., 2019).

    Maps a scalar time value ``t`` to a ``d_model``-dim vector:

    .. math::

        \text{Time2Vec}(t)[0]     &= \omega_0 t + \phi_0  \\
        \text{Time2Vec}(t)[i>0]   &= \sin(\omega_i t + \phi_i)

    Args:
        in_features (int): Number of raw time channels (e.g. 1 for a single timestamp, or
            ``FREQ_MAP[freq]`` for extracted calendar features).
        d_model (int): Output embedding size.
    """

    def __init__(self, in_features: int = 1, d_model: int = 64) -> None:
        """Create the linear and periodic projections; see the class docstring for the arguments."""
        super().__init__()
        self.d_model = d_model
        # Linear component (first element)
        self.w_linear = nn.Linear(in_features, 1)
        # Periodic components (remaining d_model-1 elements)
        if d_model > 1:
            self.w_periodic = nn.Linear(in_features, d_model - 1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Embed time values: one linear component and ``d_model - 1`` sinusoids.

        Args:
            t (Tensor): Shape ``(B, T, in_features)`` or ``(B, T)``.

        Returns:
            Tensor of shape ``(B, T, d_model)``.
        """
        if t.ndim == 2:
            t = t.unsqueeze(-1)

        linear_part = self.w_linear(t)  # (B, T, 1)

        if self.d_model > 1:
            periodic_part = torch.sin(self.w_periodic(t))  # (B, T, d_model-1)
            return torch.cat([linear_part, periodic_part], dim=-1)

        return linear_part
