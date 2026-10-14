"""Reversible Instance Normalization (RevIN) as a reusable ``nn.Module``.

Consolidates the RevIN implementations that appeared across multiple models
(PatchTST, Pathformer, Non-stationary Transformer, …) into one canonical
module.

Reference
---------
Kim, T. et al. *"Reversible Instance Normalization for Accurate Time-Series
Forecasting against Distribution Shift"*, ICLR 2022.
<https://openreview.net/forum?id=cGDAkQo1C0p>

Usage::

    revin = RevIN(num_features=7, affine=True)
    x_norm = revin(x, mode="norm")     # normalise before encoder
    out     = model(x_norm)
    y       = revin(out, mode="denorm") # restore original scale
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """Reversible Instance Normalization.

    Normalises each sample **per-channel** (last dim) across the temporal
    dimension(s), then reverses the transformation so the model output
    recovers the original scale.

    Args:
        num_features (int): Number of channels / variates (size of the last dimension).
        eps (float): Numerical stability constant.
        affine (bool): If ``True``, learns element-wise scale (``affine_weight``) and shift
            (``affine_bias``) applied after normalization.
        subtract_last (bool): If ``True``, subtract the *last* time-step value instead of the mean
            (useful for non-stationary series).
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = True,
        subtract_last: bool = False,
    ) -> None:
        """Create the affine parameters (if ``affine``); see the class docstring for the arguments."""
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last

        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

        # Runtime statistics (populated during ``mode='norm'``)
        self.mean: torch.Tensor
        self.last: torch.Tensor
        self.stdev: torch.Tensor

    # --------------------------------------------------------------------- #
    #  Forward
    # --------------------------------------------------------------------- #

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """Normalise or denormalise *x*.

        Args:
            x (Tensor): Shape ``(B, T, C)`` — or more generally ``(B, *, C)`` where ``*``
                is any number of temporal / spatial dimensions.
            mode (``"norm"`` | ``"denorm"``):

        Returns:
            Tensor of the same shape as *x*.:
        """
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        if mode == "denorm":
            return self._denormalize(x)
        raise ValueError(f"Invalid mode '{mode}'. Expected 'norm' or 'denorm'.")

    # --------------------------------------------------------------------- #
    #  Internal helpers
    # --------------------------------------------------------------------- #

    def _get_statistics(self, x: torch.Tensor) -> None:
        """Compute per-sample, per-channel mean/last and stdev."""
        # Reduce all dims except batch (0) and channel (-1).
        dim2reduce = tuple(range(1, x.ndim - 1))

        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = x.mean(dim=dim2reduce, keepdim=True).detach()

        self.stdev = torch.sqrt(
            x.var(dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Subtract the mean (or last value), divide by the std and apply the affine map."""
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean

        x = x / self.stdev

        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Invert :meth:`_normalize` with the statistics stored by the last ``'norm'`` call."""
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)

        x = x * self.stdev

        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x
