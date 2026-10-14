"""
Exponential Smoothing Attention for ETSformer.

Implements the core Exponential Smoothing mechanism that replaces
standard self-attention.  Uses FFT-based convolution for efficient
computation of the exponentially weighted moving averages.

Based on: https://github.com/salesforce/ETSformer
Paper: https://arxiv.org/abs/2202.01381
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.fft as fft
from einops import rearrange
from scipy.fftpack import next_fast_len


def conv1d_fft(
    f: torch.Tensor,
    g: torch.Tensor,
    dim: int = -1,
) -> torch.Tensor:
    """Compute 1-D convolution via FFT (fast for long sequences).

    The result has the same length as *f* along *dim*.
    """
    N = f.size(dim)
    M = g.size(dim)

    fast_len = next_fast_len(N + M - 1)

    F_f = fft.rfft(f, fast_len, dim=dim)
    F_g = fft.rfft(g, fast_len, dim=dim)

    F_fg = F_f * F_g.conj()
    out = fft.irfft(F_fg, fast_len, dim=dim)
    out = out.roll((-1,), dims=(dim,))

    idx = torch.arange(fast_len - N, fast_len, device=out.device)
    out = out.index_select(dim, idx)

    return out


class ExponentialSmoothing(nn.Module):
    """Learnable exponential smoothing over the temporal axis.

    Each attention head independently learns a smoothing weight
    ``alpha in (0, 1)`` via a sigmoid-parameterised scalar.

    When ``aux=True`` an auxiliary stream (used by the Level layer)
    is also smoothed with a derived weight.

    Args:
        dim: Per-head feature dimension.
        nhead: Number of heads.
        dropout: Dropout probability applied to values before smoothing.
        aux: If ``True``, enable auxiliary value stream for the level layer.
    """

    def __init__(
        self,
        dim: int,
        nhead: int,
        dropout: float = 0.1,
        aux: bool = False,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self._smoothing_weight = nn.Parameter(torch.randn(nhead, 1))
        self.v0 = nn.Parameter(torch.randn(1, 1, nhead, dim))
        self.dropout = nn.Dropout(dropout)
        if aux:
            self.aux_dropout = nn.Dropout(dropout)

    def forward(
        self,
        values: torch.Tensor,
        aux_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            values: ``(B, T, nhead, dim)``
            aux_values: Optional ``(B, T, nhead, dim)``
        Returns:
            ``(B, T, nhead, dim)``
        """
        b, t, h, d = values.shape

        init_weight, weight = self.get_exponential_weight(t, values.device)
        output = conv1d_fft(self.dropout(values), weight, dim=1)
        output = init_weight * self.v0 + output

        if aux_values is not None:
            aux_weight = weight / (1 - self.weight) * self.weight
            aux_output = conv1d_fft(self.aux_dropout(aux_values), aux_weight, dim=1)
            output = output + aux_output

        return output

    def get_exponential_weight(
        self, T: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the causal exponential smoothing kernel.

        Returns:
            init_weight: ``(1, T, nhead, 1)`` — ``alpha^{t+1}``
            weight: ``(1, T, nhead, 1)`` — ``(1-alpha) * alpha^{T-1-t}``
        """
        powers = torch.arange(T, dtype=torch.float, device=device)
        w = self.weight  # (nhead, 1) in (0, 1)

        # (1 - alpha) * alpha^{T-1, T-2, ..., 0}
        weight = (1 - w) * (w ** torch.flip(powers, dims=(0,)))
        # alpha^{1, 2, ..., T}
        init_weight = w ** (powers + 1)

        return (
            rearrange(init_weight, "h t -> 1 t h 1"),
            rearrange(weight, "h t -> 1 t h 1"),
        )

    @property
    def weight(self) -> torch.Tensor:
        """Smoothing coefficient ``alpha`` constrained to (0, 1)."""
        return torch.sigmoid(self._smoothing_weight)
