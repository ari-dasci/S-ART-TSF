"""
Dimension-Segment-Wise (DSW) Embedding for Crossformer.

The DSW embedding splits each univariate dimension of the multivariate
time series into fixed-length segments and projects each segment to a
``d_model``-dimensional representation independently.

Input shape:  ``[B, T, D]``  (batch, time, variates)
Output shape: ``[B, D, seg_num, d_model]``

Based on: https://github.com/Thinklab-SJTU/Crossformer
"""

from __future__ import annotations

import torch
from torch import nn


class DSWEmbedding(nn.Module):
    """Dimension-Segment-Wise Embedding.

    Each of the ``D`` input dimensions is independently segmented into
    non-overlapping windows of length ``seg_len`` and linearly projected
    to ``d_model``.

    Args:
        seg_len: Segment length.
        d_model: Model hidden dimension.
    """

    def __init__(self, seg_len: int, d_model: int):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.seg_len = seg_len
        self.linear = nn.Linear(seg_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor ``[B, T_padded, D]`` where ``T_padded`` is
                divisible by ``seg_len``.

        Returns:
            Embedded tensor ``[B, D, seg_num, d_model]``.
        """
        batch, ts_len, ts_dim = x.shape
        seg_num = ts_len // self.seg_len

        # [B, T, D] → [B, seg_num, seg_len, D]
        x = x.view(batch, seg_num, self.seg_len, ts_dim)
        # → [B, D, seg_num, seg_len]
        x = x.permute(0, 3, 1, 2)
        # → [B*D*seg_num, seg_len]
        x = x.reshape(-1, self.seg_len)
        # Linear project → [B*D*seg_num, d_model]
        x = self.linear(x)
        # → [B, D, seg_num, d_model]
        x = x.view(batch, ts_dim, seg_num, -1)
        return x
