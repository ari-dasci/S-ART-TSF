"""Building blocks for Chronos-2."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import Chronos2TimeSelfAttention, Chronos2GroupSelfAttention


class Chronos2ResidualBlock(nn.Module):
    """Simple residual MLP block used in patch embeddings."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden = nn.Linear(in_dim, hidden_dim)
        self.residual = nn.Linear(in_dim, out_dim)
        self.output = nn.Linear(hidden_dim, out_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.activation(self.hidden(x))
        h = self.dropout(h)
        return self.output(h) + self.residual(x)


class Chronos2Patcher(nn.Module):
    """1D patching for context and optional covariates."""

    def __init__(self, patch_size: int, stride: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L)

        Returns:
            patches: (B, N, patch_size)
        """
        if x.ndim != 2:
            raise ValueError("x must have shape (batch, length)")
        if x.shape[1] < self.patch_size:
            pad = self.patch_size - x.shape[1]
            x = nn.functional.pad(x, (pad, 0))
        return x.unfold(dimension=-1, size=self.patch_size, step=self.stride)


class Chronos2EncoderBlock(nn.Module):
    """Chronos-2 encoder block: time attention + group attention + FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        use_group_attention: bool = True,
    ) -> None:
        super().__init__()
        self.use_group_attention = use_group_attention

        self.time_attn = Chronos2TimeSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.group_attn = Chronos2GroupSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.time_attn(x)))
        if self.use_group_attention:
            x = self.norm2(x + self.dropout(self.group_attn(x, group_ids)))
        x = self.norm3(x + self.dropout(self.ffn(x)))
        return x
