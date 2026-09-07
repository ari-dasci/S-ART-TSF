"""Attention modules for Chronos-2."""

from __future__ import annotations

import torch
import torch.nn as nn


class Chronos2TimeSelfAttention(nn.Module):
    """Temporal self-attention over patch tokens using SDPA."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: (B, T, D)
            attn_mask: optional additive/bool attention mask for SDPA

        Returns:
            (B, T, D)
        """
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        out = torch.nn.functional.scaled_dot_product_attention(  # pyright: ignore[reportCallIssue]
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class Chronos2GroupSelfAttention(nn.Module):
    """
    Group attention across series that share the same group_id.

    For each patch time index, tokens from all series in the same group attend
    to each other (ICL-style information sharing).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.inner = Chronos2TimeSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)

    def forward(self, x: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D)
            group_ids: (B,) long tensor with group assignment per series

        Returns:
            (B, T, D)
        """
        if x.ndim != 3:
            raise ValueError("x must have shape (batch, seq_len, d_model)")
        if group_ids.ndim != 1 or group_ids.shape[0] != x.shape[0]:
            raise ValueError("group_ids must have shape (batch,)")

        batch, seq_len, d_model = x.shape
        out = x.new_zeros(batch, seq_len, d_model)

        unique_groups = torch.unique(group_ids)
        for gid in unique_groups:
            idx = torch.nonzero(group_ids == gid, as_tuple=False).squeeze(-1)
            x_group = x.index_select(0, idx)  # (G, T, D)
            # Swap group/time dimensions so attention runs across grouped series
            # for each time position: (T, G, D)
            x_group_t = x_group.transpose(0, 1)
            x_group_t = self.inner(x_group_t)
            x_group_out = x_group_t.transpose(0, 1)
            out.index_copy_(0, idx, x_group_out)

        return out
