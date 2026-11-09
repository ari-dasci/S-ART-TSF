"""
Attention mechanisms for Crossformer.

Provides three layers:

* :class:`FullAttention` – standard scaled dot-product attention.
* :class:`AttentionLayer` – multi-head wrapper around any base attention.
* :class:`TwoStageAttentionLayer` – the TSA block that first does
  **Cross-Time** attention (per dimension) and then **Cross-Dimension**
  attention (using a router mechanism).

Based on: https://github.com/Thinklab-SJTU/Crossformer
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


class FullAttention(nn.Module):
    """Scaled dot-product attention.

    Args:
        scale: Custom scaling factor.  Defaults to ``1/sqrt(d_k)``
            computed at forward time.
        attention_dropout: Dropout rate for attention weights.
    """

    def __init__(
        self,
        scale: Optional[float] = None,
        attention_dropout: float = 0.0,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Dimension key:
            - **B** – batch size
            - **L** – query (target) sequence length
            - **S** – key / value (source) sequence length
            - **H** – number of attention heads
            - **D_k** – per-head key dimension
            - **D_v** – per-head value dimension

        Args:
            queries: ``[B, L, H, D_k]``
            keys:    ``[B, S, H, D_k]``
            values:  ``[B, S, H, D_v]``

        Returns:
            Output tensor ``[B, L, H, D_v]``.
        """
        B, L, H, D = queries.shape
        scale = self.scale or (1.0 / math.sqrt(D))

        # [B, L, H, D] · [B, S, H, D] → [B, H, L, S]  (contract over D)
        scores = torch.einsum("blhd,bshd->bhls", queries, keys)
        attn = torch.softmax(scores * scale, dim=-1)
        attn = self.dropout(attn)
        # [B, H, L, S] · [B, S, H, D_v] → [B, L, H, D_v]  (contract over S)
        out = torch.einsum("bhls,bshd->blhd", attn, values)
        return out


class AttentionLayer(nn.Module):
    """Multi-head attention wrapper.

    Projects queries/keys/values, applies :class:`FullAttention`, and
    projects back.

    Args:
        attention: Base attention module.
        d_model: Model hidden dimension.
        n_heads: Number of heads.
        d_keys: Per-head key dimension.  Defaults to ``d_model // n_heads``.
        d_values: Per-head value dimension.  Defaults to ``d_model // n_heads``.
    """

    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        n_heads: int,
        d_keys: Optional[int] = None,
        d_values: Optional[int] = None,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.n_heads = n_heads

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.inner_attention = attention

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            queries: ``[B, L, d_model]``
            keys:    ``[B, S, d_model]``
            values:  ``[B, S, d_model]``

        Returns:
            Output tensor ``[B, L, d_model]``.
        """
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out = self.inner_attention(queries, keys, values)  # [B, L, H, D_v]
        out = out.reshape(B, L, -1)
        return self.out_projection(out)


class TwoStageAttentionLayer(nn.Module):
    """Two-Stage Attention (TSA) Layer.

    Stage 1 – **Cross-Time**: standard multi-head self-attention applied
    independently to each dimension (variate) across the segment axis.

    Stage 2 – **Cross-Dimension**: uses a learnable *router* parameter to
    aggregate and distribute information across dimensions for each
    segment position.

    Args:
        seg_num: Number of segments at this scale.
        factor: Router size (number of routing vectors).
        d_model: Hidden dimension.
        n_heads: Number of heads.
        d_ff: Feed-forward intermediate dimension.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        seg_num: int,
        factor: int,
        d_model: int,
        n_heads: int,
        d_ff: int = 1024,
        dropout: float = 0.0,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        # Cross-Time
        self.time_attention = AttentionLayer(
            FullAttention(attention_dropout=dropout),
            d_model,
            n_heads,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.MLP1 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

        # Cross-Dimension (router mechanism)
        self.router = nn.Parameter(torch.randn(seg_num, factor, d_model))
        self.dim_sender = AttentionLayer(
            FullAttention(attention_dropout=dropout),
            d_model,
            n_heads,
        )
        self.dim_receiver = AttentionLayer(
            FullAttention(attention_dropout=dropout),
            d_model,
            n_heads,
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.dropout4 = nn.Dropout(dropout)
        self.MLP2 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm5 = nn.LayerNorm(d_model)
        self.dropout5 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor ``[B, D, seg_num, d_model]``.

        Returns:
            Output tensor ``[B, D, seg_num, d_model]``.
        """
        batch, ts_dim, seg_num, d_model = x.shape

        # ── Stage 1: Cross-Time ──────────────────────────────────
        # [B, D, seg_num, d_model] → [B*D, seg_num, d_model]
        time_in = x.reshape(batch * ts_dim, seg_num, d_model)
        time_enc = self.time_attention(time_in, time_in, time_in)
        time_enc = self.norm1(time_in + self.dropout1(time_enc))
        time_enc = self.norm2(time_enc + self.dropout2(self.MLP1(time_enc)))

        # ── Stage 2: Cross-Dimension ─────────────────────────────
        # [B*D, seg_num, d_model] → [B*seg_num, D, d_model]
        dim_in = time_enc.reshape(batch, ts_dim, seg_num, d_model)
        dim_in = dim_in.permute(0, 2, 1, 3)  # [B, seg_num, D, d_model]
        dim_in = dim_in.reshape(batch * seg_num, ts_dim, d_model)

        # Expand router: [seg_num, factor, d_model] → [B*seg_num, factor, d_model]
        batch_router = (
            self.router
            .unsqueeze(0)
            .expand(batch, -1, -1, -1)  # [B, seg_num, factor, d_model]
            .reshape(batch * seg_num, -1, d_model)  # [B*seg_num, factor, d_model]
        )

        # Send: dimensions → router
        dim_buffer = self.dim_sender(batch_router, dim_in, dim_in)
        dim_buffer = self.norm3(batch_router + self.dropout3(dim_buffer))

        # Receive: router → dimensions
        dim_receive = self.dim_receiver(dim_in, dim_buffer, dim_buffer)
        dim_enc = self.norm4(dim_in + self.dropout4(dim_receive))
        dim_enc = self.norm5(dim_enc + self.dropout5(self.MLP2(dim_enc)))

        # [B*seg_num, D, d_model] → [B, D, seg_num, d_model]
        final_out = dim_enc.reshape(batch, seg_num, ts_dim, d_model)
        final_out = final_out.permute(0, 2, 1, 3)  # [B, D, seg_num, d_model]

        return final_out
