"""
CARD encoder block.

This module implements the encoder layer used by CARDformer.  Each
``CARDBlock`` performs:

1. **Channel-aligned attention** — a ``CARDAttention`` with
   ``over_hidden=True`` operating on the transposed (channel × token)
   view of the input.
2. **Token-wise attention** — a ``CARDAttention`` with
   ``over_hidden=False`` on the output of step 1.
3. **MLP + residual + BatchNorm** — a linear projection, dropout,
   residual connection, and batch normalisation.

Based on: https://github.com/wxie9/CARD
Paper: "CARD: Channel Aligned Robust Blend Transformer for Time Series Forecasting"
       https://arxiv.org/abs/2305.12095
"""

import torch
import torch.nn as nn

from src.models.card.attention import CARDAttention, _make_bn_norm


class CARDBlock(nn.Module):
    """
    Single encoder block for CARDformer.

    Each block applies channel-aligned attention followed by token-wise
    attention, an MLP projection, a residual connection, and BatchNorm.

    Args:
        d_model: Model hidden dimension.
        d_ff: Feed-forward intermediate dimension.
        n_heads: Number of attention heads.
        enc_in: Number of input channels.
        total_token_number: Total number of tokens (patch_num + 1).
        dp_rank: Rank for dynamic projection.
        merge_size: Number of groups for head merge.
        alpha: Exponential smoothing factor for EMA.
        dropout: Dropout probability.
        momentum: Momentum for BatchNorm.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_heads: int,
        enc_in: int,
        total_token_number: int,
        dp_rank: int,
        merge_size: int,
        alpha: float,
        dropout: float = 0.05,
        momentum: float = 0.1,
    ):
        """Initialize CARDBlock.

        Args:
            d_model: Model hidden dimension.
            d_ff: Feed-forward intermediate dimension.
            n_heads: Number of attention heads.
            enc_in: Number of input channels.
            total_token_number: Total number of tokens.
            dp_rank: Rank for dynamic projection.
            merge_size: Number of groups for head merge.
            alpha: Exponential smoothing factor for EMA.
            dropout: Dropout probability.
            momentum: Momentum for BatchNorm.
        """
        super().__init__()

        common_kwargs = dict(
            d_model=d_model,
            d_ff=d_ff,
            n_heads=n_heads,
            enc_in=enc_in,
            total_token_number=total_token_number,
            dp_rank=dp_rank,
            merge_size=merge_size,
            alpha=alpha,
            dropout=dropout,
            momentum=momentum,
        )

        # Channel-aligned attention (operates on transposed input)
        self.attn_channel = CARDAttention(over_hidden=True, **common_kwargs)
        # Token-wise attention
        self.attn_token = CARDAttention(over_hidden=False, **common_kwargs)

        # MLP + dropout
        self.mlp = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        # BatchNorm after residual
        self.norm = _make_bn_norm(d_model, momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CARD encoder block.

        Args:
            x: Input tensor of shape ``[B, C, T, d_model]`` where
               ``C`` is the number of channels and ``T`` is the number
               of tokens.

        Returns:
            Output tensor of the same shape.
        """
        b, c, t, h = x.shape

        # 1. Channel-aligned attention: permute to [B, T, C, d_model]
        out_channel = self.attn_channel(x.permute(0, 2, 1, 3))
        out_channel = out_channel.permute(0, 2, 1, 3)  # back to [B, C, T, d]

        # 2. Token-wise attention on channel-attended output
        out_token = self.attn_token(out_channel)

        # 3. MLP + residual + norm
        outputs = self.drop(self.mlp(out_channel + out_token)) + x
        outputs = self.norm(outputs.reshape(b * c, t, -1)).reshape(b, c, t, -1)

        return outputs
