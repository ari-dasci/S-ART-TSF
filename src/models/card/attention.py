"""
CARD attention mechanisms.

This module implements the dual-path attention used by CARD:

- **Token-wise attention** (``over_hidden=False``): EMA-smoothed
  queries/keys attend across the patch (token) dimension.
- **Channel-wise attention** (``over_hidden=True``): dynamic-projected
  keys/values attend across the channel dimension.

Both paths share an *attention-along-hidden* component that operates on
the feature dimension, and the two outputs are merged via a learned head
blend controlled by ``merge_size``.

Based on: https://github.com/wxie9/CARD
Paper: "CARD: Channel Aligned Robust Blend Transformer for Time Series Forecasting"
       https://arxiv.org/abs/2305.12095
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Transpose(nn.Module):
    """Utility module that transposes two dimensions.

    This is used inside ``nn.Sequential`` to wrap ``BatchNorm1d`` which
    expects shape ``[B, C, L]`` while the data is stored as ``[B, L, C]``.

    Args:
        dim0: First dimension to transpose.
        dim1: Second dimension to transpose.
    """

    def __init__(self, dim0: int, dim1: int):
        """Initialize Transpose.

        Args:
            dim0: First dimension to transpose.
            dim1: Second dimension to transpose.
        """
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transpose the input tensor.

        Args:
            x: Input tensor.

        Returns:
            Transposed tensor.
        """
        return x.transpose(self.dim0, self.dim1)


def _make_bn_norm(d_model: int, momentum: float) -> nn.Sequential:
    """Build a ``Transpose → BatchNorm1d → Transpose`` sandwich.

    BatchNorm1d expects ``[B, C, L]`` but the input is ``[B, L, C]``,
    so we transpose around the normalisation.

    Args:
        d_model: Number of features for ``BatchNorm1d``.
        momentum: Momentum for the running statistics.

    Returns:
        An ``nn.Sequential`` module.
    """
    return nn.Sequential(
        Transpose(1, 2),
        nn.BatchNorm1d(d_model, momentum=momentum),
        Transpose(1, 2),
    )


def _head_merge(
    output: torch.Tensor,
    n_heads: int,
    head_dim: int,
    merge_size: int,
    n_tokens: int,
    batch_nvars: int,
) -> torch.Tensor:
    """Merge multi-head outputs with interleaved head groups.

    Replaces ``einops.rearrange`` with native PyTorch operations.

    The original rearrange pattern is::

        rearrange(x, 'bn (hl1 hl2 hl3) d -> bn hl2 (hl3 hl1) d',
                  hl1=n_heads//merge_size, hl2=n_tokens, hl3=merge_size)

    Args:
        output: Tensor of shape ``[B*nvars, n_heads, n_tokens, head_dim]``.
        n_heads: Number of attention heads.
        head_dim: Dimension per head.
        merge_size: Number of groups for head merging.
        n_tokens: Number of tokens (patches + 1).
        batch_nvars: ``B * nvars``.

    Returns:
        Tensor of shape ``[B*nvars, n_tokens, n_heads * head_dim]``.
    """
    # output: [bn, n_heads, n_tokens, head_dim]
    # Flatten heads and tokens: [bn, n_heads * n_tokens, head_dim]
    x = output.reshape(batch_nvars, -1, head_dim)
    # x has shape [bn, (hl1 * hl2 * hl3), d] where
    # hl1 = n_heads // merge_size, hl2 = n_tokens, hl3 = merge_size
    hl1 = n_heads // merge_size
    hl2 = n_tokens
    hl3 = merge_size
    # Reshape to [bn, hl1, hl2, hl3, d]
    x = x.reshape(batch_nvars, hl1, hl2, hl3, head_dim)
    # Permute to [bn, hl2, hl3, hl1, d]
    x = x.permute(0, 2, 3, 1, 4)
    # Merge last two dims: [bn, hl2, hl3 * hl1 * d] = [bn, n_tokens, n_heads * head_dim]
    x = x.reshape(batch_nvars, hl2, hl3 * hl1 * head_dim)
    return x


class CARDAttention(nn.Module):
    """
    Dual-path attention module for CARD.

    Each CARDAttention block computes:

    1. **Attention along the token (or channel) axis** — controlled by
       ``over_hidden``.  When ``over_hidden=False`` the queries and keys
       are EMA-smoothed before computing attention along the token
       dimension.  When ``over_hidden=True`` the keys and values are
       dynamically projected (to ``dp_rank``) before computing attention
       along the channel dimension.
    2. **Attention along the hidden (feature) axis** — always computed
       on the raw QKV split.
    3. **Head merge** — the two outputs are interleaved across heads
       using ``merge_size`` groups.
    4. **Dual FFN + residual + BatchNorm**.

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
        over_hidden: If ``True``, act as channel-aligned attention;
                     if ``False``, as token-wise attention.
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
        over_hidden: bool = False,
    ):
        """Initialize CARDAttention.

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
            over_hidden: Whether to operate in channel-aligned mode.
        """
        super().__init__()

        self.over_hidden = over_hidden
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_model = d_model
        self.merge_size = merge_size
        self.dp_rank = dp_rank

        # Joint QKV projection
        self.qkv = nn.Linear(d_model, d_model * 3, bias=True)

        # Attention dropout
        self.attn_dropout = nn.Dropout(dropout)

        # Post-attention norms (one per path)
        self.norm_post1 = _make_bn_norm(d_model, momentum)
        self.norm_post2 = _make_bn_norm(d_model, momentum)
        self.norm_attn = _make_bn_norm(d_model, momentum)

        # Dynamic projection for keys and values
        self.dp_k = nn.Linear(self.head_dim, dp_rank)
        self.dp_v = nn.Linear(self.head_dim, dp_rank)

        # Two separate FFN paths
        self.ff_1 = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=True),
        )
        self.ff_2 = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=True),
        )

        # EMA smoothing matrix (registered as non-trainable buffer)
        ema_size = max(enc_in, total_token_number, dp_rank)
        ema_matrix = torch.zeros(ema_size, ema_size)
        ema_matrix[0, 0] = 1.0
        for i in range(1, total_token_number):
            for j in range(i):
                ema_matrix[i, j] = ema_matrix[i - 1, j] * (1 - alpha)
            ema_matrix[i, i] = alpha
        self.register_buffer('ema_matrix', ema_matrix)

    # -----------------------------------------------------------------
    # Helper methods
    # -----------------------------------------------------------------

    def ema(self, src: torch.Tensor) -> torch.Tensor:
        """Apply exponential moving average smoothing.

        Args:
            src: Tensor of shape ``[B, nvars, n_heads, tokens, head_dim]``.

        Returns:
            EMA-smoothed tensor of the same shape.
        """
        n = src.shape[-2]
        return torch.einsum(
            'bnhad,ga->bnhgd',
            src,
            self.ema_matrix[:n, :n],
        )

    def dynamic_projection(
        self, src: torch.Tensor, mlp: nn.Linear
    ) -> torch.Tensor:
        """Dynamically project a tensor to a lower rank.

        Args:
            src: Tensor of shape ``[B, nvars, n_heads, tokens, head_dim]``.
            mlp: Linear layer projecting ``head_dim → dp_rank``.

        Returns:
            Projected tensor of shape
            ``[B, nvars, n_heads, dp_rank, head_dim]``.
        """
        src_dp = mlp(src)                              # → [..., dp_rank]
        src_dp = F.softmax(src_dp, dim=-1)
        return torch.einsum('bnhef,bnhec->bnhcf', src, src_dp)

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """Forward pass through the dual-path attention.

        Args:
            src: Input tensor of shape ``[B, nvars, n_tokens, d_model]``.

        Returns:
            Output tensor of the same shape.
        """
        B, nvars, H, C = src.shape  # H = n_tokens, C = d_model

        # Joint QKV: → [3, B, nvars, n_heads, H, head_dim]
        qkv = (
            self.qkv(src)
            .reshape(B, nvars, H, 3, self.n_heads, C // self.n_heads)
            .permute(3, 0, 1, 4, 2, 5)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Each: [B, nvars, n_heads, H, head_dim]

        # --- Path 1: attention along token / channel dimension ---
        if not self.over_hidden:
            # Token-wise attention with EMA smoothing
            q_ema = self.ema(q)
            k_ema = self.ema(k)
            scores_token = torch.einsum(
                'bnhed,bnhfd->bnhef', q_ema, k_ema
            ) / (self.head_dim ** 0.5)
            attn_token = self.attn_dropout(
                F.softmax(scores_token, dim=-1)
            )
            output_along_token = torch.einsum(
                'bnhef,bnhfd->bnhed', attn_token, v
            )
        else:
            # Channel-aligned attention with dynamic projection
            v_dp = self.dynamic_projection(v, self.dp_v)
            k_dp = self.dynamic_projection(k, self.dp_k)
            q_ema = self.ema(q)
            k_dp_ema = self.ema(k_dp)
            scores_token = torch.einsum(
                'bnhed,bnhfd->bnhef', q_ema, k_dp_ema
            ) / (self.head_dim ** 0.5)
            attn_token = self.attn_dropout(
                F.softmax(scores_token, dim=-1)
            )
            output_along_token = torch.einsum(
                'bnhef,bnhfd->bnhed', attn_token, v_dp
            )

        # --- Path 2: attention along hidden (feature) dimension ---
        scores_hidden = torch.einsum(
            'bnhae,bnhaf->bnhef', q, k
        ) / (q.shape[-2] ** 0.5)
        attn_hidden = self.attn_dropout(
            F.softmax(scores_hidden, dim=-1)
        )
        output_along_hidden = torch.einsum(
            'bnhef,bnhaf->bnhae', attn_hidden, v
        )

        # --- Head merge ---
        n_tokens = output_along_token.shape[-2]
        bn = B * nvars

        output1 = _head_merge(
            output_along_token, self.n_heads, self.head_dim,
            self.merge_size, n_tokens, bn,
        )
        output2 = _head_merge(
            output_along_hidden, self.n_heads, self.head_dim,
            self.merge_size, n_tokens, bn,
        )

        # BatchNorm (operates on [B*nvars, n_tokens, d_model])
        output1 = self.norm_post1(output1)
        output1 = output1.reshape(B, nvars, -1, self.n_heads * self.head_dim)
        output2 = self.norm_post2(output2)
        output2 = output2.reshape(B, nvars, -1, self.n_heads * self.head_dim)

        # Dual FFN + residual + norm
        src2 = self.ff_1(output1) + self.ff_2(output2)
        src = src + src2
        src = src.reshape(bn, -1, self.n_heads * self.head_dim)
        src = self.norm_attn(src)
        src = src.reshape(B, nvars, -1, self.n_heads * self.head_dim)

        return src
