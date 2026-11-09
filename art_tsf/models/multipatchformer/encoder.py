"""
Encoder components for MultiPatchFormer.

Provides :class:`EncoderLayer` used for both temporal and channel-wise
encoding.  The attention uses ``torch.nn.functional.scaled_dot_product_attention``
for native FlashAttention support (PyTorch >= 2.0).

Temporal mode (``channel_wise=False``): standard self-attention Q=K=V=x.
Channel mode (``channel_wise=True``): Q=x, K=V=Conv1d(x).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Multi-head attention (SDPA-based)
# ======================================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-head attention using ``F.scaled_dot_product_attention``.

    Supports separate Q, K, V inputs for both self-attention
    and cross-attention variants.

    Args:
        d_model: Model dimension.
        n_heads: Number of attention heads.
        dropout: Attention dropout (only during training).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool = False,
    ) -> Tuple[torch.Tensor, None]:
        """
        Args:
            q: ``(B, L_q, d_model)``
            k: ``(B, L_kv, d_model)``
            v: ``(B, L_kv, d_model)``
            is_causal: Whether to apply causal masking.

        Returns:
            Tuple ``(output, None)``.
        """
        B, L_q, _ = q.shape
        L_kv = k.shape[1]

        q = self.W_q(q).view(B, L_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(k).view(B, L_kv, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(v).view(B, L_kv, self.n_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )  # (B, n_heads, L_q, head_dim)

        out = out.transpose(1, 2).contiguous().view(B, L_q, self.d_model)
        return self.out_proj(out), None


# ======================================================================
# Feed-forward network
# ======================================================================

class FeedForward(nn.Module):
    """Position-wise feed-forward: ``Linear → GELU → Linear``."""

    def __init__(self, d_model: int, d_ff: int):
        """Create the two linear layers.

        Args:
            d_model: Model width.
            d_ff: Hidden width.
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ``linear2(gelu(linear1(x)))``.

        Args:
            x: Input ``(..., d_model)``.

        Returns:
            Tensor ``(..., d_model)``.
        """
        return self.linear2(self.activation(self.linear1(x)))


# ======================================================================
# Encoder layer (temporal & channel-wise)
# ======================================================================

class EncoderLayer(nn.Module):
    """
    Transformer encoder layer supporting both temporal and channel-wise modes.

    * **Temporal** (``channel_wise=False``): Q = K = V = x.
    * **Channel-wise** (``channel_wise=True``): Q = x, K = V = Conv1d(x).
      The Conv1d provides a linear mixing of features before K/V projection.

    Architecture: ``x → Attention → Add & Norm → FFN → Add & Norm``

    Args:
        d_model: Model dimension.
        n_heads: Number of attention heads.
        d_ff: Feed-forward hidden dimension.
        dropout: Dropout probability.
        channel_wise: If True, K and V come from a Conv1d transform of x.
        use_causal: If True, apply causal masking.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        channel_wise: bool = False,
        use_causal: bool = True,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.channel_wise = channel_wise
        self.use_causal = use_causal

        if channel_wise:
            self.kv_conv = nn.Conv1d(
                d_model, d_model, kernel_size=1, padding=0,
            )

        self.mha = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ffn = FeedForward(d_model, d_ff)
        self.dropout_layer = nn.Dropout(p=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Args:
            x: ``(B, N, d_model)``

        Returns:
            Tuple ``(x, None)``.
        """
        residual = x
        q = x

        if self.channel_wise:
            # K, V from Conv1d-transformed x
            x_r = self.kv_conv(x.permute(0, 2, 1)).transpose(1, 2)
            k, v = x_r, x_r
        else:
            k, v = x, x

        attn_out, _ = self.mha(q, k, v, is_causal=self.use_causal)
        x = self.norm1(residual + self.dropout_layer(attn_out))

        residual = x
        ff_out = self.ffn(x)
        x = self.norm2(residual + self.dropout_layer(ff_out))

        return x, None
