"""Attention layers for the TimeXer model.

Uses ``F.scaled_dot_product_attention`` for efficient computation
(FlashAttention / memory-efficient attention when available).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FullAttention(nn.Module):
    """
    Standard scaled dot-product multi-head attention.

    Uses ``F.scaled_dot_product_attention`` for native FlashAttention.
    Input Q, K, V are already split per head:
        (B, n_heads, L, d_k).
    """

    def __init__(self, dropout: float = 0.0):
        """Store the attention dropout.

        Args:
            dropout: Dropout on the attention weights, used only in training mode.
        """
        super().__init__()
        self.attn_dropout = dropout

    def forward(self, q: torch.Tensor, k: torch.Tensor,
                v: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q: (B, H, L_q, d_k)
            k: (B, H, L_k, d_k)
            v: (B, H, L_k, d_v)
        Returns:
            (B, H, L_q, d_v)
        """
        dropout_p = self.attn_dropout if self.training else 0.0
        return F.scaled_dot_product_attention(
            q, k, v, dropout_p=dropout_p,
        )


class AttentionLayer(nn.Module):
    """
    Multi-head attention wrapper with Q/K/V projections and output projection.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        """Create the Q, K, V and output projections around full attention.

        Args:
            d_model: Model width.
            n_heads: Number of heads.
            dropout: Attention dropout.
        """
        super().__init__()
        self.n_heads = n_heads
        d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_k * n_heads)
        self.k_proj = nn.Linear(d_model, d_k * n_heads)
        self.v_proj = nn.Linear(d_model, d_k * n_heads)
        self.out_proj = nn.Linear(d_k * n_heads, d_model)
        self.attn = FullAttention(dropout=dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor,
                v: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q: (B, L_q, d_model)
            k: (B, L_k, d_model)
            v: (B, L_k, d_model)
        Returns:
            (B, L_q, d_model)
        """
        B, L_q, _ = q.shape
        _, L_k, _ = k.shape
        H = self.n_heads

        q = self.q_proj(q).view(B, L_q, H, -1).transpose(1, 2)
        k = self.k_proj(k).view(B, L_k, H, -1).transpose(1, 2)
        v = self.v_proj(v).view(B, L_k, H, -1).transpose(1, 2)

        out = self.attn(q, k, v)                  # (B, H, L_q, d_v)
        out = out.transpose(1, 2).reshape(B, L_q, -1)  # (B, L_q, d_model)
        return self.out_proj(out)
