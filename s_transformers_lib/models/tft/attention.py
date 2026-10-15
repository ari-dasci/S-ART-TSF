"""Interpretable Multi-Head Attention for the Temporal Fusion Transformer."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InterpretableMultiHeadAttention(nn.Module):
    """
    Interpretable Multi-Head Attention as described in the TFT paper.

    Key differences from standard MHA:
    - All heads share the **same** Value projection (for interpretability).
    - Head outputs are **averaged** (not concatenated).
    - Uses ``F.scaled_dot_product_attention`` for efficient computation.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        """Create per-head query/key projections and one value projection shared by all heads.

        Sharing the values makes the averaged attention weights interpretable.

        Args:
            d_model: Model width.
            n_heads: Number of heads.
            dropout: Attention dropout.
        """
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_v = d_model // n_heads

        # Per-head Q and K projections (batched in single linear)
        self.q_proj = nn.Linear(d_model, self.d_k * n_heads, bias=False)
        self.k_proj = nn.Linear(d_model, self.d_k * n_heads, bias=False)

        # Shared V projection (single d_v output, NOT d_v * n_heads)
        self.v_proj = nn.Linear(d_model, self.d_v, bias=False)

        # Output projection (from d_v back to d_model)
        self.out_proj = nn.Linear(self.d_v, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = dropout

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Self-attention with causal masking over the full sequence.

        Args:
            q: Queries (B, T, d_model)
            k: Keys (B, T, d_model)
            v: Values (B, T, d_model)
        Returns:
            (B, T, d_model)
        """
        B, T, _ = q.shape
        H = self.n_heads

        # Per-head Q and K
        Q = self.q_proj(q).view(B, T, H, self.d_k).transpose(1, 2)  # (B, H, T, d_k)
        K = self.k_proj(k).view(B, T, H, self.d_k).transpose(1, 2)  # (B, H, T, d_k)

        # Shared V broadcast to all heads
        V = self.v_proj(v).unsqueeze(1).expand(-1, H, -1, -1)  # (B, H, T, d_v)

        # Scaled dot-product attention with causal mask
        dropout_p = self.attn_dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            Q, K, V, is_causal=True, dropout_p=dropout_p,
        )  # (B, H, T, d_v)

        # Average across heads (interpretable)
        out = attn_out.mean(dim=1)  # (B, T, d_v)

        # Output projection + dropout
        out = self.out_proj(out)
        out = self.dropout(out)
        return out
