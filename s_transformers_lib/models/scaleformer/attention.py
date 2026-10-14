"""
Multi-head attention for Scaleformer's base transformer backbone.

Uses ``torch.nn.functional.scaled_dot_product_attention`` (PyTorch ≥ 2.0)
for native FlashAttention support, as required by CLAUDE.md.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Canonical multi-head attention with Q/K/V linear projections."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
    ):
        """Create the bias-free Q, K, V projections and the output projection.

        Args:
            d_model: Model width (divisible by ``n_heads``).
            n_heads: Number of heads.
            dropout: Attention dropout.
        """
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            query: (B, Lq, d_model)
            key:   (B, Lk, d_model)
            value: (B, Lk, d_model)
            attn_mask: optional boolean or float mask.
            is_causal: if ``True``, apply a causal mask (upper-triangular).
        Returns:
            (B, Lq, d_model)
        """
        B, Lq, _ = query.shape
        Lk = key.size(1)

        q = self.W_q(query).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(key).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(value).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)

        dp = self.dropout if self.training else 0.0

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=dp,
            is_causal=is_causal,
        )  # (B, H, Lq, head_dim)

        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        return self.out_proj(out)
