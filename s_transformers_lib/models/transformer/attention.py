"""Attention mechanisms for the Vanilla Transformer model.

Uses torch.nn.functional.scaled_dot_product_attention for native
FlashAttention / memory-efficient attention where possible.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FullAttention(nn.Module):
    """Scaled dot-product attention backed by F.scaled_dot_product_attention."""

    def __init__(self, mask_flag: bool = True, attention_dropout: float = 0.1):
        """Store the masking flag and the dropout.

        Args:
            mask_flag: Apply a causal mask (used in decoder self-attention).
            attention_dropout: Attention dropout, used only in training mode.
        """
        super().__init__()
        self.mask_flag = mask_flag
        self.dropout_p = attention_dropout

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            queries: (B, H, L_Q, D)
            keys:    (B, H, L_K, D)
            values:  (B, H, L_K, D)

        Returns:
            out: (B, H, L_Q, D)
        """
        dropout_p = self.dropout_p if self.training else 0.0

        out = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=self.mask_flag,
        )
        return out


class AttentionLayer(nn.Module):
    """Multi-head attention wrapper: project → attend → project back."""

    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        n_heads: int,
        d_keys: int | None = None,
        d_values: int | None = None,
    ):
        """Wrap an inner attention with Q, K, V and output projections.

        Args:
            attention: Inner attention (for example :class:`FullAttention`).
            d_model: Model width.
            n_heads: Number of heads.
            d_keys: Width per head of queries and keys (default ``d_model // n_heads``).
            d_values: Width per head of values (default ``d_model // n_heads``).
        """
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            queries: (B, L_Q, d_model)
            keys:    (B, L_K, d_model)
            values:  (B, L_K, d_model)

        Returns:
            out: (B, L_Q, d_model)
        """
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        # Project and reshape to (B, H, L, d_k)
        queries = self.query_projection(queries).view(B, L, H, -1).transpose(1, 2)
        keys = self.key_projection(keys).view(B, S, H, -1).transpose(1, 2)
        values = self.value_projection(values).view(B, S, H, -1).transpose(1, 2)

        out = self.inner_attention(queries, keys, values)  # (B, H, L, d_v)

        out = out.transpose(1, 2).contiguous().view(B, L, -1)  # (B, L, d_v*H)
        return self.out_projection(out)
