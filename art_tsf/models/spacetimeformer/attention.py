"""Attention modules for Spacetimeformer."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


# ──────────────────── Windowing / Localising helpers ─────────────────


def localize(inp: torch.Tensor, variables: int) -> torch.Tensor:
    """Split spatiotemporal sequence into per-variable subsequences folded into batch.

    (batch, variables*len, d) → (variables*batch, len, d)
    """
    return rearrange(
        inp,
        "batch (variables len) dim -> (variables batch) len dim",
        variables=variables,
    )


def reverse_localize(inp: torch.Tensor, variables: int) -> torch.Tensor:
    """Reverse of :func:`localize`.

    (variables*batch, len, d) → (batch, variables*len, d)
    """
    return rearrange(
        inp,
        "(variables batch) len dim -> batch (variables len) dim",
        variables=variables,
    )


def window_time(
    inp: torch.Tensor | None, dy: int, windows: int, window_offset: int,
) -> torch.Tensor | None:
    """Stack time-windowed segments into the batch dimension."""
    if windows == 1 or inp is None:
        return inp
    x = rearrange(inp, "batch (dy len) dim -> batch len dy dim", dy=dy)
    if window_offset:
        b, l, _, dim = x.shape
        window_len = l // 2
        shift_by = window_len // window_offset
        x = torch.roll(x, -shift_by, dims=1)
    x = rearrange(
        x,
        "batch (windows len) dy dim -> (batch windows) (dy len) dim",
        windows=windows,
    )
    return x


def reverse_window_time(
    inp: torch.Tensor | None, dy: int, windows: int, window_offset: int,
) -> torch.Tensor | None:
    """Reverse of :func:`window_time`."""
    if windows == 1 or inp is None:
        return inp
    x = rearrange(
        inp,
        "(batch windows) (dy len) dim -> batch (windows len) dy dim",
        dy=dy,
        windows=windows,
    )
    if window_offset:
        b, l, _, dim = x.shape
        window_len = l // 2
        shift_by = window_len // window_offset
        x = torch.roll(x, shift_by, dims=1)
    x = rearrange(x, "batch len dy dim -> batch (dy len) dim", dy=dy)
    return x


def make_self_mask_from_seq(seq_mask: torch.Tensor | None) -> torch.Tensor | None:
    """Convert a per-token mask (B, L, 1) to a square mask (B, L, L)."""
    if seq_mask is None:
        return None
    batch, length, dim = seq_mask.shape
    mask_rows = repeat(seq_mask, f"batch len 1 -> batch {length} len")
    mask_cols = repeat(seq_mask, f"batch len 1 -> batch len {length}")
    return torch.max(mask_rows, mask_cols).bool()


def make_cross_mask_from_seq(
    self_seq_mask: torch.Tensor | None,
    cross_seq_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Convert per-token masks to a cross-attention mask (B, L_self, L_cross)."""
    if self_seq_mask is None:
        return None
    batch, self_len, _ = self_seq_mask.shape
    _, cross_len, _ = cross_seq_mask.shape
    mask_cols = repeat(self_seq_mask, f"batch len 1 -> batch len {cross_len}")
    mask_rows = repeat(cross_seq_mask, f"batch len 1 -> batch {self_len} len")
    return torch.max(mask_rows, mask_cols).bool()


# ──────────────────── Full Attention (SDPA) ──────────────────────────


class FullAttention(nn.Module):
    """Standard scaled dot-product attention via ``F.scaled_dot_product_attention``."""

    def __init__(self, dropout: float = 0.0):
        """Store the attention dropout.

        Args:
            dropout: Dropout on the attention weights, used only in training mode.
        """
        super().__init__()
        self.dropout = dropout

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            queries: (B, L, H, D_qk)
            keys:    (B, S, H, D_qk)
            values:  (B, S, H, D_v)
            attn_mask: (B, L, S) bool mask — ``True`` means **masked**.
        Returns:
            out: (B, L, H, D_v)
        """
        # SDPA expects (B, H, L, D)
        q = queries.transpose(1, 2)
        k = keys.transpose(1, 2)
        v = values.transpose(1, 2)

        # Convert boolean mask: SDPA treats True as *allowed* in float masks
        # but our convention is True == masked.  Use float mask with -inf.
        if attn_mask is not None:
            # attn_mask: (B, L, S) bool, True = masked
            # Need (B, 1, L, S) for broadcast over heads
            float_mask = torch.zeros_like(attn_mask, dtype=q.dtype)
            float_mask.masked_fill_(attn_mask, float("-inf"))
            float_mask = float_mask.unsqueeze(1)  # (B, 1, L, S)
        else:
            float_mask = None

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=float_mask, dropout_p=drop_p,
        )
        return out.transpose(1, 2)  # (B, L, H, D_v)


# ──────────────────── Attention Layer (projection wrapper) ───────────


class AttentionLayer(nn.Module):
    """Multi-head attention with separate Q/K and V projection sizes."""

    def __init__(
        self,
        d_model: int,
        d_qk: int,
        d_v: int,
        n_heads: int,
        dropout_qkv: float = 0.0,
        dropout_attn: float = 0.0,
    ):
        """Create the Q, K, V and output projections around full attention.

        Args:
            d_model: Model width.
            d_qk: Width per head of queries and keys.
            d_v: Width per head of values.
            n_heads: Number of heads.
            dropout_qkv: Dropout on the projected queries, keys and values.
            dropout_attn: Dropout on the attention weights.
        """
        super().__init__()
        self.n_heads = n_heads
        self.inner_attention = FullAttention(dropout=dropout_attn)
        self.query_proj = nn.Linear(d_model, d_qk * n_heads)
        self.key_proj = nn.Linear(d_model, d_qk * n_heads)
        self.value_proj = nn.Linear(d_model, d_v * n_heads)
        self.out_proj = nn.Linear(d_v * n_heads, d_model)
        self.dropout_qkv = nn.Dropout(dropout_qkv)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            queries: (B, L, d_model)
            keys:    (B, S, d_model)
            values:  (B, S, d_model)
            attn_mask: (B, L, S) bool mask or None
        Returns:
            (B, L, d_model)
        """
        B, L, _ = queries.shape
        S = keys.size(1)
        H = self.n_heads

        q = self.dropout_qkv(self.query_proj(queries)).view(B, L, H, -1)
        k = self.dropout_qkv(self.key_proj(keys)).view(B, S, H, -1)
        v = self.dropout_qkv(self.value_proj(values)).view(B, S, H, -1)

        out = self.inner_attention(q, k, v, attn_mask=attn_mask)
        out = out.reshape(B, L, -1)
        return self.out_proj(out)
