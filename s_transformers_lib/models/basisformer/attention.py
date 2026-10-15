"""Cross-attention layers for BasisFormer."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class ChannelCrossAttention(nn.Module):
    """Multi-head cross-attention between two token sequences.

    Supports both batched ``(B, L, D)`` and unbatched ``(L, D)`` inputs.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_keys: int | None = None,
        d_values: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        """Create the weight-normalised Q, K, V and output projections.

        Args:
            d_model: Model width.
            n_heads: Number of heads.
            d_keys: Width per head of queries and keys (default ``d_model // n_heads``).
            d_values: Width per head of values (default ``d_model // n_heads``).
            dropout: Dropout on the attention weights.
        """
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.query_projection = weight_norm(nn.Linear(d_model, d_keys * n_heads))
        self.key_projection = weight_norm(nn.Linear(d_model, d_keys * n_heads))
        self.value_projection = weight_norm(nn.Linear(d_model, d_values * n_heads))
        self.out_projection = weight_norm(nn.Linear(d_values * n_heads, d_model))

        self.n_heads = n_heads
        self.d_keys = d_keys
        self.scale = d_keys ** -0.5
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            queries: ``(B, L, D)`` or ``(L, D)``
            keys:    ``(B, S, D)`` or ``(S, D)``
            values:  ``(B, S, D)`` or ``(S, D)``

        Returns:
            output:  same leading dims as *queries*, last dim = ``d_model``
            attn:    attention weights
        """
        H = self.n_heads
        unbatched = queries.ndim == 2

        if unbatched:
            # (L, D) -> (1, L, D)
            queries = queries.unsqueeze(0)
            keys = keys.unsqueeze(0)
            values = values.unsqueeze(0)

        B, L, _ = queries.shape
        _, S, _ = keys.shape

        q = self.query_projection(queries).view(B, L, H, -1).permute(0, 2, 1, 3)
        k = self.key_projection(keys).view(B, S, H, -1).permute(0, 2, 1, 3)
        v = self.value_projection(values).view(B, S, H, -1).permute(0, 2, 1, 3)

        # (B, H, L, d_k) x (B, H, d_k, S) -> (B, H, L, S)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = F.softmax(dots, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)  # (B, H, L, d_v)
        out = out.permute(0, 2, 1, 3).reshape(B, L, -1)
        out = self.out_projection(out)

        if unbatched:
            out = out.squeeze(0)

        return out, attn


class LastLayer(nn.Module):
    """Produces coefficient scores ``(B, H, C, N)`` from series and basis."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_keys: int | None = None,
    ) -> None:
        """Create the weight-normalised query and key projections.

        Args:
            d_model: Model width.
            n_heads: Number of heads.
            d_keys: Width per head (default ``d_model // n_heads``).
        """
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = weight_norm(nn.Linear(d_model, d_keys * n_heads))
        self.key_projection = weight_norm(nn.Linear(d_model, d_keys * n_heads))
        self.n_heads = n_heads
        self.scale = d_keys ** -0.5

    def forward(
        self, queries: torch.Tensor, keys: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            queries: ``(B, C, D)`` — series features
            keys:    ``(B, N, D)`` — basis features

        Returns:
            scores: ``(B, H, C, N)``
        """
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        q = self.query_projection(queries).view(B, L, H, -1).permute(0, 2, 1, 3)
        k = self.key_projection(keys).view(B, S, H, -1).permute(0, 2, 1, 3)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # (B, H, C, N)
        return dots
