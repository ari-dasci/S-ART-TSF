"""
Attention modules for AirFormer.

This module implements the core attention mechanisms used in the AirFormer
architecture:

- **TemporalAttention**: Windowed causal multi-head self-attention along
  the temporal dimension. Applies a triangular causal mask to enforce
  autoregressive ordering.
- **SpatialAttention**: Standard multi-head self-attention across the
  channel / node dimension, enabling inter-variate information exchange.
- **PreNorm**: Pre-layer-normalisation wrapper.
- **FeedForward**: Two-layer MLP with GELU activation used after
  each attention sub-layer.

Based on: https://github.com/yoshall/AirFormer
Paper: "AirFormer: Predicting Nationwide Air Quality in China with Transformers"
       https://arxiv.org/abs/2211.15979 / https://ojs.aaai.org/index.php/AAAI/article/view/26676
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
# Building blocks
# ------------------------------------------------------------------

class PreNorm(nn.Module):
    """Pre-layer-normalisation wrapper.

    Applies ``LayerNorm`` to the input before passing it to the wrapped
    module.  This is the default normalisation strategy used in recent
    Transformer variants.

    Args:
        dim: Feature dimension to normalise.
        fn: The module to apply after normalisation.
    """

    def __init__(self, dim: int, fn: nn.Module):
        """Initialize PreNorm.

        Args:
            dim: Feature dimension to normalise.
            fn: Sub-module to wrap.
        """
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Apply layer norm then the wrapped module.

        Args:
            x: Input tensor whose last dimension equals ``dim``.
            **kwargs: Extra keyword arguments forwarded to ``self.fn``.

        Returns:
            Output of ``self.fn(self.norm(x), **kwargs)``.
        """
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    """Position-wise feed-forward network.

    Two linear layers separated by GELU activation and dropout:

        Linear(dim → hidden_dim) → GELU → Dropout → Linear(hidden_dim → dim) → Dropout

    Args:
        dim: Input and output feature dimension.
        hidden_dim: Hidden dimension of the intermediate layer.
        dropout: Dropout probability. Default: 0.0
    """

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        """Initialize FeedForward.

        Args:
            dim: Input / output feature dimension.
            hidden_dim: Intermediate hidden dimension.
            dropout: Dropout probability.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the feed-forward network.

        Args:
            x: Input tensor of shape ``[..., dim]``.

        Returns:
            Output tensor of the same shape as *x*.
        """
        return self.net(x)


# ------------------------------------------------------------------
# Temporal Attention (Causal, optionally windowed)
# ------------------------------------------------------------------

class TemporalAttention(nn.Module):
    """Causal temporal multi-head self-attention.

    Operates along the **time** axis of inputs shaped
    ``[B, d_model, N, T]``.  For each head the queries, keys and values
    are computed via linear projections, and a lower-triangular causal
    mask prevents each time step from attending to future positions.

    When ``window_size`` is set, each time step only attends to the
    previous ``window_size`` positions (local causal attention).

    Args:
        d_model: Model hidden dimension.
        n_heads: Number of attention heads.
        dropout: Dropout probability applied to attention weights.
            Default: 0.0
        window_size: If not ``None``, restrict attention to a local
            causal window of this size. Default: ``None`` (full causal).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        window_size: Optional[int] = None,
    ):
        """Initialize temporal attention.

        Args:
            d_model: Model hidden dimension (must be divisible by n_heads).
            n_heads: Number of attention heads.
            dropout: Dropout probability for attention weights.
            window_size: Local causal window size (``None`` for full).
        """
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_drop = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute causal temporal self-attention.

        Args:
            x: Input tensor of shape ``[B, d_model, N, T]``.

        Returns:
            Output tensor of shape ``[B, d_model, N, T]``.
        """
        B, C, N, T = x.shape

        # Reshape to [B*N, T, C] for per-node temporal attention
        x_reshaped = x.permute(0, 2, 3, 1).reshape(B * N, T, C)

        # QKV projections → [B*N, T, C]
        q = self.q_linear(x_reshaped)
        k = self.k_linear(x_reshaped)
        v = self.v_linear(x_reshaped)

        # Split heads → [B*N, n_heads, T, head_dim]
        q = q.view(B * N, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B * N, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B * N, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Attention scores → [B*N, n_heads, T, T]
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # Causal mask: lower triangular
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )

        # Optional windowed masking
        if self.window_size is not None:
            window_mask = torch.tril(
                torch.ones(T, T, device=x.device, dtype=torch.bool),
                diagonal=-(self.window_size),
            )
            causal_mask = causal_mask | window_mask

        attn = attn.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # Weighted sum → [B*N, n_heads, T, head_dim]
        out = torch.matmul(attn, v)

        # Merge heads → [B*N, T, C]
        out = out.transpose(1, 2).contiguous().view(B * N, T, C)
        out = self.out_proj(out)

        # Reshape back → [B, d_model, N, T]
        out = out.view(B, N, T, C).permute(0, 3, 1, 2)
        return out


# ------------------------------------------------------------------
# Spatial Attention (cross-channel / cross-node)
# ------------------------------------------------------------------

class SpatialAttention(nn.Module):
    """Multi-head self-attention across the spatial / channel dimension.

    Operates along the **node** (channel) axis of inputs shaped
    ``[B, d_model, N, T]``.  This allows different variates to exchange
    information at every time step.

    The original AirFormer uses a dartboard-based spatial partitioning
    that requires external geographic data.  This simplified version
    performs standard multi-head self-attention over all channels,
    making it applicable to any multivariate time series without
    domain-specific metadata.

    Args:
        d_model: Model hidden dimension.
        n_heads: Number of attention heads.
        dropout: Dropout probability applied to attention weights.
            Default: 0.0
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
    ):
        """Initialize spatial attention.

        Args:
            d_model: Model hidden dimension (must be divisible by n_heads).
            n_heads: Number of attention heads.
            dropout: Dropout probability for attention weights.
        """
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_drop = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute spatial self-attention across channels.

        Args:
            x: Input tensor of shape ``[B, d_model, N, T]``.

        Returns:
            Output tensor of shape ``[B, d_model, N, T]``.
        """
        B, C, N, T = x.shape

        # Reshape to [B*T, N, C] for per-timestep spatial attention
        x_reshaped = x.permute(0, 3, 2, 1).reshape(B * T, N, C)

        # QKV projections → [B*T, N, C]
        q = self.q_linear(x_reshaped)
        k = self.k_linear(x_reshaped)
        v = self.v_linear(x_reshaped)

        # Split heads → [B*T, n_heads, N, head_dim]
        q = q.view(B * T, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B * T, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B * T, N, self.n_heads, self.head_dim).transpose(1, 2)

        # Attention scores → [B*T, n_heads, N, N]
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # Weighted sum → [B*T, n_heads, N, head_dim]
        out = torch.matmul(attn, v)

        # Merge heads → [B*T, N, C]
        out = out.transpose(1, 2).contiguous().view(B * T, N, C)
        out = self.out_proj(out)

        # Reshape back → [B, d_model, N, T]
        out = out.view(B, T, N, C).permute(0, 3, 2, 1)
        return out
