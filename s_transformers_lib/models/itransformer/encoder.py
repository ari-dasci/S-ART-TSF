"""
Encoder components for iTransformer.

Provides :class:`EncoderLayer` and :class:`Encoder`.  The attention
uses ``torch.nn.functional.scaled_dot_product_attention`` for native
FlashAttention support (PyTorch >= 2.0).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Multi-head self-attention (SDPA-based)
# ======================================================================

class MultiHeadAttention(nn.Module):
    """
    Standard multi-head self-attention using
    ``F.scaled_dot_product_attention`` (FlashAttention when available).

    Args:
        d_model: Model dimension.
        n_heads: Number of attention heads.
        dropout: Attention dropout (only used during training).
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
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: ``(B, N, d_model)`` — variate tokens.
            attn_mask: Optional attention mask.

        Returns:
            Tuple of (output, attention_weights).
            ``output``: ``(B, N, d_model)``.
            ``attention_weights``: ``None`` (SDPA does not return weights).
        """
        B, N, _ = x.shape

        # Project and reshape → (B, n_heads, N, head_dim)
        q = self.W_q(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention (native FlashAttention)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )  # (B, n_heads, N, head_dim)

        # Merge heads → (B, N, d_model)
        out = out.transpose(1, 2).contiguous().view(B, N, self.d_model)
        out = self.out_proj(out)
        return out, None


# ======================================================================
# Feed-forward network (Conv1d-based, as in the reference)
# ======================================================================

class FeedForward(nn.Module):
    """
    Position-wise feed-forward network with Conv1d layers.

    Args:
        d_model: Model dimension.
        d_ff: Hidden dimension.
        dropout: Dropout probability.
        activation: ``"relu"`` or ``"gelu"``.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.dropout = nn.Dropout(p=dropout)
        self.activation = F.gelu if activation == "gelu" else F.relu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ``(B, N, d_model)``

        Returns:
            ``(B, N, d_model)``
        """
        # Conv1d expects (B, C, L); here C=d_model, L=N
        y = x.transpose(1, 2)
        y = self.dropout(self.activation(self.conv1(y)))
        y = self.dropout(self.conv2(y))
        return y.transpose(1, 2)


# ======================================================================
# Encoder layer
# ======================================================================

class EncoderLayer(nn.Module):
    """
    Single iTransformer encoder layer.

    ``x → Attention → Add & Norm → FFN → Add & Norm``

    Args:
        d_model: Model dimension.
        n_heads: Number of attention heads.
        d_ff: Feed-forward hidden dimension.
        dropout: Dropout probability.
        activation: ``"relu"`` or ``"gelu"``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout, activation=activation)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: ``(B, N, d_model)``

        Returns:
            Tuple ``(x, attn_weights)``.
        """
        # Self-attention with residual
        attn_out, attn_weights = self.attention(x, attn_mask=attn_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Feed-forward with residual
        ff_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ff_out))

        return x, attn_weights


# ======================================================================
# Encoder stack
# ======================================================================

class Encoder(nn.Module):
    """
    Stack of :class:`EncoderLayer` modules with optional final LayerNorm.

    Args:
        layers: List of ``EncoderLayer`` instances.
        norm_layer: Optional final normalisation layer.
    """

    def __init__(
        self,
        layers: List[EncoderLayer],
        norm_layer: Optional[nn.Module] = None,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]]]:
        """
        Args:
            x: ``(B, N, d_model)``

        Returns:
            Tuple ``(encoded, attns)`` where ``attns`` is a list of
            per-layer attention weight tensors (may contain ``None``).
        """
        attns: List[Optional[torch.Tensor]] = []
        for layer in self.layers:
            x, attn = layer(x, attn_mask=attn_mask)
            attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns
