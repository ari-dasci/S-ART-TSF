"""
Encoder modules for ContiFormer.

This module defines:

- **EncoderLayer**: A single Transformer encoder layer that uses
  continuous-time :class:`MultiHeadAttention` followed by a
  :class:`PositionwiseFeedForward` network.
- **Encoder**: A stack of ``EncoderLayer`` blocks with temporal
  (sinusoidal) position encoding computed from observation timestamps.

Based on: https://github.com/microsoft/physiopro
          (physiopro/network/contiformer.py → Encoder, EncoderLayer)
Paper: "ContiFormer: Continuous-Time Transformer for Irregular Time
        Series Modeling" — https://arxiv.org/abs/2402.10635
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

from .attention import (
    MultiHeadAttention,
    PositionwiseFeedForward,
)


# ======================================================================
# Encoder Layer
# ======================================================================

class EncoderLayer(nn.Module):
    """Single ContiFormer encoder layer.

    Composes a :class:`MultiHeadAttention` sub-layer (with ODE-based
    K/V projections) and a :class:`PositionwiseFeedForward` sub-layer.

    Args:
        d_model: Model dimension.
        d_inner: Hidden dimension of the feed-forward network.
        n_head: Number of attention heads.
        d_k: Key dimension per head.
        d_v: Value dimension per head.
        dropout: Dropout probability.
        normalize_before: Use pre-layer-norm if ``True``.
        args_ode: ODE configuration object passed through to the
            attention sub-layer.
    """

    def __init__(
        self,
        d_model: int,
        d_inner: int,
        n_head: int,
        d_k: int,
        d_v: int,
        dropout: float = 0.1,
        normalize_before: bool = True,
        args_ode: object | None = None,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.slf_attn = MultiHeadAttention(
            n_head=n_head,
            d_model=d_model,
            d_k=d_k,
            d_v=d_v,
            dropout=dropout,
            normalize_before=normalize_before,
            args_ode=args_ode,
        )
        self.pos_ffn = PositionwiseFeedForward(
            d_in=d_model,
            d_hid=d_inner,
            dropout=dropout,
            normalize_before=normalize_before,
        )

    def forward(
        self,
        enc_input: torch.Tensor,
        t: torch.Tensor,
        non_pad_mask: Optional[torch.Tensor] = None,
        slf_attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through one encoder layer.

        Args:
            enc_input: Encoder input ``[B, T, D]``.
            t: Time stamps ``[B, T]``.
            non_pad_mask: Mask for non-padding positions ``[B, T, 1]``.
            slf_attn_mask: Self-attention mask ``[B, T, T]``.

        Returns:
            Tuple of ``(enc_output, enc_slf_attn)``.
        """
        enc_output, enc_slf_attn = self.slf_attn(
            enc_input, enc_input, enc_input, t, mask=slf_attn_mask,
        )
        enc_output = self.pos_ffn(enc_output)

        if non_pad_mask is not None:
            enc_output *= non_pad_mask

        return enc_output, enc_slf_attn


# ======================================================================
# Temporal encoding
# ======================================================================

def _temporal_encoding(
    time: torch.Tensor,
    d_model: int,
) -> torch.Tensor:
    """Sinusoidal temporal encoding from continuous timestamps.

    Encodes absolute observation times using sine/cosine functions at
    geometrically-spaced frequencies, analogous to the original
    Transformer positional encoding but based on real timestamps.

    Args:
        time: Tensor ``[B, T]`` of observation times.
        d_model: Model dimension (must be even).

    Returns:
        Temporal encoding ``[B, T, d_model]``.
    """
    # Build position vector: [d_model] with alternating freq exponents
    position_vec = torch.zeros(d_model, device=time.device)
    for i in range(0, d_model, 2):
        position_vec[i] = 1.0 / (10000.0 ** (i / d_model))
        if i + 1 < d_model:
            position_vec[i + 1] = 1.0 / (10000.0 ** ((i + 1) / d_model))

    # time: [B, T] → [B, T, 1]  ×  position_vec: [d_model] → [B, T, d_model]
    result = time.unsqueeze(-1) * position_vec.unsqueeze(0).unsqueeze(0)

    # Apply sin to even indices, cos to odd indices
    result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
    if d_model > 1:
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
    return result


# ======================================================================
# Encoder
# ======================================================================

class Encoder(nn.Module):
    """ContiFormer encoder — a stack of :class:`EncoderLayer` blocks.

    At each layer the input is augmented with a sinusoidal temporal
    encoding computed from the observation timestamps, enabling the
    model to operate on irregularly-sampled time series.

    Args:
        d_model: Model dimension.
        d_inner: Feed-forward hidden dimension.
        n_layers: Number of encoder layers.
        n_head: Number of attention heads.
        d_k: Key dimension per head.
        d_v: Value dimension per head.
        dropout: Dropout probability. Default: 0.1
        args_ode: ODE configuration object. Default: ``None``
        add_pe: If ``True``, add a standard learnable positional
            embedding on top of temporal encoding. Default: ``False``
        normalize_before: Use pre-layer-norm. Default: ``True``
    """

    def __init__(
        self,
        d_model: int,
        d_inner: int,
        n_layers: int,
        n_head: int,
        d_k: int,
        d_v: int,
        dropout: float = 0.1,
        args_ode: object | None = None,
        add_pe: bool = False,
        normalize_before: bool = True,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.d_model = d_model

        self.layer_stack = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                d_inner=d_inner,
                n_head=n_head,
                d_k=d_k,
                d_v=d_v,
                dropout=dropout,
                normalize_before=normalize_before,
                args_ode=args_ode,
            )
            for _ in range(n_layers)
        ])

        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(
        self,
        enc_input: torch.Tensor,
        t: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list]:
        """Forward pass through the full encoder.

        Args:
            enc_input: Input tensor ``[B, T, d_model]``.
            t: Observation timestamps ``[B, T]``.
            mask: Optional attention mask ``[B, T, T]``.

        Returns:
            Tuple of ``(enc_output, attn_list)`` where ``enc_output``
            has shape ``[B, T, d_model]`` and ``attn_list`` contains
            the attention weights from each layer.
        """
        # Temporal encoding from timestamps
        tem_enc = _temporal_encoding(t, self.d_model)

        enc_output = enc_input
        attn_list = []

        for layer in self.layer_stack:
            enc_output = enc_output + tem_enc
            enc_output, enc_slf_attn = layer(
                enc_output, t, slf_attn_mask=mask,
            )
            attn_list.append(enc_slf_attn)

        enc_output = self.layer_norm(enc_output)
        return enc_output, attn_list
