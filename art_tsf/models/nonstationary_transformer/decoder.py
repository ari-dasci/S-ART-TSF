"""Decoder components for Non-stationary Transformer."""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoderLayer(nn.Module):
    """Single decoder layer: masked self-attn → cross-attn → FFN.

    Following the paper, ``delta`` is **not** used in decoder self-attention
    (only τ), and is passed to the cross-attention block.
    """

    def __init__(
        self,
        self_attention: nn.Module,
        cross_attention: nn.Module,
        d_model: int,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        """Create the feed-forward and normalisation layers around the two attentions.

        Args:
            self_attention: Masked self-attention.
            cross_attention: Attention over the encoder output.
            d_model: Model width.
            d_ff: Feed-forward width.
            dropout: Dropout probability.
            activation: ``"relu"`` or anything else for GELU.
        """
        super().__init__()
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(
        self,
        x: torch.Tensor,
        cross: torch.Tensor,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Self-attention, cross-attention and feed-forward, each with residual and norm.

        Args:
            x: Decoder input ``(B, label_len + pred_len, d_model)``.
            cross: Encoder output ``(B, seq_len, d_model)``.
            tau: De-stationary scale factor ``(B, 1)``.
            delta: De-stationary shift ``(B, seq_len)``; used only in cross-attention.

        Returns:
            Tensor of the same shape as ``x``.
        """
        # Self-attention — delta=None per paper (no shift for decoder self-attn)
        x = x + self.dropout(
            self.self_attention(x, x, x, tau=tau, delta=None)[0]
        )
        x = self.norm1(x)

        # Cross-attention — uses tau and delta
        x = x + self.dropout(
            self.cross_attention(x, cross, cross, tau=tau, delta=delta)[0]
        )
        y = x = self.norm2(x)

        # Position-wise FFN (Conv1d kernel=1 ≡ Linear)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class Decoder(nn.Module):
    """Stack of decoder layers + optional norm + projection."""

    def __init__(
        self,
        layers: List[DecoderLayer],
        norm_layer: Optional[nn.Module] = None,
        projection: Optional[nn.Module] = None,
    ) -> None:
        """Store the layers and the optional final norm and projection.

        Args:
            layers: Decoder layers.
            norm_layer: Applied after the last layer, if given.
            projection: Applied after the norm, if given.
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(
        self,
        x: torch.Tensor,
        cross: torch.Tensor,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run every decoder layer, then the norm and the projection.

        Args:
            x: Decoder input ``(B, label_len + pred_len, d_model)``.
            cross: Encoder output ``(B, seq_len, d_model)``.
            tau: De-stationary scale factor.
            delta: De-stationary shift.

        Returns:
            Tensor ``(B, label_len + pred_len, d_model)``, or the projected output
            when a projection is set.
        """
        for layer in self.layers:
            x = layer(x, cross, tau=tau, delta=delta)

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)

        return x
