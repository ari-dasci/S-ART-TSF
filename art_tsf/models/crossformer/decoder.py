"""
Decoder components for Crossformer.

* :class:`DecoderLayer` – a single decoder layer that performs self-
  attention (via TSA), cross-attention to the corresponding encoder
  scale, and produces a segment-level prediction.
* :class:`Decoder` – stacks decoder layers (one per encoder scale) and
  sums their predictions.

Based on: https://github.com/Thinklab-SJTU/Crossformer
"""

from __future__ import annotations

from typing import List

import torch
from torch import nn

from .attention import (
    AttentionLayer,
    FullAttention,
    TwoStageAttentionLayer,
)


class DecoderLayer(nn.Module):
    """Single decoder layer.

    1. **Self-attention** via :class:`TwoStageAttentionLayer`.
    2. **Cross-attention** to one encoder scale output.
    3. Linear prediction head: ``d_model → seg_len``.

    Args:
        seg_len: Segment length of the output.
        d_model: Hidden dimension.
        n_heads: Number of heads.
        d_ff: Feed-forward intermediate dimension.
        dropout: Dropout rate.
        out_seg_num: Number of output segments.
        factor: Router size for TSA.
    """

    def __init__(
        self,
        seg_len: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        out_seg_num: int = 10,
        factor: int = 10,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.self_attention = TwoStageAttentionLayer(
            out_seg_num, factor, d_model, n_heads, d_ff, dropout,
        )
        self.cross_attention = AttentionLayer(
            FullAttention(attention_dropout=dropout),
            d_model,
            n_heads,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.MLP1 = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.linear_pred = nn.Linear(d_model, seg_len)

    def forward(
        self,
        x: torch.Tensor,
        cross: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Decoder input ``[B, D, out_seg_num, d_model]``.
            cross: Encoder output at this scale
                ``[B, D, enc_seg_num, d_model]``.

        Returns:
            Tuple of:
            - Decoder hidden state ``[B, D, out_seg_num, d_model]``
            - Prediction ``[B, D*out_seg_num, seg_len]``
        """
        batch, ts_dim, out_seg_num, d_model = x.shape

        # Self-attention (TSA)
        x = self.self_attention(x)

        # Cross-attention: per-dimension
        # [B, D, seg, d] → [B*D, seg, d]
        dec_in = x.reshape(batch * ts_dim, out_seg_num, d_model)
        enc_in = cross.reshape(batch * ts_dim, -1, d_model)
        tmp = self.cross_attention(dec_in, enc_in, enc_in)
        x = dec_in + self.dropout(tmp)
        y = x = self.norm1(x)
        y = self.MLP1(y)
        dec_output = self.norm2(x + y)

        # Reshape back → [B, D, out_seg_num, d_model]
        dec_output = dec_output.reshape(batch, ts_dim, out_seg_num, d_model)

        # Segment-level prediction → [B, D, out_seg_num, seg_len]
        layer_predict = self.linear_pred(dec_output)

        # Flatten to [B, D*out_seg_num, seg_len]
        layer_predict = layer_predict.reshape(batch, ts_dim * out_seg_num, -1)

        return dec_output, layer_predict


class Decoder(nn.Module):
    """Multi-scale decoder.

    Contains ``e_layers + 1`` decoder layers. Each layer receives the
    corresponding encoder scale output as cross-attention context. All
    segment-level predictions are **summed** across layers.

    Args:
        seg_len: Output segment length.
        d_layers: Number of decoder layers (should be ``e_layers + 1``).
        d_model: Hidden dimension.
        n_heads: Number of heads.
        d_ff: Feed-forward dimension.
        dropout: Dropout rate.
        out_seg_num: Number of output segments.
        factor: Router size.
    """

    def __init__(
        self,
        seg_len: int,
        d_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        out_seg_num: int = 10,
        factor: int = 10,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.decode_layers = nn.ModuleList([
            DecoderLayer(
                seg_len, d_model, n_heads, d_ff, dropout,
                out_seg_num, factor,
            )
            for _ in range(d_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        cross_list: List[torch.Tensor],
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Decoder input ``[B, D, out_seg_num, d_model]``
                (positional embedding).
            cross_list: List of encoder outputs at each scale,
                length ``d_layers``.

        Returns:
            Predictions ``[B, out_seg_num * seg_len, D]``.
        """
        batch, ts_dim, out_seg_num, d_model = x.shape
        final_predict = None

        for i, layer in enumerate(self.decode_layers):
            cross = cross_list[i]
            x, layer_predict = layer(x, cross)
            # layer_predict: [B, D*out_seg_num, seg_len]
            if final_predict is None:
                final_predict = layer_predict
            else:
                final_predict = final_predict + layer_predict

        # Rearrange: [B, D*out_seg_num, seg_len]
        # → [B, out_seg_num, seg_len, D] → [B, out_seg_num*seg_len, D]
        seg_len = final_predict.shape[-1]
        # reshape to [B, D, out_seg_num, seg_len]
        final_predict = final_predict.reshape(batch, ts_dim, out_seg_num, seg_len)
        # permute to [B, out_seg_num, seg_len, D]
        final_predict = final_predict.permute(0, 2, 3, 1)
        # flatten time → [B, out_seg_num*seg_len, D]
        final_predict = final_predict.reshape(batch, out_seg_num * seg_len, ts_dim)

        return final_predict
