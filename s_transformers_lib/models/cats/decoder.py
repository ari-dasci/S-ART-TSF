"""Decoder layers and stack for CATS."""

import torch
import torch.nn as nn
from torch import Tensor

from .attention import MultiheadCrossAttention
from .modules import GEGLU, QueryAdaptiveMasking


class DecoderLayer(nn.Module):
    """Single CATS decoder block: cross-attention + QAM + FFN."""

    def __init__(
        self,
        seq_patch_num: int,
        d_model: int,
        pred_patch_num: int,
        n_heads: int,
        d_ff: int = 256,
        qam_start: float = 0.1,
        qam_end: float = 0.5,
        attn_dropout: float = 0.0,
        dropout: float = 0.0,
        res_attention: bool = False,
        store_attn: bool = False,
    ) -> None:
        """Create the cross-attention, query-adaptive masking and feed-forward sub-layers.

        Args:
            seq_patch_num: Number of input patches.
            d_model: Model width.
            pred_patch_num: Number of forecast patches (queries).
            n_heads: Number of heads.
            d_ff: Feed-forward width.
            qam_start: Masking probability of the first query.
            qam_end: Masking probability of the last query.
            attn_dropout: Dropout on the attention weights.
            dropout: Dropout after the attention and the feed-forward.
            res_attention: Pass raw attention scores to the next layer.
            store_attn: Keep the last attention map in ``self.attn``.
        """
        super().__init__()
        assert d_model % n_heads == 0

        self.res_attention = res_attention
        self.store_attn = store_attn
        self.cross_attn = MultiheadCrossAttention(
            d_model, n_heads,
            res_attention=res_attention,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )

        self.dropout_attn = QueryAdaptiveMasking(dim=1, start_prob=qam_start, end_prob=qam_end)
        self.norm_attn = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            GEGLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff // 2, d_model),
        )
        self.dropout_ffn = QueryAdaptiveMasking(dim=1, start_prob=qam_start, end_prob=qam_end)
        self.norm_ffn = nn.LayerNorm(d_model)

    def forward(
        self,
        seq: Tensor,
        pred: Tensor,
        prev: Tensor | None = None,
    ):
        """Update the forecast queries by attending to the input patches.

        Args:
            seq: Input patch embeddings ``(B*C, seq_patch_num, d_model)`` (keys and values).
            pred: Forecast queries ``(B*C, pred_patch_num, d_model)``.
            prev: Scores of the previous layer when ``res_attention`` is set.

        Returns:
            ``(seq, pred)``, plus the scores when ``res_attention`` is set; ``seq`` is
            returned unchanged.
        """
        # Cross-attention
        if self.res_attention:
            pred2, attn, scores = self.cross_attn(pred, seq, seq, prev)
        else:
            pred2, attn = self.cross_attn(pred, seq, seq)

        if self.store_attn:
            self.attn = attn

        pred = pred + self.dropout_attn(pred2)
        pred = self.norm_attn(pred)

        pred2 = self.ffn(pred)
        pred = pred + self.dropout_ffn(pred2)
        pred = self.norm_ffn(pred)

        if self.res_attention:
            return seq, pred, scores
        return seq, pred


class Decoder(nn.Module):
    """Stack of CATS DecoderLayers."""

    def __init__(
        self,
        seq_patch_num: int,
        d_model: int,
        n_heads: int,
        pred_patch_num: int,
        d_ff: int = 256,
        attn_dropout: float = 0.0,
        dropout: float = 0.0,
        qam_start: float = 0.1,
        qam_end: float = 0.5,
        res_attention: bool = False,
        n_layers: int = 1,
        store_attn: bool = False,
    ) -> None:
        """Stack ``n_layers`` decoder layers; the arguments are those of :class:`DecoderLayer`."""
        super().__init__()
        self.res_attention = res_attention
        self.layers = nn.ModuleList([
            DecoderLayer(
                seq_patch_num, d_model, pred_patch_num,
                n_heads=n_heads, d_ff=d_ff,
                qam_start=qam_start, qam_end=qam_end,
                attn_dropout=attn_dropout, dropout=dropout,
                res_attention=res_attention, store_attn=store_attn,
            )
            for _ in range(n_layers)
        ])

    def forward(self, seq: Tensor, pred: Tensor) -> Tensor:
        """Run the queries through every layer.

        Args:
            seq: Input patch embeddings ``(B*C, seq_patch_num, d_model)``.
            pred: Forecast queries ``(B*C, pred_patch_num, d_model)``.

        Returns:
            The updated queries ``(B*C, pred_patch_num, d_model)``.
        """
        scores = None
        if self.res_attention:
            for mod in self.layers:
                seq, pred, scores = mod(seq, pred, prev=scores)
        else:
            for mod in self.layers:
                seq, pred = mod(seq, pred)
        return pred
