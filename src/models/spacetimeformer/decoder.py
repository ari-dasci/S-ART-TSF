"""Decoder for Spacetimeformer."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import (
    AttentionLayer,
    localize,
    reverse_localize,
    window_time,
    reverse_window_time,
    make_self_mask_from_seq,
    make_cross_mask_from_seq,
)
from .embed import Normalization


class DecoderLayer(nn.Module):
    """Single decoder layer with local/global self + cross attention and FFN."""

    def __init__(
        self,
        global_self_attention: AttentionLayer | None,
        local_self_attention: AttentionLayer | None,
        global_cross_attention: AttentionLayer | None,
        local_cross_attention: AttentionLayer | None,
        d_model: int,
        d_yt: int,
        d_yc: int,
        time_windows: int = 1,
        time_window_offset: int = 0,
        d_ff: int | None = None,
        dropout_ff: float = 0.1,
        dropout_attn_out: float = 0.0,
        activation: str = "gelu",
        norm: str = "batch",
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.local_self_attention = local_self_attention
        self.global_self_attention = global_self_attention
        self.global_cross_attention = global_cross_attention
        self.local_cross_attention = local_cross_attention
        self.d_yt = d_yt
        self.d_yc = d_yc
        self.time_windows = time_windows
        self.time_window_offset = time_window_offset

        # FFN as 1x1 convolutions
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)

        self.norm1 = Normalization(norm, d_model)
        self.norm2 = Normalization(norm, d_model)
        self.norm3 = Normalization(norm, d_model)
        self.norm4 = Normalization(norm, d_model)
        self.norm5 = Normalization(norm, d_model)

        self.dropout_ff = nn.Dropout(dropout_ff)
        self.dropout_attn_out = nn.Dropout(dropout_attn_out)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(
        self,
        x: torch.Tensor,
        cross: torch.Tensor,
        self_mask_seq: torch.Tensor | None = None,
        cross_mask_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Pre-norm Transformer

        # --- Local self-attention (per-variable, target) ---
        if self.local_self_attention is not None:
            x1 = self.norm1(x)
            x1 = localize(x1, self.d_yt)
            x1 = self.local_self_attention(x1, x1, x1, attn_mask=None)
            x1 = reverse_localize(x1, self.d_yt)
            x = x + self.dropout_attn_out(x1)

        # --- Global self-attention ---
        if self.global_self_attention is not None:
            x1 = self.norm2(x)
            x1 = window_time(x1, self.d_yt, self.time_windows, self.time_window_offset)
            wm = window_time(self_mask_seq, self.d_yt, self.time_windows, self.time_window_offset)
            mask = make_self_mask_from_seq(wm)
            x1 = self.global_self_attention(x1, x1, x1, attn_mask=mask)
            x1 = reverse_window_time(x1, self.d_yt, self.time_windows, self.time_window_offset)
            self_mask_seq_rev = self_mask_seq  # keeps original for later
            x = x + self.dropout_attn_out(x1)

        # --- Local cross-attention (per-variable) ---
        if self.local_cross_attention is not None:
            x1 = self.norm3(x)
            bs = x1.size(0)
            x1 = localize(x1, self.d_yt)
            # Take only the first d_yt variable blocks from the context
            cross_local = localize(cross, self.d_yc)[: self.d_yt * bs]
            x1 = self.local_cross_attention(x1, cross_local, cross_local, attn_mask=None)
            x1 = reverse_localize(x1, self.d_yt)
            x = x + self.dropout_attn_out(x1)

        # --- Global cross-attention ---
        if self.global_cross_attention is not None:
            x1 = self.norm4(x)
            x1 = window_time(x1, self.d_yt, self.time_windows, self.time_window_offset)
            cross_w = window_time(cross, self.d_yc, self.time_windows, self.time_window_offset)
            cross_mask_w = window_time(cross_mask_seq, self.d_yc, self.time_windows, self.time_window_offset)
            self_mask_w = window_time(self_mask_seq, self.d_yt, self.time_windows, self.time_window_offset)
            mask = make_cross_mask_from_seq(self_mask_w, cross_mask_w)
            x1 = self.global_cross_attention(x1, cross_w, cross_w, attn_mask=mask)
            # Reverse windowing
            cross = reverse_window_time(cross_w, self.d_yc, self.time_windows, self.time_window_offset)
            cross_mask_seq = reverse_window_time(cross_mask_w, self.d_yc, self.time_windows, self.time_window_offset)
            x1 = reverse_window_time(x1, self.d_yt, self.time_windows, self.time_window_offset)
            x = x + self.dropout_attn_out(x1)

        # --- FFN ---
        x1 = self.norm5(x)
        x1 = self.dropout_ff(self.activation(self.conv1(x1.transpose(-1, 1))))
        x1 = self.dropout_ff(self.conv2(x1).transpose(-1, 1))
        return x + x1


class Decoder(nn.Module):
    """Spacetimeformer decoder stack."""

    def __init__(
        self,
        layers: list[DecoderLayer],
        norm_layer: Normalization | None = None,
        emb_dropout: float = 0.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm_layer = norm_layer
        self.emb_dropout = nn.Dropout(emb_dropout)

    def forward(
        self,
        val_time_emb: torch.Tensor,
        space_emb: torch.Tensor,
        cross: torch.Tensor,
        self_mask_seq: torch.Tensor | None = None,
        cross_mask_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.emb_dropout(val_time_emb) + self.emb_dropout(space_emb)

        for layer in self.layers:
            x = layer(
                x, cross,
                self_mask_seq=self_mask_seq,
                cross_mask_seq=cross_mask_seq,
            )

        if self.norm_layer is not None:
            x = self.norm_layer(x)
        return x
