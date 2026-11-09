"""Encoder for Spacetimeformer."""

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
)
from .embed import ConvBlock, Normalization


class EncoderLayer(nn.Module):
    """Single encoder layer with local + global self-attention and FFN."""

    def __init__(
        self,
        global_attention: AttentionLayer | None,
        local_attention: AttentionLayer | None,
        d_model: int,
        d_yc: int,
        time_windows: int = 1,
        time_window_offset: int = 0,
        d_ff: int | None = None,
        dropout_ff: float = 0.1,
        dropout_attn_out: float = 0.0,
        activation: str = "gelu",
        norm: str = "batch",
    ):
        """Create the feed-forward, norms and dropouts around the (optional) attention sub-layers.

        Args:
            global_attention: Attention over all tokens (``None`` to skip).
            local_attention: Attention within each variable's tokens (``None`` to skip).
            d_model: Model width.
            d_yc: Number of variables in the sequence.
            time_windows: Split the sequence into this many windows for global attention.
            time_window_offset: Offset of the windows.
            d_ff: Feed-forward width (default ``4 * d_model``).
            dropout_ff: Dropout in the feed-forward.
            dropout_attn_out: Dropout on the attention outputs.
            activation: ``"relu"`` or anything else for GELU.
            norm: ``"batch"``, ``"layer"`` or anything else for no normalisation.
        """
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.local_attention = local_attention
        self.global_attention = global_attention
        self.d_yc = d_yc
        self.time_windows = time_windows
        self.time_window_offset = time_window_offset

        # FFN as 1x1 convolutions (matches reference)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)

        self.norm1 = Normalization(norm, d_model)
        self.norm2 = Normalization(norm, d_model)
        self.norm3 = Normalization(norm, d_model)

        self.dropout_ff = nn.Dropout(dropout_ff)
        self.dropout_attn_out = nn.Dropout(dropout_attn_out)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(
        self, x: torch.Tensor, self_mask_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pre-norm local and global self-attention, then feed-forward.

        Args:
            x: Tokens ``(B, L * d_yc, d_model)`` (spatio-temporal mode).
            self_mask_seq: Per-token mask (for global attention).

        Returns:
            Tensor with the shape of ``x``.
        """
        # Pre-norm Transformer

        # --- Local (per-variable) self-attention ---
        if self.local_attention is not None:
            x1 = self.norm1(x)
            x1 = localize(x1, self.d_yc)
            x1 = self.local_attention(x1, x1, x1, attn_mask=None)
            x1 = reverse_localize(x1, self.d_yc)
            x = x + self.dropout_attn_out(x1)

        # --- Global self-attention ---
        if self.global_attention is not None:
            x1 = self.norm2(x)
            x1 = window_time(x1, self.d_yc, self.time_windows, self.time_window_offset)
            wm = window_time(self_mask_seq, self.d_yc, self.time_windows, self.time_window_offset)
            mask = make_self_mask_from_seq(wm)
            x1 = self.global_attention(x1, x1, x1, attn_mask=mask)
            x1 = reverse_window_time(x1, self.d_yc, self.time_windows, self.time_window_offset)
            x = x + self.dropout_attn_out(x1)

        # --- FFN ---
        x1 = self.norm3(x)
        x1 = self.dropout_ff(self.activation(self.conv1(x1.transpose(-1, 1))))
        x1 = self.dropout_ff(self.conv2(x1).transpose(-1, 1))
        return x + x1


class Encoder(nn.Module):
    """Spacetimeformer encoder stack."""

    def __init__(
        self,
        attn_layers: list[EncoderLayer],
        conv_layers: list[ConvBlock] | None = None,
        norm_layer: Normalization | None = None,
        emb_dropout: float = 0.0,
    ):
        """Store the layers, the optional downsampling convolutions, the norm and the embedding dropout.

        Args:
            attn_layers: Encoder layers.
            conv_layers: Optional :class:`ConvBlock` applied after each layer.
            norm_layer: Applied after the last layer, if given.
            emb_dropout: Dropout on the value/time and space embeddings.
        """
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers else nn.ModuleList()
        self.norm_layer = norm_layer
        self.emb_dropout = nn.Dropout(emb_dropout)

    def forward(
        self,
        val_time_emb: torch.Tensor,
        space_emb: torch.Tensor,
        self_mask_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sum the embeddings and run every layer (and its convolution), then the norm.

        Args:
            val_time_emb: Value-and-time embedding of the tokens.
            space_emb: Variable (space) embedding of the tokens.
            self_mask_seq: Per-token mask.

        Returns:
            Encoder output, one ``d_model`` vector per token.
        """
        x = self.emb_dropout(val_time_emb) + self.emb_dropout(space_emb)

        for i, attn_layer in enumerate(self.attn_layers):
            x = attn_layer(x, self_mask_seq=self_mask_seq)
            if i < len(self.conv_layers) and self.conv_layers[i] is not None:
                x = self.conv_layers[i](x)

        if self.norm_layer is not None:
            x = self.norm_layer(x)
        return x
