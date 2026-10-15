"""
Encoder components for Crossformer.

* :class:`SegMerging` – merges adjacent segments to produce a coarser-
  scale representation.
* :class:`ScaleBlock` – one hierarchical level consisting of optional
  merging followed by ``depth`` TSA layers.
* :class:`Encoder` – full multi-scale encoder that returns outputs at
  every scale for the decoder.

Based on: https://github.com/Thinklab-SJTU/Crossformer
"""

from __future__ import annotations

import math
from typing import List

import torch
from torch import nn

from .attention import TwoStageAttentionLayer


class SegMerging(nn.Module):
    """Merge adjacent segments to down-sample the temporal resolution.

    Given ``win_size`` consecutive segments each of dimension ``d_model``,
    the module concatenates them and projects back to ``d_model`` via a
    learnable linear layer with :class:`~torch.nn.LayerNorm`.

    Args:
        d_model: Hidden dimension.
        win_size: Number of consecutive segments to merge.
        norm_layer: Normalisation layer class.
    """

    def __init__(
        self,
        d_model: int,
        win_size: int,
        norm_layer: type = nn.LayerNorm,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.d_model = d_model
        self.win_size = win_size
        self.linear_trans = nn.Linear(win_size * d_model, d_model)
        self.norm = norm_layer(win_size * d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input ``[B, D, seg_num, d_model]``.

        Returns:
            Merged tensor ``[B, D, ceil(seg_num/win_size), d_model]``.
        """
        batch, ts_dim, seg_num, d_model = x.shape
        pad_num = (self.win_size - seg_num % self.win_size) % self.win_size
        if pad_num > 0:
            # Repeat the last segment to pad
            pad = x[:, :, -1:, :].expand(-1, -1, pad_num, -1)
            x = torch.cat([x, pad], dim=2)
            seg_num = seg_num + pad_num

        new_seg_num = seg_num // self.win_size

        # [B, D, seg_num, d_model] → [B, D, new_seg_num, win_size * d_model]
        x = x.reshape(batch, ts_dim, new_seg_num, self.win_size * d_model)
        x = self.norm(x)
        x = self.linear_trans(x)  # [B, D, new_seg_num, d_model]
        return x


class ScaleBlock(nn.Module):
    """One scale level of the hierarchical encoder.

    Consists of an optional :class:`SegMerging` step (skipped at the
    first scale) followed by ``depth`` :class:`TwoStageAttentionLayer`
    blocks.

    Args:
        win_size: Merging window size (set to 1 to skip merging).
        d_model: Hidden dimension.
        n_heads: Number of attention heads.
        d_ff: Feed-forward intermediate dimension.
        depth: Number of TSA layers at this scale.
        dropout: Dropout rate.
        seg_num: Segment count at this scale.
        factor: Router size for TSA.
    """

    def __init__(
        self,
        win_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        depth: int,
        dropout: float,
        seg_num: int,
        factor: int,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        if win_size > 1:
            self.merge_layer = SegMerging(d_model, win_size)
        else:
            self.merge_layer = None

        self.encode_layers = nn.ModuleList([
            TwoStageAttentionLayer(seg_num, factor, d_model, n_heads, d_ff, dropout)
            for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: ``[B, D, seg_num_prev, d_model]``

        Returns:
            Encoded tensor ``[B, D, seg_num_new, d_model]``.
        """
        if self.merge_layer is not None:
            x = self.merge_layer(x)

        for layer in self.encode_layers:
            x = layer(x)

        return x


class Encoder(nn.Module):
    """Multi-scale hierarchical encoder.

    At each scale, the segment count is reduced by :class:`SegMerging`
    and ``depth`` TSA layers are applied. Returns the list of encoded
    representations at **every** scale (consumed by the decoder).

    Args:
        e_blocks: Number of encoder scale blocks.
        win_size: Window size for segment merging.
        d_model: Hidden dimension.
        n_heads: Number of heads.
        d_ff: Feed-forward dimension.
        block_depth: Number of TSA layers per block.
        dropout: Dropout rate.
        in_seg_num: Number of segments at the finest (input) scale.
        factor: Router size.
    """

    def __init__(
        self,
        e_blocks: int,
        win_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        block_depth: int,
        dropout: float,
        in_seg_num: int,
        factor: int,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.encode_blocks = nn.ModuleList()

        # First block: no merging, uses full in_seg_num
        self.encode_blocks.append(
            ScaleBlock(
                win_size=1,
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                depth=block_depth,
                dropout=dropout,
                seg_num=in_seg_num,
                factor=factor,
            )
        )

        # Subsequent blocks: merge by win_size each time
        for i in range(1, e_blocks):
            seg_num_i = math.ceil(in_seg_num / (win_size ** i))
            self.encode_blocks.append(
                ScaleBlock(
                    win_size=win_size,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    depth=block_depth,
                    dropout=dropout,
                    seg_num=seg_num_i,
                    factor=factor,
                )
            )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass.

        Args:
            x: ``[B, D, in_seg_num, d_model]``

        Returns:
            List of encoded tensors, one per scale block
            (finest → coarsest).
        """
        encode_x: List[torch.Tensor] = []
        encode_x.append(x)  # include the initial (finest scale) input
        for block in self.encode_blocks:
            x = block(x)
            encode_x.append(x)
        return encode_x
