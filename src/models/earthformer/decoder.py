"""
Earthformer decoder.

Implements:
- ``StackCuboidCrossAttentionBlock`` – a stack of
  :class:`~.attention.CuboidCrossAttentionLayer` layers with inter-FFN.
- ``CuboidTransformerDecoder`` – hierarchical decoder with self-attention,
  cross-attention, and upsampling.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .attention import CuboidCrossAttentionLayer, CuboidSelfAttentionLayer
from .embed import (
    PosEmbed,
    Upsample3DLayer,
    get_activation,
    get_norm_layer,
)
from .encoder import (
    PositionwiseFFN,
    StackCuboidSelfAttentionBlock,
)


# ====================================================================
# StackCuboidCrossAttentionBlock
# ====================================================================

class StackCuboidCrossAttentionBlock(nn.Module):
    """A stack of :class:`CuboidCrossAttentionLayer` with optional
    inter-FFNs.

    Each element in *block_cuboid_hw*, *block_strategy*,
    *block_shift_hw*, *block_n_temporal* defines a separate
    cross-attention pattern.

    Args:
        dim: Channel dimension.
        depth: Number of repetitions.
        num_attn: Number of cross-attention patterns per repetition.
        block_cuboid_hw: ``(Bh, Bw)`` per pattern.
        block_strategy: Strategy per pattern.
        block_shift_hw: ``(Sh, Sw)`` per pattern.
        block_n_temporal: Temporal grouping per pattern.
        padding_type: Padding strategy.
        num_heads: Attention heads.
        attn_drop: Attention dropout.
        proj_drop: Projection dropout.
        ffn_drop: FFN dropout.
        activation: FFN activation.
        gated_ffn: Gated projection in FFN.
        norm_layer: Normalisation type.
        use_inter_ffn: Insert FFN between successive layers.
        max_temporal_relative: Max temporal relative position.
        use_relative_pos: Relative position bias.
    """

    def __init__(
        self,
        dim: int,
        depth: int = 1,
        num_attn: int = 2,
        block_cuboid_hw: Sequence[Tuple[int, int]] = (
            (4, 4), (4, 4),
        ),
        block_strategy: Sequence[Tuple[str, str, str]] = (
            ("l", "l", "l"), ("d", "l", "l"),
        ),
        block_shift_hw: Sequence[Tuple[int, int]] = (
            (0, 0), (0, 0),
        ),
        block_n_temporal: Sequence[int] = (1, 2),
        padding_type: str = "ignore",
        num_heads: int = 4,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        ffn_drop: float = 0.0,
        activation: str = "leaky",
        gated_ffn: bool = False,
        norm_layer: str = "layer_norm",
        use_inter_ffn: bool = True,
        max_temporal_relative: int = 50,
        use_relative_pos: bool = True,
    ):
        super().__init__()
        self.depth = depth
        self.num_attn = num_attn
        self.use_inter_ffn = use_inter_ffn

        attn_layers: list[nn.Module] = []
        ffn_layers: list[nn.Module] = []

        for _ in range(depth):
            for j in range(num_attn):
                attn_layers.append(
                    CuboidCrossAttentionLayer(
                        dim=dim,
                        cuboid_hw=block_cuboid_hw[j],
                        shift_hw=block_shift_hw[j],
                        strategy=block_strategy[j],
                        n_temporal=block_n_temporal[j],
                        padding_type=padding_type,
                        num_heads=num_heads,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        max_temporal_relative=max_temporal_relative,
                        use_relative_pos=use_relative_pos,
                    )
                )
                if use_inter_ffn:
                    ffn_layers.append(
                        PositionwiseFFN(
                            units=dim,
                            hidden_size=4 * dim,
                            activation_dropout=ffn_drop,
                            dropout=ffn_drop,
                            gated_proj=gated_ffn,
                            activation=activation,
                            normalization=norm_layer,
                            pre_norm=True,
                        )
                    )
        if not use_inter_ffn:
            ffn_layers.append(
                PositionwiseFFN(
                    units=dim,
                    hidden_size=4 * dim,
                    activation_dropout=ffn_drop,
                    dropout=ffn_drop,
                    gated_proj=gated_ffn,
                    activation=activation,
                    normalization=norm_layer,
                    pre_norm=True,
                )
            )

        self.attn_layers = nn.ModuleList(attn_layers)
        self.ffn_layers = nn.ModuleList(ffn_layers)

    # ------------------------------------------------------------------
    def forward(
        self, x: torch.Tensor, mem: torch.Tensor,
    ) -> torch.Tensor:
        """Apply stacked cuboid cross-attention.

        Args:
            x: Decoder features ``(B, T_x, H, W, C)``.
            mem: Encoder memory ``(B, T_mem, H, W, C)``.

        Returns:
            ``(B, T_x, H, W, C)``
        """
        if self.use_inter_ffn:
            for attn, ffn in zip(self.attn_layers, self.ffn_layers):
                x = attn(x, mem)
                B, T, H, W, C = x.shape
                x = ffn(x.reshape(B, T * H * W, C)).reshape(B, T, H, W, C)
        else:
            for attn in self.attn_layers:
                x = attn(x, mem)
            B, T, H, W, C = x.shape
            x = self.ffn_layers[0](x.reshape(B, T * H * W, C)).reshape(
                B, T, H, W, C
            )
        return x


# ====================================================================
# CuboidTransformerDecoder
# ====================================================================

class CuboidTransformerDecoder(nn.Module):
    """Hierarchical cuboid transformer decoder.

    Iterates from the coarsest scale to the finest:

    1. Self-attention on the decoder features.
    2. Cross-attention with the corresponding encoder memory.
    3. Upsample to the next finer scale.

    Args:
        target_temporal_length: ``T_out``.
        mem_shapes: List of ``(T_i, H_i, W_i, C_i)`` from
            :meth:`CuboidTransformerEncoder.get_mem_shapes`.
        cross_start: Block index where cross-attention begins.
        depth: List of depths per block.
        upsample_type: ``'upsample'``.
        upsample_kernel_size: Conv kernel in the upsample layer.
        block_self_cuboid_size: Self-attention cuboid sizes.
        block_self_cuboid_strategy: Self-attention strategies.
        block_self_shift_size: Self-attention shift sizes.
        block_cross_cuboid_hw: Cross-attention ``(Bh, Bw)``.
        block_cross_cuboid_strategy: Cross-attention strategies.
        block_cross_shift_hw: Cross-attention shifts.
        block_cross_n_temporal: Cross-attention temporal grouping.
        num_heads: Attention heads.
        attn_drop: Attention dropout.
        proj_drop: Projection dropout.
        ffn_drop: FFN dropout.
        ffn_activation: FFN activation.
        gated_ffn: Gated FFN.
        norm_layer: Normalisation type.
        use_inter_ffn: Inter-layer FFN.
        max_temporal_relative: Max temporal relative position.
        padding_type: Padding strategy.
        hierarchical_pos_embed: Add pos embedding after upsample.
        pos_embed_type: ``'t+h+w'`` or ``'t+hw'``.
        use_relative_pos: Relative position bias.
        self_attn_use_final_proj: Final projection in self-attention.
        use_first_self_attn: Whether the top block starts with
            self-attention.
    """

    def __init__(
        self,
        target_temporal_length: int,
        mem_shapes: List[Tuple[int, int, int, int]],
        cross_start: int = 0,
        depth: Sequence[int] = (2,),
        upsample_type: str = "upsample",
        upsample_kernel_size: int = 3,
        block_self_cuboid_size: Sequence[Tuple[int, int, int]] = (
            (4, 4, 4), (4, 4, 4),
        ),
        block_self_cuboid_strategy: Sequence[Tuple[str, str, str]] = (
            ("l", "l", "l"), ("d", "d", "d"),
        ),
        block_self_shift_size: Sequence[Tuple[int, int, int]] = (
            (1, 1, 1), (0, 0, 0),
        ),
        block_cross_cuboid_hw: Sequence[Tuple[int, int]] = (
            (4, 4), (4, 4),
        ),
        block_cross_cuboid_strategy: Sequence[Tuple[str, str, str]] = (
            ("l", "l", "l"), ("d", "l", "l"),
        ),
        block_cross_shift_hw: Sequence[Tuple[int, int]] = (
            (0, 0), (0, 0),
        ),
        block_cross_n_temporal: Sequence[int] = (1, 2),
        num_heads: int = 4,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        ffn_drop: float = 0.0,
        ffn_activation: str = "leaky",
        gated_ffn: bool = False,
        norm_layer: str = "layer_norm",
        use_inter_ffn: bool = False,
        max_temporal_relative: int = 50,
        padding_type: str = "ignore",
        hierarchical_pos_embed: bool = False,
        pos_embed_type: str = "t+h+w",
        use_relative_pos: bool = True,
        self_attn_use_final_proj: bool = True,
        use_first_self_attn: bool = False,
    ):
        super().__init__()
        assert len(depth) == len(mem_shapes)
        self.target_temporal_length = target_temporal_length
        self.num_blocks = len(mem_shapes)
        self.cross_start = cross_start
        self.mem_shapes = mem_shapes
        self.depth = list(depth)
        self.upsample_type = upsample_type
        self.hierarchical_pos_embed = hierarchical_pos_embed
        self.use_first_self_attn = use_first_self_attn

        block_units = [ms[-1] for ms in mem_shapes]

        # Self-attention blocks (top-down, reversed mem_shapes)
        self.self_blocks = nn.ModuleList()
        self.cross_blocks = nn.ModuleList()

        for i in range(self.num_blocks):
            # Reversed index: block 0 = coarsest
            rev_i = self.num_blocks - 1 - i
            d = block_units[rev_i]

            # Self-attention block
            if i == 0 and not use_first_self_attn:
                self.self_blocks.append(nn.Identity())
            else:
                self.self_blocks.append(
                    StackCuboidSelfAttentionBlock(
                        dim=d,
                        depth=self.depth[i],
                        num_attn=len(block_self_cuboid_size),
                        block_cuboid_size=block_self_cuboid_size,
                        block_strategy=block_self_cuboid_strategy,
                        block_shift_size=block_self_shift_size,
                        padding_type=padding_type,
                        num_heads=num_heads,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        ffn_drop=ffn_drop,
                        activation=ffn_activation,
                        gated_ffn=gated_ffn,
                        norm_layer=norm_layer,
                        use_inter_ffn=use_inter_ffn,
                        use_relative_pos=use_relative_pos,
                        use_final_proj=self_attn_use_final_proj,
                    )
                )

            # Cross-attention block
            if i >= cross_start:
                cross_block = nn.ModuleList([
                    StackCuboidCrossAttentionBlock(
                        dim=d,
                        depth=self.depth[i],
                        num_attn=len(block_cross_cuboid_hw),
                        block_cuboid_hw=block_cross_cuboid_hw,
                        block_strategy=block_cross_cuboid_strategy,
                        block_shift_hw=block_cross_shift_hw,
                        block_n_temporal=block_cross_n_temporal,
                        padding_type=padding_type,
                        num_heads=num_heads,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        ffn_drop=ffn_drop,
                        activation=ffn_activation,
                        gated_ffn=gated_ffn,
                        norm_layer=norm_layer,
                        use_inter_ffn=use_inter_ffn,
                        max_temporal_relative=max_temporal_relative,
                        use_relative_pos=use_relative_pos,
                    )
                ])
                self.cross_blocks.append(cross_block)
            else:
                self.cross_blocks.append(nn.ModuleList())

        # Upsampling layers
        if self.num_blocks > 1 and upsample_type == "upsample":
            self.upsample_layers = nn.ModuleList()
            for i in range(self.num_blocks - 1):
                # At decoder step i we are at scale rev_i = num_blocks-1-i
                # After cross-attention x has dim block_units[rev_i]
                rev_i = self.num_blocks - 1 - i
                rev_next = rev_i - 1  # finer scale
                self.upsample_layers.append(
                    Upsample3DLayer(
                        dim=block_units[rev_i],
                        out_dim=block_units[rev_next],
                        target_size=(
                            target_temporal_length,
                            mem_shapes[rev_next][1],
                            mem_shapes[rev_next][2],
                        ),
                        kernel_size=upsample_kernel_size,
                        temporal_upsample=False,
                    )
                )

            if hierarchical_pos_embed:
                self.hierarchical_pos_embed_l = nn.ModuleList()
                for i in range(self.num_blocks - 1):
                    rev_next = self.num_blocks - 2 - i
                    self.hierarchical_pos_embed_l.append(
                        PosEmbed(
                            embed_dim=block_units[rev_next],
                            typ=pos_embed_type,
                            maxT=target_temporal_length,
                            maxH=mem_shapes[rev_next][1],
                            maxW=mem_shapes[rev_next][2],
                        )
                    )

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        mem_l: List[torch.Tensor],
    ) -> torch.Tensor:
        """Decode.

        Args:
            x: Initial decoder input ``(B, T_out, H_coarse, W_coarse,
                C_coarse)``.
            mem_l: Encoder memories (fine → coarse).

        Returns:
            ``(B, T_out, H_finest, W_finest, C_finest)``
        """
        for i in range(self.num_blocks):
            rev_i = self.num_blocks - 1 - i  # mem index (coarse → fine)

            # Self-attention
            x = self.self_blocks[i](x)

            # Cross-attention with corresponding encoder memory
            if i >= self.cross_start and len(self.cross_blocks[i]) > 0:
                for cross_block in self.cross_blocks[i]:
                    x = cross_block(x, mem_l[rev_i])

            # Upsample to next resolution
            if i < self.num_blocks - 1:
                x = self.upsample_layers[i](x)
                if self.hierarchical_pos_embed:
                    x = self.hierarchical_pos_embed_l[i](x)

        return x
