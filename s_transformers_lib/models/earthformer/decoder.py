"""
Earthformer decoder.

Implements both **3D** (spatiotemporal) and **1D** (tabular) decoders:

3D modules:
- ``StackCuboidCrossAttentionBlock`` – a stack of cuboid cross-attention
  layers with inter-FFN.
- ``CuboidTransformerDecoder`` – hierarchical decoder with self-attention,
  cross-attention, and upsampling.

1D modules:
- ``StackWindowCrossAttentionBlock`` – a stack of window cross-attention
  layers with inter-FFN.
- ``WindowTransformerDecoder`` – hierarchical decoder with self-attention,
  cross-attention, and upsampling.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .attention import (
    CuboidCrossAttentionLayer,
    CuboidSelfAttentionLayer,
    WindowCrossAttentionLayer,
    WindowSelfAttentionLayer,
)
from .embed import (
    PosEmbed,
    PosEmbed1D,
    Upsample3DLayer,
    Upsample1DLayer,
    get_activation,
    get_norm_layer,
)
from .encoder import (
    PositionwiseFFN,
    StackCuboidSelfAttentionBlock,
    StackWindowSelfAttentionBlock,
)


# ====================================================================
# 3D decoder blocks
# ====================================================================

class StackCuboidCrossAttentionBlock(nn.Module):
    """A stack of :class:`CuboidCrossAttentionLayer` with optional
    inter-FFNs.

    Args:
        dim: Channel dimension.
        depth: Number of repetitions.
        num_attn: Number of cross-attention patterns per repetition.
        block_cuboid_size: Cuboid sizes per pattern.
        num_heads: Attention heads.
        qkv_bias: Whether QKV projections use bias.
        attn_drop: Attention dropout.
        proj_drop: Projection dropout.
        ffn_drop: FFN dropout.
        activation: FFN activation.
        gated_ffn: Gated projection in FFN.
        norm_layer: Normalisation type.
        use_inter_ffn: Insert FFN between successive layers.
    """

    def __init__(
        self,
        dim: int,
        depth: int = 1,
        num_attn: int = 1,
        block_cuboid_size: Sequence[Tuple[int, int, int]] = (
            (2, 7, 7),
        ),
        num_heads: int = 4,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        ffn_drop: float = 0.0,
        activation: str = "leaky",
        gated_ffn: bool = False,
        norm_layer: str = "layer_norm",
        use_inter_ffn: bool = True,
    ):
        """Build the module; see the class docstring for the arguments."""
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
                        cuboid_size=block_cuboid_size[j],
                        num_heads=num_heads,
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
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
        block_cuboid_size: Cuboid sizes for both self and cross attention.
        num_heads: Attention heads.
        qkv_bias: Whether QKV projections use bias.
        attn_drop: Attention dropout.
        proj_drop: Projection dropout.
        ffn_drop: FFN dropout.
        ffn_activation: FFN activation.
        gated_ffn: Gated FFN.
        norm_layer: Normalisation type.
        use_inter_ffn: Inter-layer FFN.
        padding_type: Padding strategy.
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
        block_cuboid_size: Sequence[Tuple[int, int, int]] = (
            (2, 7, 7),
        ),
        num_heads: int = 4,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        ffn_drop: float = 0.0,
        ffn_activation: str = "leaky",
        gated_ffn: bool = False,
        norm_layer: str = "layer_norm",
        use_inter_ffn: bool = True,
        padding_type: str = "ignore",
        use_first_self_attn: bool = False,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        assert len(depth) == len(mem_shapes)
        self.target_temporal_length = target_temporal_length
        self.num_blocks = len(mem_shapes)
        self.cross_start = cross_start
        self.mem_shapes = mem_shapes
        self.depth = list(depth)
        self.upsample_type = upsample_type
        self.use_first_self_attn = use_first_self_attn

        block_units = [ms[-1] for ms in mem_shapes]

        # Self-attention blocks (top-down, reversed mem_shapes)
        self.self_blocks = nn.ModuleList()
        self.cross_blocks = nn.ModuleList()

        for i in range(self.num_blocks):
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
                        num_attn=len(block_cuboid_size),
                        block_cuboid_size=block_cuboid_size,
                        num_heads=num_heads,
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        ffn_drop=ffn_drop,
                        activation=ffn_activation,
                        gated_ffn=gated_ffn,
                        norm_layer=norm_layer,
                        use_inter_ffn=use_inter_ffn,
                    )
                )

            # Cross-attention block
            if i >= cross_start:
                cross_block = nn.ModuleList([
                    StackCuboidCrossAttentionBlock(
                        dim=d,
                        depth=self.depth[i],
                        num_attn=len(block_cuboid_size),
                        block_cuboid_size=block_cuboid_size,
                        num_heads=num_heads,
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        ffn_drop=ffn_drop,
                        activation=ffn_activation,
                        gated_ffn=gated_ffn,
                        norm_layer=norm_layer,
                        use_inter_ffn=use_inter_ffn,
                    )
                ])
                self.cross_blocks.append(cross_block)
            else:
                self.cross_blocks.append(nn.ModuleList())

        # Upsampling layers
        if self.num_blocks > 1 and upsample_type == "upsample":
            self.upsample_layers = nn.ModuleList()
            for i in range(self.num_blocks - 1):
                rev_i = self.num_blocks - 1 - i
                rev_next = rev_i - 1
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
            rev_i = self.num_blocks - 1 - i

            # Self-attention
            x = self.self_blocks[i](x)

            # Cross-attention
            if i >= self.cross_start and len(self.cross_blocks[i]) > 0:
                for cross_block in self.cross_blocks[i]:
                    x = cross_block(x, mem_l[rev_i])

            # Upsample
            if i < self.num_blocks - 1:
                x = self.upsample_layers[i](x)

        return x


# ====================================================================
# 1D decoder blocks
# ====================================================================

class StackWindowCrossAttentionBlock(nn.Module):
    """A stack of :class:`WindowCrossAttentionLayer` with optional
    inter-FFNs.

    This is the 1-D analogue of :class:`StackCuboidCrossAttentionBlock`.

    Args:
        dim: Channel dimension.
        depth: Number of repetitions.
        num_attn: Number of cross-attention patterns per repetition.
        window_sizes: Window size per pattern.
        num_heads: Attention heads.
        qkv_bias: Whether QKV projections use bias.
        attn_drop: Attention dropout.
        proj_drop: Projection dropout.
        ffn_drop: FFN dropout.
        activation: FFN activation.
        gated_ffn: Gated projection in FFN.
        norm_layer: Normalisation type.
        use_inter_ffn: Insert FFN between successive layers.
    """

    def __init__(
        self,
        dim: int,
        depth: int = 1,
        num_attn: int = 1,
        window_sizes: Sequence[int] = (4,),
        num_heads: int = 4,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        ffn_drop: float = 0.0,
        activation: str = "leaky",
        gated_ffn: bool = False,
        norm_layer: str = "layer_norm",
        use_inter_ffn: bool = True,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.depth = depth
        self.num_attn = num_attn
        self.use_inter_ffn = use_inter_ffn

        attn_layers: list[nn.Module] = []
        ffn_layers: list[nn.Module] = []

        for _ in range(depth):
            for j in range(num_attn):
                attn_layers.append(
                    WindowCrossAttentionLayer(
                        dim=dim,
                        num_heads=num_heads,
                        window_size=window_sizes[j],
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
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
        """Apply stacked window cross-attention.

        Args:
            x: Decoder features ``(B, T_x, C)``.
            mem: Encoder memory ``(B, T_mem, C)``.

        Returns:
            ``(B, T_x, C)``
        """
        if self.use_inter_ffn:
            for attn, ffn in zip(self.attn_layers, self.ffn_layers):
                x = attn(x, mem)
                x = ffn(x)
        else:
            for attn in self.attn_layers:
                x = attn(x, mem)
            x = self.ffn_layers[0](x)
        return x


# ====================================================================
# WindowTransformerDecoder
# ====================================================================

class WindowTransformerDecoder(nn.Module):
    """Hierarchical 1-D window transformer decoder.

    Iterates from the coarsest scale to the finest:

    1. Self-attention on the decoder features.
    2. Cross-attention with the corresponding encoder memory.
    3. Upsample to the next finer scale.

    Args:
        target_len: Target temporal length ``T_out``.
        mem_shapes: List of ``(T_i, C_i)`` from
            :meth:`WindowTransformerEncoder.get_mem_shapes`.
        cross_start: Block index where cross-attention begins.
        depth: List of depths per block.
        upsample_kernel_size: Conv kernel in the upsample layer.
        window_sizes: Window sizes for each attention pattern.
        num_heads: Attention heads.
        qkv_bias: Whether QKV projections use bias.
        attn_drop: Attention dropout.
        proj_drop: Projection dropout.
        ffn_drop: FFN dropout.
        ffn_activation: FFN activation.
        gated_ffn: Gated FFN.
        norm_layer: Normalisation type.
        use_inter_ffn: Inter-layer FFN.
        use_first_self_attn: Whether the top block starts with
            self-attention.
    """

    def __init__(
        self,
        target_len: int,
        mem_shapes: List[Tuple[int, int]],
        cross_start: int = 0,
        depth: Sequence[int] = (2,),
        upsample_kernel_size: int = 3,
        window_sizes: Sequence[int] = (4,),
        num_heads: int = 4,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        ffn_drop: float = 0.0,
        ffn_activation: str = "leaky",
        gated_ffn: bool = False,
        norm_layer: str = "layer_norm",
        use_inter_ffn: bool = True,
        use_first_self_attn: bool = False,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        assert len(depth) == len(mem_shapes)
        self.target_len = target_len
        self.num_blocks = len(mem_shapes)
        self.cross_start = cross_start
        self.mem_shapes = mem_shapes
        self.depth = list(depth)
        self.use_first_self_attn = use_first_self_attn

        block_units = [ms[-1] for ms in mem_shapes]

        # Self-attention and cross-attention blocks (coarsest first)
        self.self_blocks = nn.ModuleList()
        self.cross_blocks = nn.ModuleList()

        for i in range(self.num_blocks):
            rev_i = self.num_blocks - 1 - i
            d = block_units[rev_i]

            # Self-attention block
            if i == 0 and not use_first_self_attn:
                self.self_blocks.append(nn.Identity())
            else:
                self.self_blocks.append(
                    StackWindowSelfAttentionBlock(
                        dim=d,
                        depth=self.depth[i],
                        num_attn=len(window_sizes),
                        window_sizes=window_sizes,
                        num_heads=num_heads,
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        ffn_drop=ffn_drop,
                        activation=ffn_activation,
                        gated_ffn=gated_ffn,
                        norm_layer=norm_layer,
                        use_inter_ffn=use_inter_ffn,
                    )
                )

            # Cross-attention block
            if i >= cross_start:
                cross_block = nn.ModuleList([
                    StackWindowCrossAttentionBlock(
                        dim=d,
                        depth=self.depth[i],
                        num_attn=len(window_sizes),
                        window_sizes=window_sizes,
                        num_heads=num_heads,
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        ffn_drop=ffn_drop,
                        activation=ffn_activation,
                        gated_ffn=gated_ffn,
                        norm_layer=norm_layer,
                        use_inter_ffn=use_inter_ffn,
                    )
                ])
                self.cross_blocks.append(cross_block)
            else:
                self.cross_blocks.append(nn.ModuleList())

        # Upsampling layers
        if self.num_blocks > 1:
            self.upsample_layers = nn.ModuleList()
            for i in range(self.num_blocks - 1):
                rev_i = self.num_blocks - 1 - i
                rev_next = rev_i - 1
                self.upsample_layers.append(
                    Upsample1DLayer(
                        dim=block_units[rev_i],
                        out_dim=block_units[rev_next],
                        target_len=mem_shapes[rev_next][0],
                        kernel_size=upsample_kernel_size,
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
            x: Initial decoder input ``(B, T_coarse, C_coarse)``.
            mem_l: Encoder memories (fine → coarse).

        Returns:
            ``(B, T_finest, C_finest)``
        """
        for i in range(self.num_blocks):
            rev_i = self.num_blocks - 1 - i

            # Self-attention
            x = self.self_blocks[i](x)

            # Cross-attention
            if i >= self.cross_start and len(self.cross_blocks[i]) > 0:
                for cross_block in self.cross_blocks[i]:
                    x = cross_block(x, mem_l[rev_i])

            # Upsample
            if i < self.num_blocks - 1:
                x = self.upsample_layers[i](x)

        return x
