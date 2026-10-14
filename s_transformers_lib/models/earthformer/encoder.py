"""
Earthformer encoder.

Implements both **3D** (spatiotemporal) and **1D** (tabular) encoders:

3D modules:
- ``PositionwiseFFN`` – pre-norm FFN with optional gated projection.
- ``StackCuboidSelfAttentionBlock`` – a stack of cuboid self-attention
  layers with inter-FFN or single FFN.
- ``CuboidTransformerEncoder`` – hierarchical encoder with
  ``PatchMerging3D`` downsampling between blocks.

1D modules:
- ``StackWindowSelfAttentionBlock`` – a stack of window self-attention
  layers with inter-FFN or single FFN.
- ``WindowTransformerEncoder`` – hierarchical encoder with
  ``PatchMerging1D`` downsampling between blocks.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .attention import CuboidSelfAttentionLayer, WindowSelfAttentionLayer
from .embed import (
    PatchMerging3D,
    PatchMerging1D,
    get_activation,
    get_norm_layer,
    round_to,
)


# ====================================================================
# PositionwiseFFN
# ====================================================================

class PositionwiseFFN(nn.Module):
    """Pre-norm (or post-norm) position-wise FFN.

    If *pre_norm* is ``True``::

        norm(x) → fc1 → act → drop → fc2 → drop → x + residual

    With *gated_proj*::

        gate(x) = act(fc1_gate(x)) * fc1(x)

    Args:
        units: Input/output dimension.
        hidden_size: Hidden dimension of the two-layer MLP.
        activation_dropout: Dropout after the activation.
        dropout: Dropout after fc2.
        gated_proj: Use gated projection.
        activation: Activation function name.
        normalization: ``'layer_norm'`` or ``'no_norm'``.
        pre_norm: Pre-layer normalisation.
    """

    def __init__(
        self,
        units: int = 512,
        hidden_size: int = 2048,
        activation_dropout: float = 0.0,
        dropout: float = 0.1,
        gated_proj: bool = False,
        activation: str = "relu",
        normalization: str = "layer_norm",
        pre_norm: bool = False,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self._pre_norm = pre_norm
        self._gated_proj = gated_proj

        self.dropout_layer = nn.Dropout(dropout)
        self.activation_dropout_layer = nn.Dropout(activation_dropout)
        self.ffn_1 = nn.Linear(units, hidden_size, bias=True)
        if gated_proj:
            self.ffn_1_gate = nn.Linear(units, hidden_size, bias=True)
        self.activation = get_activation(activation)
        self.ffn_2 = nn.Linear(hidden_size, units, bias=True)
        self.layer_norm = get_norm_layer(normalization, in_channels=units)

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        """Feed-forward pass.

        Args:
            data: ``(*, units)``

        Returns:
            ``(*, units)``
        """
        residual = data
        if self._pre_norm:
            data = self.layer_norm(data)
        if self._gated_proj:
            out = self.activation(self.ffn_1_gate(data)) * self.ffn_1(data)
        else:
            out = self.activation(self.ffn_1(data))
        out = self.activation_dropout_layer(out)
        out = self.ffn_2(out)
        out = self.dropout_layer(out)
        out = out + residual
        if not self._pre_norm:
            out = self.layer_norm(out)
        return out

    def __repr__(self) -> str:
        """Return the class name and its main settings."""
        return (
            f"{self.__class__.__name__}("
            f"in={self.ffn_1.in_features}, "
            f"hidden={self.ffn_1.out_features}, "
            f"gated={self._gated_proj}, pre_norm={self._pre_norm})"
        )


# ====================================================================
# StackCuboidSelfAttentionBlock
# ====================================================================

class StackCuboidSelfAttentionBlock(nn.Module):
    """A stack of :class:`CuboidSelfAttentionLayer` with optional
    inter-FFNs.

    Each element in *block_cuboid_size* defines a separate attention
    pattern.  Within each repetition of the *depth* loop the stack
    processes all patterns in sequence.

    Args:
        dim: Channel dimension.
        depth: Number of repetitions.
        num_attn: Number of attention patterns per repetition.
        block_cuboid_size: Cuboid sizes per pattern.
        num_heads: Attention heads.
        qkv_bias: Whether QKV projections use bias.
        attn_drop: Attention dropout.
        proj_drop: Projection dropout.
        ffn_drop: FFN dropout.
        activation: FFN activation.
        gated_ffn: Gated projection in FFN.
        norm_layer: Normalisation type.
        use_inter_ffn: Insert FFN between successive attention layers.
    """

    def __init__(
        self,
        dim: int,
        depth: int = 1,
        num_attn: int = 2,
        block_cuboid_size: Sequence[Tuple[int, int, int]] = (
            (4, 4, 4), (4, 4, 4),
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

        # Build layers
        attn_layers: list[nn.Module] = []
        ffn_layers: list[nn.Module] = []

        for _ in range(depth):
            for j in range(num_attn):
                attn_layers.append(
                    CuboidSelfAttentionLayer(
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
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stacked cuboid self-attention.

        Args:
            x: ``(B, T, H, W, C)``

        Returns:
            ``(B, T, H, W, C)``
        """
        if self.use_inter_ffn:
            for attn, ffn in zip(self.attn_layers, self.ffn_layers):
                x = attn(x)
                B, T, H, W, C = x.shape
                x = ffn(x.reshape(B, T * H * W, C)).reshape(B, T, H, W, C)
        else:
            for attn in self.attn_layers:
                x = attn(x)
            B, T, H, W, C = x.shape
            x = self.ffn_layers[0](x.reshape(B, T * H * W, C)).reshape(
                B, T, H, W, C
            )
        return x


# ====================================================================
# CuboidTransformerEncoder
# ====================================================================

class CuboidTransformerEncoder(nn.Module):
    """Hierarchical cuboid transformer encoder.

    Consists of multiple :class:`StackCuboidSelfAttentionBlock` blocks
    separated by ``PatchMerging3D`` down-sampling layers.

    Returns a *list* of multi-scale encoder memories (one per block,
    from fine to coarse).

    Args:
        input_shape: ``(T, H, W, C)``.
        base_units: Base channel dimension.
        block_units: Per-block channel dims (auto if ``None``).
        scale_alpha: Channel scaling exponent.
        depth: List of depths per block.
        downsample: Spatial downsampling factor.
        downsample_type: ``'patch_merge'``.
        block_cuboid_size: Cuboid sizes.
        num_heads: Attention heads.
        attn_drop: Attention dropout.
        proj_drop: Projection dropout.
        ffn_drop: FFN dropout.
        ffn_activation: FFN activation.
        gated_ffn: Gated FFN.
        norm_layer: Normalisation type.
        use_inter_ffn: Inter-layer FFN.
        padding_type: Padding strategy.
    """

    def __init__(
        self,
        input_shape: Tuple[int, int, int, int],
        base_units: int = 128,
        block_units: Optional[List[int]] = None,
        scale_alpha: float = 1.0,
        depth: Sequence[int] = (4, 4),
        downsample: int = 2,
        downsample_type: str = "patch_merge",
        block_cuboid_size: Sequence[Tuple[int, int, int]] = (
            (4, 4, 4), (4, 4, 4),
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
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.input_shape = input_shape
        self.depth = list(depth)
        self.num_blocks = len(depth)
        self.base_units = base_units
        self.scale_alpha = scale_alpha

        if not isinstance(downsample, (tuple, list)):
            downsample_tuple = (1, downsample, downsample)
        else:
            downsample_tuple = tuple(downsample)
        self.downsample = downsample_tuple
        self.num_heads = num_heads

        # Per-block units
        if block_units is None:
            block_units = [
                round_to(
                    base_units * int((max(downsample_tuple) ** scale_alpha) ** i),
                    4,
                )
                for i in range(self.num_blocks)
            ]
        self.block_units = block_units

        # Build downsampling layers
        if self.num_blocks > 1 and downsample_type == "patch_merge":
            self.down_layers = nn.ModuleList([
                PatchMerging3D(
                    dim=block_units[i],
                    downsample=downsample_tuple,
                    out_dim=block_units[i + 1],
                    padding_type=padding_type,
                )
                for i in range(self.num_blocks - 1)
            ])

        # Build attention blocks
        self.blocks = nn.ModuleList()
        for i in range(self.num_blocks):
            self.blocks.append(
                StackCuboidSelfAttentionBlock(
                    dim=block_units[i],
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

    # ------------------------------------------------------------------
    def get_mem_shapes(self) -> List[Tuple[int, int, int, int]]:
        """Compute the output shapes at each encoder scale.

        Returns:
            List of ``(T_i, H_i, W_i, C_i)`` for each block.
        """
        current = self.input_shape  # (T, H, W, C)
        shapes = [
            (current[0], current[1], current[2], self.block_units[0])
        ]
        for i in range(self.num_blocks - 1):
            pm = self.down_layers[i]
            current = pm.get_out_shape(shapes[-1])
            shapes.append(current)
        return shapes

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Encode.

        Args:
            x: ``(B, T, H, W, C)``

        Returns:
            List of multi-scale memories, from fine (index 0) to
            coarse (index -1).  Each element has shape
            ``(B, T_i, H_i, W_i, C_i)``.
        """
        mem_l: list[torch.Tensor] = []
        for i in range(self.num_blocks):
            x = self.blocks[i](x)
            mem_l.append(x)
            if i < self.num_blocks - 1:
                x = self.down_layers[i](x)
        return mem_l


# ====================================================================
# 1D encoder modules (tabular time series)
# ====================================================================

class StackWindowSelfAttentionBlock(nn.Module):
    """A stack of :class:`WindowSelfAttentionLayer` with optional
    inter-FFNs.

    This is the 1-D analogue of :class:`StackCuboidSelfAttentionBlock`.
    Each repetition applies *num_attn* window-attention patterns
    (potentially with different window sizes) in sequence.

    Args:
        dim: Channel dimension.
        depth: Number of repetitions.
        num_attn: Number of attention patterns per repetition.
        window_sizes: Window size per pattern.
        num_heads: Attention heads.
        qkv_bias: Whether QKV projections use bias.
        attn_drop: Attention dropout.
        proj_drop: Projection dropout.
        ffn_drop: FFN dropout.
        activation: FFN activation.
        gated_ffn: Gated projection in FFN.
        norm_layer: Normalisation type.
        use_inter_ffn: Insert FFN between successive attention layers.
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
                    WindowSelfAttentionLayer(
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
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stacked window self-attention.

        Args:
            x: ``(B, T, C)``

        Returns:
            ``(B, T, C)``
        """
        if self.use_inter_ffn:
            for attn, ffn in zip(self.attn_layers, self.ffn_layers):
                x = attn(x)
                x = ffn(x)
        else:
            for attn in self.attn_layers:
                x = attn(x)
            x = self.ffn_layers[0](x)
        return x


class WindowTransformerEncoder(nn.Module):
    """Hierarchical 1-D window transformer encoder.

    Consists of multiple :class:`StackWindowSelfAttentionBlock` blocks
    separated by :class:`PatchMerging1D` down-sampling layers.

    Returns a *list* of multi-scale encoder memories (one per block,
    from fine to coarse).

    Args:
        input_shape: ``(T, C)``.
        base_units: Base channel dimension.
        block_units: Per-block channel dims (auto if ``None``).
        scale_alpha: Channel scaling exponent.
        depth: List of depths per block.
        downsample: Temporal downsampling factor.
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
        padding_type: Padding strategy for PatchMerging1D.
    """

    def __init__(
        self,
        input_shape: Tuple[int, int],
        base_units: int = 64,
        block_units: Optional[List[int]] = None,
        scale_alpha: float = 1.0,
        depth: Sequence[int] = (4, 4),
        downsample: int = 2,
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
        padding_type: str = "nearest",
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.input_shape = input_shape
        self.depth = list(depth)
        self.num_blocks = len(depth)
        self.base_units = base_units
        self.scale_alpha = scale_alpha
        self.downsample = downsample
        self.num_heads = num_heads

        # Per-block units
        if block_units is None:
            block_units = [
                round_to(
                    base_units * int((downsample ** scale_alpha) ** i),
                    4,
                )
                for i in range(self.num_blocks)
            ]
        self.block_units = block_units

        # Build downsampling layers
        if self.num_blocks > 1:
            self.down_layers = nn.ModuleList([
                PatchMerging1D(
                    dim=block_units[i],
                    downsample=downsample,
                    out_dim=block_units[i + 1],
                    padding_type=padding_type,
                )
                for i in range(self.num_blocks - 1)
            ])

        # Build attention blocks
        self.blocks = nn.ModuleList()
        for i in range(self.num_blocks):
            self.blocks.append(
                StackWindowSelfAttentionBlock(
                    dim=block_units[i],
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

    # ------------------------------------------------------------------
    def get_mem_shapes(self) -> List[Tuple[int, int]]:
        """Compute the output shapes at each encoder scale.

        Returns:
            List of ``(T_i, C_i)`` for each block.
        """
        current = self.input_shape  # (T, C)
        shapes = [(current[0], self.block_units[0])]
        for i in range(self.num_blocks - 1):
            pm = self.down_layers[i]
            current = pm.get_out_shape(shapes[-1])
            shapes.append(current)
        return shapes

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Encode.

        Args:
            x: ``(B, T, C)``

        Returns:
            List of multi-scale memories, from fine (index 0) to
            coarse (index -1).  Each element has shape
            ``(B, T_i, C_i)``.
        """
        mem_l: list[torch.Tensor] = []
        for i in range(self.num_blocks):
            x = self.blocks[i](x)
            mem_l.append(x)
            if i < self.num_blocks - 1:
                x = self.down_layers[i](x)
        return mem_l
