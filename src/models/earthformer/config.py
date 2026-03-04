"""
Earthformer configuration.

This module defines the configuration class for the Earthformer model,
a space-time Transformer with Cuboid Attention for Earth forecasting.

Based on: https://github.com/amazon-science/earth-forecasting-transformer
Paper: "Earthformer: Exploring Space-Time Transformers for Earth System
        Forecasting" — NeurIPS 2022
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from src.config.base_config import BaseConfig


class EarthformerConfig(BaseConfig):
    """
    Configuration class for Earthformer.

    Earthformer introduces **Cuboid Attention** for spatiotemporal
    forecasting.  The input and target tensors have the 5-D shape
    ``(T, H, W, C)`` (excluding batch).  The architecture consists of:

    - **InitialEncoder** – optional Conv2D + PatchMerge downsampling to
      project from ``C_in`` to ``base_units``.
    - **CuboidTransformerEncoder** – hierarchical encoder with
      *StackCuboidSelfAttention* blocks and PatchMerging3D downsampling.
    - **CuboidTransformerDecoder** – decoder with *StackCuboidSelfAttention*
      and *StackCuboidCrossAttention* blocks and Upsample3D layers.
    - **FinalDecoder** – optional Upsample + Conv2D to reconstruct spatial
      resolution and map back to ``C_out``.

    Args:
        input_shape: Shape of the input ``(T_in, H, W, C_in)``.
        target_shape: Shape of the target ``(T_out, H, W, C_out)``.
        base_units: Base channel dimension inside the transformer.
        block_units: Per-block channel dimensions.  ``None`` = auto-compute.
        scale_alpha: Channel scaling factor across blocks.
        num_heads: Number of attention heads.
        attn_drop: Attention dropout probability.
        proj_drop: Projection dropout probability.
        ffn_drop: FFN dropout probability.
        ffn_activation: Activation in the FFN (``'leaky'``, ``'gelu'``, …).
        gated_ffn: Whether to use gated FFN.
        norm_layer: Normalization type (``'layer_norm'``).
        padding_type: Padding strategy (``'ignore'``, ``'zeros'``,
            ``'nearest'``).
        pos_embed_type: Positional embedding type (``'t+h+w'`` or
            ``'t+hw'``).
        use_relative_pos: Use relative position bias in attention.
        self_attn_use_final_proj: Apply output projection in self-attention.
        downsample: Spatial downsampling factor between encoder blocks.
        downsample_type: ``'patch_merge'``.
        upsample_type: ``'upsample'``.
        upsample_kernel_size: Conv kernel size in the upsample layer.
        enc_depth: List of depths per encoder block.
        enc_cuboid_size: Cuboid sizes for encoder self-attention.
        enc_cuboid_strategy: Decomposition strategies ``('l'|'d', …)``.
        enc_shift_size: Shift sizes for shifted window attention.
        enc_use_inter_ffn: Use intermediate FFNs in encoder.
        dec_depth: List of depths per decoder block.
        dec_cross_start: Block index where cross-attention begins.
        dec_self_cuboid_size: Cuboid sizes for decoder self-attention.
        dec_self_cuboid_strategy: Strategies for decoder self-attention.
        dec_self_shift_size: Shift sizes for decoder self-attention.
        dec_cross_cuboid_hw: ``(H, W)`` cuboid sizes for cross-attention.
        dec_cross_cuboid_strategy: Strategies for cross-attention.
        dec_cross_shift_hw: Shift sizes for cross-attention.
        dec_cross_n_temporal: Temporal dilation for cross-attention.
        dec_use_inter_ffn: Use intermediate FFNs in decoder.
        dec_use_first_self_attn: Whether the top decoder block starts
            with self-attention.
        dec_hierarchical_pos_embed: Add pos embedding after each upsample.
        z_init_method: How the initial decoder input is generated.
        initial_downsample_type: ``'conv'`` or ``'stack_conv'``.
        initial_downsample_activation: Activation for the initial encoder.
        initial_downsample_scale: Spatial downsampling factor.
        initial_downsample_conv_layers: Number of Conv2D layers.
        final_upsample_conv_layers: Number of Conv2D layers in final
            decoder.
        max_temporal_relative: Maximum temporal offset for relative
            position bias in cross-attention.
    """

    def __init__(
        self,
        # ------ shapes ------
        input_shape: Tuple[int, int, int, int] = (10, 8, 8, 1),
        target_shape: Tuple[int, int, int, int] = (10, 8, 8, 1),
        # ------ core transformer ------
        base_units: int = 64,
        block_units: Optional[List[int]] = None,
        scale_alpha: float = 1.0,
        num_heads: int = 4,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        ffn_drop: float = 0.0,
        ffn_activation: str = "leaky",
        gated_ffn: bool = False,
        norm_layer: str = "layer_norm",
        padding_type: str = "ignore",
        pos_embed_type: str = "t+h+w",
        use_relative_pos: bool = True,
        self_attn_use_final_proj: bool = True,
        # ------ downsample / upsample ------
        downsample: int = 2,
        downsample_type: str = "patch_merge",
        upsample_type: str = "upsample",
        upsample_kernel_size: int = 3,
        # ------ encoder ------
        enc_depth: List[int] | None = None,
        enc_cuboid_size: List[Tuple[int, int, int]] | None = None,
        enc_cuboid_strategy: (
            List[Tuple[str, str, str]] | None
        ) = None,
        enc_shift_size: List[Tuple[int, int, int]] | None = None,
        enc_use_inter_ffn: bool = True,
        # ------ decoder ------
        dec_depth: List[int] | None = None,
        dec_cross_start: int = 0,
        dec_self_cuboid_size: (
            List[Tuple[int, int, int]] | None
        ) = None,
        dec_self_cuboid_strategy: (
            List[Tuple[str, str, str]] | None
        ) = None,
        dec_self_shift_size: (
            List[Tuple[int, int, int]] | None
        ) = None,
        dec_cross_cuboid_hw: (
            List[Tuple[int, int]] | None
        ) = None,
        dec_cross_cuboid_strategy: (
            List[Tuple[str, str, str]] | None
        ) = None,
        dec_cross_shift_hw: (
            List[Tuple[int, int]] | None
        ) = None,
        dec_cross_n_temporal: List[int] | None = None,
        dec_use_inter_ffn: bool = True,
        dec_use_first_self_attn: bool = False,
        dec_hierarchical_pos_embed: bool = False,
        # ------ z init ------
        z_init_method: str = "nearest_interp",
        # ------ initial downsample / final upsample ------
        initial_downsample_type: str = "conv",
        initial_downsample_activation: str = "leaky",
        initial_downsample_scale: int = 1,
        initial_downsample_conv_layers: int = 2,
        final_upsample_conv_layers: int = 2,
        # ------ misc ------
        max_temporal_relative: int = 50,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.input_shape = tuple(input_shape)
        self.target_shape = tuple(target_shape)
        self.base_units = base_units
        self.block_units = block_units
        self.scale_alpha = scale_alpha
        self.num_heads = num_heads
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop
        self.ffn_drop = ffn_drop
        self.ffn_activation = ffn_activation
        self.gated_ffn = gated_ffn
        self.norm_layer = norm_layer
        self.padding_type = padding_type
        self.pos_embed_type = pos_embed_type
        self.use_relative_pos = use_relative_pos
        self.self_attn_use_final_proj = self_attn_use_final_proj
        self.downsample = downsample
        self.downsample_type = downsample_type
        self.upsample_type = upsample_type
        self.upsample_kernel_size = upsample_kernel_size

        # Encoder defaults
        self.enc_depth = enc_depth if enc_depth is not None else [4, 4]
        self.enc_cuboid_size = (
            enc_cuboid_size
            if enc_cuboid_size is not None
            else [(4, 4, 4), (4, 4, 4)]
        )
        self.enc_cuboid_strategy = (
            enc_cuboid_strategy
            if enc_cuboid_strategy is not None
            else [("l", "l", "l"), ("d", "d", "d")]
        )
        self.enc_shift_size = (
            enc_shift_size
            if enc_shift_size is not None
            else [(0, 0, 0), (0, 0, 0)]
        )
        self.enc_use_inter_ffn = enc_use_inter_ffn

        # Decoder defaults
        self.dec_depth = dec_depth if dec_depth is not None else [4]
        self.dec_cross_start = dec_cross_start
        self.dec_self_cuboid_size = (
            dec_self_cuboid_size
            if dec_self_cuboid_size is not None
            else [(4, 4, 4), (4, 4, 4)]
        )
        self.dec_self_cuboid_strategy = (
            dec_self_cuboid_strategy
            if dec_self_cuboid_strategy is not None
            else [("l", "l", "l"), ("d", "d", "d")]
        )
        self.dec_self_shift_size = (
            dec_self_shift_size
            if dec_self_shift_size is not None
            else [(1, 1, 1), (0, 0, 0)]
        )
        self.dec_cross_cuboid_hw = (
            dec_cross_cuboid_hw
            if dec_cross_cuboid_hw is not None
            else [(4, 4), (4, 4)]
        )
        self.dec_cross_cuboid_strategy = (
            dec_cross_cuboid_strategy
            if dec_cross_cuboid_strategy is not None
            else [("l", "l", "l"), ("d", "l", "l")]
        )
        self.dec_cross_shift_hw = (
            dec_cross_shift_hw
            if dec_cross_shift_hw is not None
            else [(0, 0), (0, 0)]
        )
        self.dec_cross_n_temporal = (
            dec_cross_n_temporal
            if dec_cross_n_temporal is not None
            else [1, 2]
        )
        self.dec_use_inter_ffn = dec_use_inter_ffn
        self.dec_use_first_self_attn = dec_use_first_self_attn
        self.dec_hierarchical_pos_embed = dec_hierarchical_pos_embed
        self.z_init_method = z_init_method
        self.initial_downsample_type = initial_downsample_type
        self.initial_downsample_activation = initial_downsample_activation
        self.initial_downsample_scale = initial_downsample_scale
        self.initial_downsample_conv_layers = initial_downsample_conv_layers
        self.final_upsample_conv_layers = final_upsample_conv_layers
        self.max_temporal_relative = max_temporal_relative

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to a dictionary."""
        d = super().to_dict()
        d.update({
            "input_shape": self.input_shape,
            "target_shape": self.target_shape,
            "base_units": self.base_units,
            "block_units": self.block_units,
            "scale_alpha": self.scale_alpha,
            "num_heads": self.num_heads,
            "attn_drop": self.attn_drop,
            "proj_drop": self.proj_drop,
            "ffn_drop": self.ffn_drop,
            "ffn_activation": self.ffn_activation,
            "gated_ffn": self.gated_ffn,
            "norm_layer": self.norm_layer,
            "padding_type": self.padding_type,
            "pos_embed_type": self.pos_embed_type,
            "use_relative_pos": self.use_relative_pos,
            "self_attn_use_final_proj": self.self_attn_use_final_proj,
            "downsample": self.downsample,
            "downsample_type": self.downsample_type,
            "upsample_type": self.upsample_type,
            "upsample_kernel_size": self.upsample_kernel_size,
            "enc_depth": self.enc_depth,
            "enc_cuboid_size": self.enc_cuboid_size,
            "enc_cuboid_strategy": self.enc_cuboid_strategy,
            "enc_shift_size": self.enc_shift_size,
            "enc_use_inter_ffn": self.enc_use_inter_ffn,
            "dec_depth": self.dec_depth,
            "dec_cross_start": self.dec_cross_start,
            "dec_self_cuboid_size": self.dec_self_cuboid_size,
            "dec_self_cuboid_strategy": self.dec_self_cuboid_strategy,
            "dec_self_shift_size": self.dec_self_shift_size,
            "dec_cross_cuboid_hw": self.dec_cross_cuboid_hw,
            "dec_cross_cuboid_strategy": self.dec_cross_cuboid_strategy,
            "dec_cross_shift_hw": self.dec_cross_shift_hw,
            "dec_cross_n_temporal": self.dec_cross_n_temporal,
            "dec_use_inter_ffn": self.dec_use_inter_ffn,
            "dec_use_first_self_attn": self.dec_use_first_self_attn,
            "dec_hierarchical_pos_embed": self.dec_hierarchical_pos_embed,
            "z_init_method": self.z_init_method,
            "initial_downsample_type": self.initial_downsample_type,
            "initial_downsample_activation": self.initial_downsample_activation,
            "initial_downsample_scale": self.initial_downsample_scale,
            "initial_downsample_conv_layers": self.initial_downsample_conv_layers,
            "final_upsample_conv_layers": self.final_upsample_conv_layers,
            "max_temporal_relative": self.max_temporal_relative,
        })
        return d
