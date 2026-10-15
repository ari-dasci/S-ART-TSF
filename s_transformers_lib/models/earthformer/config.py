"""
Earthformer configuration.

This module defines the configuration class for the Earthformer model,
a space-time Transformer with Cuboid Attention for Earth forecasting.

Based on: https://github.com/amazon-science/earth-forecasting-transformer
Paper: "Earthformer: Exploring Space-Time Transformers for Earth System
        Forecasting" — NeurIPS 2022
"""

from typing import Any, Dict, List, Tuple, Union

from ...config.forecast_base_config import ForecastBaseConfig


class EarthformerConfig(ForecastBaseConfig):
    """
    Configuration class for Earthformer.

    Earthformer supports two operating modes:

    - **3D mode** (``data_mode="3d"``): spatiotemporal data
      ``(B, T, H, W, C)`` with cuboid attention.
    - **1D mode** (``data_mode="1d"``): standard time series
      ``(B, T, C)`` with window attention.

    The default is ``data_mode="1d"``. With ``data_mode="auto"`` the mode is chosen based
    on ``input_height`` and ``input_width``: if both are 1 the model
    uses 1D mode, otherwise 3D.

    Args:
        seq_len: Input sequence length.
        pred_len: Prediction horizon length.
        enc_in: Number of input channels / variables.
        c_out: Number of output channels / variables.
        data_mode: ``"1d"`` (default), ``"3d"`` or ``"auto"``.
        input_height: Spatial height (only for 3D mode, default 1).
        input_width: Spatial width (only for 3D mode, default 1).
        base_units: Base channel dimension inside the transformer.
        num_blocks: Number of encoder/decoder blocks.
        num_heads: Number of attention heads.
        window_size: Window size for 1D window attention.
        window_sizes: Window size patterns for 1D encoder/decoder.
        cuboid_size: Cuboid size ``(T, H, W)`` for 3D self-attention.
        cross_cuboid_size: Cuboid size for 3D cross-attention.
        qkv_bias: Use bias in QKV projections.
        attn_drop: Attention dropout probability.
        proj_drop: Projection dropout probability.
        ffn_drop: FFN dropout probability.
        activation: Activation in the FFN.
        padding_type: Padding strategy.
        pos_embed_type: Positional embedding type.
        downsample_scale_1d: Temporal downsampling factor for 1D mode.
        downsample_scale_3d: Spatiotemporal downsample for 3D mode.
        num_conv_layers: Number of conv layers in initial/final blocks.
    """

    def __init__(
        self,
        # ------ forecasting ------
        seq_len: int = 96,
        pred_len: int = 96,
        enc_in: int = 7,
        c_out: int = 7,
        # ------ mode ------
        data_mode: str = "1d",
        input_height: int = 1,
        input_width: int = 1,
        # ------ core transformer ------
        base_units: int = 64,
        num_blocks: int = 2,
        num_heads: int = 4,
        # ------ 1D attention ------
        window_size: int = 4,
        window_sizes: Union[List[List[int]], None] = None,
        # ------ 3D attention ------
        cuboid_size: Tuple[int, int, int] = (4, 4, 4),
        cross_cuboid_size: Tuple[int, int, int] = (4, 4, 4),
        # ------ projections / dropout ------
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        ffn_drop: float = 0.0,
        activation: str = "leaky",
        # ------ padding / embedding ------
        padding_type: str = "nearest",
        pos_embed_type: str = "t+h+w",
        # ------ downsample / upsample ------
        downsample_scale_1d: int = 2,
        downsample_scale_3d: Union[int, Tuple[int, int, int]] = (1, 1, 1),
        num_conv_layers: int = 2,
        **kwargs,
    ):
        """Build the module; see the class docstring for the arguments."""
        # Filter out any BaseConfig-incompatible keys from kwargs
        super().__init__()

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.c_out = c_out
        self.data_mode = data_mode
        self.input_height = input_height
        self.input_width = input_width
        self.base_units = base_units
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.window_size = window_size
        self.window_sizes = (
            window_sizes
            if window_sizes is not None
            else [[window_size, window_size]]
        )
        self.cuboid_size = tuple(cuboid_size)
        self.cross_cuboid_size = tuple(cross_cuboid_size)
        self.qkv_bias = qkv_bias
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop
        self.ffn_drop = ffn_drop
        self.activation = activation
        self.padding_type = padding_type
        self.pos_embed_type = pos_embed_type
        self.downsample_scale_1d = downsample_scale_1d
        self.downsample_scale_3d = downsample_scale_3d
        self.num_conv_layers = num_conv_layers

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to a dictionary."""
        d = super().to_dict()
        d.update({
            "seq_len": self.seq_len,
            "pred_len": self.pred_len,
            "enc_in": self.enc_in,
            "c_out": self.c_out,
            "data_mode": self.data_mode,
            "input_height": self.input_height,
            "input_width": self.input_width,
            "base_units": self.base_units,
            "num_blocks": self.num_blocks,
            "num_heads": self.num_heads,
            "window_size": self.window_size,
            "window_sizes": self.window_sizes,
            "cuboid_size": self.cuboid_size,
            "cross_cuboid_size": self.cross_cuboid_size,
            "qkv_bias": self.qkv_bias,
            "attn_drop": self.attn_drop,
            "proj_drop": self.proj_drop,
            "ffn_drop": self.ffn_drop,
            "activation": self.activation,
            "padding_type": self.padding_type,
            "pos_embed_type": self.pos_embed_type,
            "downsample_scale_1d": self.downsample_scale_1d,
            "downsample_scale_3d": self.downsample_scale_3d,
            "num_conv_layers": self.num_conv_layers,
        })
        return d


# --- Agentic capability declaration (Component 1). Authoritative per-model
# characterization, read by s_transformers_lib.capabilities via the generated
# capabilities.yaml cache. Derived from model evidence (config label_len,
# forward signature, Group-A time-mark access), NOT from the ranking project. ---
from ...interfaces.capabilities import ModelCapabilities  # noqa: E402

CAPABILITIES = ModelCapabilities(
    supports_regular_mts=True,
    supports_univariate=True,
    requires_time_marks=False,
    requires_exogenous=False,
    requires_irregular_times=False,
    requires_spatial_structure=False,
    is_pretrained_zeroshot=False,
    family="encoder_only",
)
