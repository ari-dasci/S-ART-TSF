"""
CARD configuration.

This module defines the configuration class for the CARD model
(Channel Aligned Robust Blend Transformer), a patch-based Transformer
that combines dual-path attention (token-wise and channel-wise) with
EMA smoothing and dynamic projection for multivariate time series
forecasting.

Based on: https://github.com/wxie9/CARD
Paper: "CARD: Channel Aligned Robust Blend Transformer for Time Series Forecasting"
       https://arxiv.org/abs/2305.12095
"""

from typing import Dict, Any

from ...config.forecast_base_config import ForecastBaseConfig


class CARDConfig(ForecastBaseConfig):
    """
    Configuration class for CARD.

    CARD (Channel Aligned Robust Blend Transformer) introduces:

    - **Patch-based tokenisation**: the input is split into overlapping or
      non-overlapping patches and linearly projected to ``d_model``.
    - **Dual-path attention**: each encoder layer applies channel-aligned
      attention (across channels) followed by token-wise attention (across
      patches), both using EMA-smoothed queries/keys and dynamic projection.
    - **Head merging**: multi-head outputs are blended through a learned
      merge operation controlled by ``merge_size``.
    - **Instance normalisation**: per-channel mean/std normalisation with
      denormalisation at the output.

    Args:
        seq_len: Length of the input (encoder) sequence. Default: 96
        pred_len: Number of future steps to predict. Default: 96
        enc_in: Number of input channels / variates. Default: 7
        c_out: Number of output channels. If ``None``, defaults to ``enc_in``.
        d_model: Hidden dimension inside the Transformer. Default: 64
        d_ff: Feed-forward intermediate dimension. Default: 128
        n_heads: Number of attention heads. Default: 4
        e_layers: Number of encoder layers (dual-path blocks). Default: 2
        patch_len: Length of each patch. Default: 16
        stride: Stride for patch extraction. Default: 8
        dropout: Dropout probability. Default: 0.05
        momentum: Momentum for BatchNorm layers. Default: 0.1
        dp_rank: Rank for dynamic projection in attention. Default: 16
        merge_size: Number of groups for head merge. Default: 2
        alpha: Exponential smoothing factor for EMA attention. Default: 0.5
        use_statistic: If ``True`` a learned statistic token (from
            per-channel mean/std) is prepended instead of a CLS token.
            Default: ``True``
    """

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        enc_in: int = 7,
        c_out: int | None = None,
        d_model: int = 64,
        d_ff: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        patch_len: int = 16,
        stride: int = 8,
        dropout: float = 0.05,
        momentum: float = 0.1,
        dp_rank: int = 16,
        merge_size: int = 2,
        alpha: float = 0.5,
        use_statistic: bool = True,
        **kwargs,
    ):
        """Initialize CARD configuration.

        Args:
            seq_len: Length of the input (encoder) sequence.
            pred_len: Number of future steps to predict.
            enc_in: Number of input channels / variates.
            c_out: Number of output channels. Defaults to ``enc_in``.
            d_model: Hidden dimension of the Transformer.
            d_ff: Feed-forward intermediate dimension.
            n_heads: Number of attention heads.
            e_layers: Number of encoder layers.
            patch_len: Length of each patch.
            stride: Stride for patch extraction.
            dropout: Dropout probability.
            momentum: Momentum for BatchNorm layers.
            dp_rank: Rank for dynamic projection in attention.
            merge_size: Number of groups for head merge.
            alpha: Exponential smoothing factor for EMA attention.
            use_statistic: Whether to use a statistic token.
            **kwargs: Extra keyword arguments forwarded to :class:`BaseConfig`.
        """
        super().__init__(**kwargs)

        # Sequence lengths
        self.seq_len = seq_len
        self.pred_len = pred_len

        # Input / output dimensions
        self.enc_in = enc_in
        self.c_out = c_out if c_out is not None else enc_in

        # Transformer dimensions
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.e_layers = e_layers

        # Patching
        self.patch_len = patch_len
        self.stride = stride

        # Regularisation
        self.dropout = dropout
        self.momentum = momentum

        # CARD-specific attention
        self.dp_rank = dp_rank
        self.merge_size = merge_size
        self.alpha = alpha
        self.use_statistic = use_statistic

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary, including CARD-specific fields.

        Returns:
            Dictionary with all configuration parameters.
        """
        d = super().to_dict()
        d.update({
            'seq_len': self.seq_len,
            'pred_len': self.pred_len,
            'enc_in': self.enc_in,
            'c_out': self.c_out,
            'd_model': self.d_model,
            'd_ff': self.d_ff,
            'n_heads': self.n_heads,
            'e_layers': self.e_layers,
            'patch_len': self.patch_len,
            'stride': self.stride,
            'dropout': self.dropout,
            'momentum': self.momentum,
            'dp_rank': self.dp_rank,
            'merge_size': self.merge_size,
            'alpha': self.alpha,
            'use_statistic': self.use_statistic,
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
