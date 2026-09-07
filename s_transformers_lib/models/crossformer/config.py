"""
Crossformer configuration.

This module defines the configuration class for the Crossformer model,
a Transformer that utilises Cross-Dimension Dependency for multivariate
time series forecasting.

Based on: https://github.com/Thinklab-SJTU/Crossformer
Paper: "Crossformer: Transformer Utilizing Cross-Dimension Dependency
        for Multivariate Time Series Forecasting" — ICLR 2023
"""

from typing import Dict, Any

from ...config.forecast_base_config import ForecastBaseConfig


class CrossformerConfig(ForecastBaseConfig):
    """
    Configuration class for Crossformer.

    Crossformer introduces three key innovations for multivariate time
    series forecasting:

    - **DSW (Dimension-Segment-Wise) Embedding**: segments each univariate
      series into fixed-length patches and embeds them independently.
    - **TSA (Two-Stage Attention) Layer**: first applies *Cross-Time*
      self-attention to each dimension, then uses a learnable *router*
      mechanism to exchange information *Cross-Dimension*.
    - **HED (Hierarchical Encoder-Decoder)**: the encoder progressively
      merges adjacent segments to capture multi-scale patterns; the
      decoder predicts at each scale and sums.

    Args:
        seq_len: Length of the input (encoder) sequence. Default: 96
        pred_len: Number of future steps to predict. Default: 96
        enc_in: Number of input channels / variates. Default: 7
        c_out: Number of output channels. If ``None``, defaults to ``enc_in``.
        seg_len: Length of each DSW segment. Default: 6
        win_size: Window size for segment merging in HED. Default: 2
        factor: Number of router vectors in Cross-Dimension Stage.
            Default: 10
        d_model: Hidden dimension of the Transformer. Default: 256
        d_ff: Feed-forward hidden dimension. Default: 512
        n_heads: Number of attention heads. Default: 4
        e_layers: Number of encoder scale-blocks. The decoder will have
            ``e_layers + 1`` layers. Default: 3
        dropout: Dropout probability. Default: 0.2
        baseline: Whether to subtract the input mean as a baseline
            and add it back to the output. Default: ``False``
    """

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        enc_in: int = 7,
        c_out: int | None = None,
        seg_len: int = 6,
        win_size: int = 2,
        factor: int = 10,
        d_model: int = 256,
        d_ff: int = 512,
        n_heads: int = 4,
        e_layers: int = 3,
        dropout: float = 0.2,
        baseline: bool = False,
        **kwargs,
    ):
        """Initialize Crossformer configuration.

        Args:
            seq_len: Length of the input (encoder) sequence.
            pred_len: Number of future steps to predict.
            enc_in: Number of input channels / variates.
            c_out: Number of output channels. Defaults to ``enc_in``.
            seg_len: Length of each DSW segment.
            win_size: Window size for segment merging.
            factor: Number of Cross-Dimension routers.
            d_model: Hidden dimension.
            d_ff: Feed-forward hidden dimension.
            n_heads: Number of attention heads.
            e_layers: Number of encoder scale-blocks.
            dropout: Dropout probability.
            baseline: Use input-mean baseline.
            **kwargs: Extra keyword arguments forwarded to :class:`BaseConfig`.
        """
        super().__init__(**kwargs)

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.c_out = c_out if c_out is not None else enc_in
        self.seg_len = seg_len
        self.win_size = win_size
        self.factor = factor
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.dropout = dropout
        self.baseline = baseline

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary.

        Returns:
            Dictionary with all configuration parameters.
        """
        d = super().to_dict()
        d.update({
            'seq_len': self.seq_len,
            'pred_len': self.pred_len,
            'enc_in': self.enc_in,
            'c_out': self.c_out,
            'seg_len': self.seg_len,
            'win_size': self.win_size,
            'factor': self.factor,
            'd_model': self.d_model,
            'd_ff': self.d_ff,
            'n_heads': self.n_heads,
            'e_layers': self.e_layers,
            'dropout': self.dropout,
            'baseline': self.baseline,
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
