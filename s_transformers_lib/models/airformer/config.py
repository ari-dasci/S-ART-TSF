"""
AirFormer configuration.

This module defines the configuration class for the AirFormer model,
a spatio-temporal Transformer that uses causal temporal attention,
spatial attention, and optional stochastic latent variables for
time series forecasting.

Based on: https://github.com/yoshall/AirFormer
Paper: "AirFormer: Predicting Nationwide Air Quality in China with Transformers"
       https://arxiv.org/abs/2211.15979 / https://ojs.aaai.org/index.php/AAAI/article/view/26676
"""

from typing import Dict, Any

from ...config.forecast_base_config import ForecastBaseConfig


class AirFormerConfig(ForecastBaseConfig):
    """
    Configuration class for AirFormer.

    AirFormer is a spatio-temporal Transformer that combines causal temporal
    multi-head self-attention (CT-MSA), spatial multi-head self-attention
    (S-MSA), and an optional stochastic latent variable model for
    probabilistic forecasting.

    Args:
        seq_len: Length of the input (encoder) sequence. Default: 96
        pred_len: Number of future steps to predict. Default: 96
        enc_in: Number of input channels / variates. Default: 7
        c_out: Number of output channels. If ``None``, defaults to ``enc_in``.
        d_model: Hidden channel dimension inside the Transformer. Default: 32
        n_heads: Number of attention heads. Default: 2
        e_layers: Number of stacked encoder blocks. Default: 4
        d_ff: Intermediate (feed-forward) dimension multiplier. The actual
            feed-forward hidden size is ``d_model * mlp_expansion``.
            Default: 64
        dropout: Dropout probability. Default: 0.3
        spatial_flag: Whether to use spatial attention blocks. Default: True
        stochastic_flag: Whether to use the stochastic latent variable
            model. Default: True
        window_size: Window size for the causal temporal attention.
            If ``None``, full-length causal attention is used. Default: ``None``
        mlp_expansion: Expansion factor for the feed-forward network inside
            each Transformer block. Default: 2
        end_channels: Hidden dimension of the output projection MLP.
            Default: 512
        logvar_clamp: If set, the log-variance of every latent layer is
            clamped to ``[-logvar_clamp, +logvar_clamp]``.  The stochastic
            block computes ``exp(logvar)`` and divides by ``exp(logvar_prior)``
            with an otherwise unbounded log-variance; on inputs with extreme
            outliers (e.g. the weather dataset, up to ~190 standard
            deviations after scaling) it reaches ~1e8 within three training
            steps and the loss becomes ``inf``/NaN.  ``None`` keeps the
            original unbounded behaviour.  Where the log-variance stays
            inside the bound the clamp is a no-op.  Default: ``None``
    """

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        enc_in: int = 7,
        c_out: int | None = None,
        d_model: int = 32,
        n_heads: int = 2,
        e_layers: int = 4,
        d_ff: int = 64,
        dropout: float = 0.3,
        spatial_flag: bool = True,
        stochastic_flag: bool = True,
        window_size: int | None = None,
        mlp_expansion: int = 2,
        end_channels: int = 512,
        logvar_clamp: float | None = None,
        **kwargs,
    ):
        """Initialize AirFormer configuration.

        Args:
            seq_len: Length of the input (encoder) sequence.
            pred_len: Number of future steps to predict.
            enc_in: Number of input channels / variates.
            c_out: Number of output channels. Defaults to ``enc_in``.
            d_model: Hidden dimension of the Transformer.
            n_heads: Number of attention heads.
            e_layers: Number of stacked encoder blocks.
            d_ff: Feed-forward hidden dimension.
            dropout: Dropout probability.
            spatial_flag: Whether to use spatial attention.
            stochastic_flag: Whether to use stochastic latent variables.
            window_size: Window size for causal temporal attention.
            mlp_expansion: Expansion factor for the feed-forward network.
            end_channels: Hidden dimension of the output projection.
            logvar_clamp: Bound for the latent log-variance (``None`` = none).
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
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_ff = d_ff
        self.dropout = dropout

        # AirFormer-specific
        self.spatial_flag = spatial_flag
        self.stochastic_flag = stochastic_flag
        self.window_size = window_size
        self.mlp_expansion = mlp_expansion
        self.end_channels = end_channels
        self.logvar_clamp = logvar_clamp

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary, including AirFormer-specific fields.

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
            'n_heads': self.n_heads,
            'e_layers': self.e_layers,
            'd_ff': self.d_ff,
            'dropout': self.dropout,
            'spatial_flag': self.spatial_flag,
            'stochastic_flag': self.stochastic_flag,
            'window_size': self.window_size,
            'mlp_expansion': self.mlp_expansion,
            'end_channels': self.end_channels,
            'logvar_clamp': self.logvar_clamp,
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
