"""Configuration for ETSformer model.

ETSformer: Exponential Smoothing Transformers for Time-series Forecasting.
Paper: https://arxiv.org/abs/2202.01381
"""

from dataclasses import dataclass
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class ETSformerConfig(ForecastBaseConfig):
    """
    Configuration for ETSformer model.

    ETSformer exploits the principle of exponential smoothing to replace
    the standard self-attention with Exponential Smoothing Attention (ESA)
    and Frequency Attention (FA). The model decomposes time series into
    interpretable level, growth and seasonality components.

    See: https://arxiv.org/abs/2202.01381
    """

    # Time series parameters
    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 24

    # Feature dimensions
    enc_in: int = 7
    c_out: int = 7

    # Model architecture
    d_model: int = 512
    d_ff: int = 2048
    n_heads: int = 8
    e_layers: int = 2
    d_layers: int = 2  # Must equal e_layers

    # ETSformer-specific
    K: int = 3  # Top-K frequencies for Fourier (season) layer
    dropout: float = 0.1
    activation: str = "sigmoid"  # Activation in feedforward

    # Data augmentation
    std: float = 0.2  # Jitter / scale / shift noise std when training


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
    family="seq2seq",
)
