"""Configuration for Autoformer model"""

from dataclasses import dataclass
from typing import Union
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class AutoformerConfig(ForecastBaseConfig):
    """
    Configuration for Autoformer model.
    
    Extends BaseConfig with Autoformer-specific parameters.
    Autoformer uses Auto-Correlation mechanism and progressive decomposition
    for long-term time series forecasting.
    
    See: https://arxiv.org/abs/2106.13008
    """

    # Time series parameters
    seq_len: int = 96  # Input sequence length
    label_len: int = 48  # Start token length (for decoder input)
    pred_len: int = 24  # Prediction sequence length

    # Feature dimensions
    enc_in: int = 7  # Encoder input size (number of features)
    dec_in: int = 7  # Decoder input size
    c_out: int = 7  # Output size

    # Model architecture
    d_model: int = 512  # Hidden dimension
    d_ff: int = 2048  # Feed-forward dimension
    n_heads: int = 8  # Number of attention heads
    e_layers: int = 2  # Number of encoder layers
    d_layers: int = 1  # Number of decoder layers

    # Autoformer-specific parameters
    moving_avg: int = 25  # Moving average window size for decomposition
    factor: int = 3  # Factor for AutoCorrelation

    # Time features
    embed_type: str = "timeF"  # 'timeF', 'fixed', 'learned'
    freq: str = "h"  # frequency for time features: 's','t','h','d','b','w','m'

    # dropout
    dropout: float = 0.1

    # Activation function
    activation: str = "gelu"  # 'relu' or 'gelu'

    # Output
    output_attention: bool = False  # Whether to output attention weights

    def to_dict(self):
        """Convert config to dictionary"""
        d = super().to_dict()
        return d


# --- Agentic capability declaration (Component 1). Authoritative per-model
# characterization, read by s_transformers_lib.capabilities via the generated
# capabilities.yaml cache. Derived from model evidence (config label_len,
# forward signature, Group-A time-mark access), NOT from the ranking project. ---
from ...interfaces.capabilities import ModelCapabilities  # noqa: E402

CAPABILITIES = ModelCapabilities(
    supports_regular_mts=True,
    supports_univariate=True,
    requires_time_marks=True,
    requires_exogenous=False,
    requires_irregular_times=False,
    requires_spatial_structure=False,
    is_pretrained_zeroshot=False,
    family="seq2seq",
)
