"""Configuration for the Quatformer model."""

from dataclasses import dataclass
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class QuatformerConfig(ForecastBaseConfig):
    """
    Configuration for Quatformer (KDD 2022).

    Quaternion-based attention that learns periodic rotation
    parameters (omega, theta) to capture complicated periodical
    patterns in time series.
    """

    # Sequence lengths
    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 24

    # Channel dimensions
    enc_in: int = 7
    dec_in: int = 7
    c_out: int = 7

    # Model dimensions
    d_model: int = 512
    n_heads: int = 8
    e_layers: int = 2
    d_layers: int = 1
    d_ff: int = 2048

    # Attention / quaternion params
    dropout: float = 0.05
    n_periods: int = 2
    period_type: str = "variant"   # 'variant' or 'invariant'
    output_attention: bool = False

    # Regularization strength
    lambda_1: float = 1.0   # omega penalty weight
    lambda_2: float = 1.0   # theta penalty weight

    # Embedding
    embed: str = "timeF"   # 'fixed', 'learned', or 'timeF'
    freq: str = "h"

    # Decomposition
    moving_avg: int = 25
    order: int = 1

    # Activation
    activation: str = "gelu"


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
