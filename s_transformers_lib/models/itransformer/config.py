"""Configuration for iTransformer model.

iTransformer: Inverted Transformers Are Effective for Time Series Forecasting.
Paper: https://arxiv.org/abs/2310.06625
"""

from dataclasses import dataclass
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class iTransformerConfig(ForecastBaseConfig):
    """
    Configuration for iTransformer model.

    iTransformer inverts the standard Transformer architecture by treating
    each variate (channel) as a token instead of each time step. This allows
    the self-attention mechanism to capture multivariate correlations while
    the feed-forward network learns nonlinear representations per variate.

    See: https://arxiv.org/abs/2310.06625
    """

    # Time series parameters
    seq_len: int = 96
    pred_len: int = 24

    # Feature dimensions
    enc_in: int = 7
    c_out: int = 7

    # Model architecture
    d_model: int = 512
    d_ff: int = 2048
    n_heads: int = 8
    e_layers: int = 3
    dropout: float = 0.1
    activation: str = "gelu"

    # iTransformer-specific
    use_norm: bool = True
    output_attention: bool = False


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
