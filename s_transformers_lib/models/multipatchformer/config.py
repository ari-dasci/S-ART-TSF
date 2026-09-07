"""Configuration for MultiPatchFormer model.

MultiPatchFormer: A Multi-Scale Multi-Patch Transformer for time series forecasting.
Paper: https://www.nature.com/articles/s41598-024-82417-4
"""

from dataclasses import dataclass
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class MultiPatchFormerConfig(ForecastBaseConfig):
    """
    Configuration for MultiPatchFormer model.

    MultiPatchFormer uses multi-scale patch embeddings to capture patterns
    at different resolutions, temporal self-attention for within-channel
    modelling, channel-wise attention for cross-channel interactions,
    and a semi-autoregressive decoder for sequential prediction.

    See: https://www.nature.com/articles/s41598-024-82417-4
    """

    # Time series parameters
    seq_len: int = 96
    pred_len: int = 24

    # Feature dimensions
    enc_in: int = 7
    c_out: int = 7

    # Model architecture
    d_model: int = 512
    d_ff: int = 512
    n_heads: int = 8
    e_layers: int = 2
    dropout: float = 0.1

    # Multi-scale patch parameters (4 scales by default)
    patch_sizes: tuple = (8, 16, 24, 32)
    patch_strides: tuple = (8, 8, 7, 6)

    # Semi-autoregressive output
    n_sar_steps: int = 8

    # Causal masking in attention
    use_causal: bool = True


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
