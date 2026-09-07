"""Configuration for CATS model."""

from dataclasses import dataclass
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class CATSConfig(ForecastBaseConfig):
    """
    Configuration for CATS.

    CATS replaces self-attention with cross-attention only, using
    learnable dummy queries that attend to historical patches.

    See: https://arxiv.org/abs/2405.16877 (NeurIPS 2024)
    """

    # Sequence lengths
    seq_len: int = 96
    pred_len: int = 24

    # Channel dimensions
    enc_in: int = 7
    c_out: int = 7

    # Patching
    patch_len: int = 24
    stride: int = 24
    padding_patch: str = "end"  # 'end' or None

    # Architecture
    d_model: int = 128
    n_heads: int = 16
    n_layers: int = 3
    d_ff: int = 256

    # Dropout and masking
    dropout: float = 0.0
    attn_dropout: float = 0.0
    qam_start: float = 0.1
    qam_end: float = 0.5

    # Cross-attention options
    res_attention: bool = True
    independence: bool = False
    store_attn: bool = False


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
