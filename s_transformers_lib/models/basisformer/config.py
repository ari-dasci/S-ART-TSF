"""Configuration for BasisFormer model."""

from dataclasses import dataclass, field
from typing import List
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class BasisFormerConfig(ForecastBaseConfig):
    """
    Configuration for BasisFormer.

    BasisFormer learns a set of interpretable basis functions and uses
    bidirectional cross-attention to represent series as weighted sums of
    those bases.

    See: https://openreview.net/forum?id=xx3qRKvG0T (NeurIPS 2023)
    """

    # Sequence lengths
    seq_len: int = 96
    pred_len: int = 24

    # Channel dimensions
    enc_in: int = 7
    c_out: int = 7

    # Architecture
    d_model: int = 512
    n_heads: int = 8
    basis_nums: int = 32
    block_nums: int = 2
    bottle: int = 4
    map_bottleneck: int = 256
    d_ff: int = 2048

    # Regularisation
    tau: float = 0.5
    dropout: float = 0.05

    # Multivariate support
    is_ms: bool = False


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
