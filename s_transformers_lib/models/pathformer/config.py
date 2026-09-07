"""Configuration for Pathformer model."""

from dataclasses import dataclass, field
from typing import Tuple

from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class PathformerConfig(ForecastBaseConfig):
    """
    Configuration for Pathformer: Multi-scale Transformers with
    Adaptive Pathways for Time Series Forecasting.

    See: https://arxiv.org/abs/2402.05956  (ICLR 2024)
    """

    # Sequence lengths
    seq_len: int = 96
    pred_len: int = 96

    # Channel dimensions
    enc_in: int = 7
    c_out: int = 7

    # Model dimensions
    d_model: int = 16
    d_ff: int = 64

    # Multi-scale layers
    layer_nums: int = 3
    patch_size_list: Tuple[Tuple[int, ...], ...] = (
        (16, 12, 8, 32),
        (12, 8, 6, 4),
        (8, 6, 4, 2),
    )
    k: int = 2  # top-K experts selected per sample

    # Normalization
    revin: bool = True
    batch_norm: bool = False

    # Regularisation
    dropout: float = 0.1
    noisy_gating: bool = True
    balance_loss_coef: float = 1e-2

    # Architecture options
    residual_connection: bool = False

    # Decomposition / Fourier
    fourier_k: int = 3
    decomp_kernels: Tuple[int, ...] = (4, 8, 12)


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
