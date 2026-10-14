"""Configuration for Triformer model"""

from dataclasses import dataclass, field
from typing import Tuple

from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class TriformerConfig(ForecastBaseConfig):
    """
    Configuration for the Triformer model.

    Paper: "Triformer: Triangular, Variable-Specific Attentions for Long
    Sequence Multivariate Time Series Forecasting" (Cirstea et al., IJCAI 2022)
    Reference: https://arxiv.org/abs/2204.13767
    """

    # Sequence lengths
    seq_len: int = 96
    pred_len: int = 24

    # Input / output dimensions (num variables / nodes)
    enc_in: int = 7
    c_out: int = 7

    # Channel dimension
    hidden_size: int = 64

    # Multi-head attention
    num_attention_heads: int = 8

    # Patch sizes for the triangular multi-resolution structure.
    # seq_len must be divisible by the cumulative product at each level.
    patch_sizes: Tuple[int, ...] = (2, 4, 3)

    # Memory dimension for temporal embeddings and factorized weight generators
    mem_dim: int = 5

    # Whether to use factorized (variable-specific) weights for K/V projections
    factorized: bool = True

    # Skip-connection projection dimension
    skip_dim: int = 256

    # Dropout
    hidden_dropout_prob: float = 0.1

    # Gradient checkpointing
    use_gradient_checkpointing: bool = False

    def to_dict(self):
        """Return the configuration as a dict."""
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
    requires_time_marks=False,
    requires_exogenous=False,
    requires_irregular_times=False,
    requires_spatial_structure=False,
    is_pretrained_zeroshot=False,
    family="encoder_only",
)
