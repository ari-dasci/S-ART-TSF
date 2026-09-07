"""Configuration for Chronos-2 model."""

import dataclasses

from ...config.forecast_base_config import ForecastBaseConfig


@dataclasses.dataclass
class Chronos2Config(ForecastBaseConfig):
    """
    Configuration for Chronos-2 inspired universal forecasting model.

    Chronos-2 combines patch-based encoding, temporal self-attention,
    and group attention to support univariate, multivariate and
    covariate-informed forecasting in a unified architecture.

    Reference:
    - https://arxiv.org/abs/2510.15821
    - https://github.com/amazon-science/chronos-forecasting
    """

    # Sequence lengths
    seq_len: int = 96
    pred_len: int = 24

    # Channel dimensions
    enc_in: int = 7
    c_out: int = 7

    # Transformer dimensions
    d_model: int = 256
    n_heads: int = 8
    e_layers: int = 4
    d_ff: int = 512
    dropout: float = 0.1

    # Chronos-2 style patching
    input_patch_size: int = 16
    input_patch_stride: int = 8
    output_patch_size: int = 8
    max_output_patches: int = 16

    # Optional covariates / grouping
    n_future_covariates: int = 0
    use_group_attention: bool = True

    # Quantile forecasting head
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    use_pinball_loss: bool = False
    pinball_weight: float = 0.2

    # Numerical options
    use_revin: bool = True
    use_time_encoding: bool = True
    time_encoding_scale: float = 96.0

    # Memory options
    use_gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.seq_len <= 0 or self.pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        if self.enc_in <= 0 or self.c_out <= 0:
            raise ValueError("enc_in and c_out must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.input_patch_size <= 0 or self.input_patch_stride <= 0 or self.output_patch_size <= 0:
            raise ValueError("Patch sizes/stride must be positive")
        if self.max_output_patches <= 0:
            raise ValueError("max_output_patches must be positive")
        if len(self.quantiles) == 0:
            raise ValueError("quantiles cannot be empty")
        if any((q <= 0.0 or q >= 1.0) for q in self.quantiles):
            raise ValueError("All quantiles must be in (0, 1)")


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
