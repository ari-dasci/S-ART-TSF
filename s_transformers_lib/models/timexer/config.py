"""Configuration for the TimeXer model.

Paper: "TimeXer: Empowering Transformers for Time Series Forecasting
        with Exogenous Variables" (Wang et al., NeurIPS 2024)
https://arxiv.org/abs/2402.19072
"""

from dataclasses import dataclass


@dataclass
class TimeXerConfig:
    """
    Configuration for TimeXer.

    TimeXer uses patch-level representations for endogenous variables and
    variate-level (inverted) representations for exogenous variables, with
    a learnable global token as a bridge between the two via cross-attention.
    """

    # Input / Output dimensions
    seq_len: int = 96
    pred_len: int = 24
    enc_in: int = 7          # total number of input variables
    c_out: int = 7           # number of output variables
    d_mark: int = 4          # time-feature dimension (x_mark columns)

    # Model architecture
    d_model: int = 512
    d_ff: int = 2048
    n_heads: int = 8
    e_layers: int = 2
    patch_len: int = 16
    dropout: float = 0.1
    activation: str = "relu"

    # Forecasting mode
    features: str = "M"      # "M" = multivariate-to-multivariate
                              # "MS" = multivariate-to-single (last var is target)

    # Instance normalization (RevIN-style)
    use_norm: bool = True

    # Gradient checkpointing
    use_gradient_checkpointing: bool = False

    def validate(self) -> "TimeXerConfig":
        """Validate configuration parameters."""
        assert self.seq_len > 0, "seq_len must be positive"
        assert self.pred_len > 0, "pred_len must be positive"
        assert self.enc_in > 0, "enc_in must be positive"
        assert self.c_out > 0, "c_out must be positive"
        assert self.d_mark >= 0, "d_mark must be non-negative"
        assert self.d_model > 0, "d_model must be positive"
        assert self.d_ff > 0, "d_ff must be positive"
        assert self.n_heads > 0, "n_heads must be positive"
        assert self.d_model % self.n_heads == 0, \
            "d_model must be divisible by n_heads"
        assert self.e_layers > 0, "e_layers must be positive"
        assert self.patch_len > 0, "patch_len must be positive"
        assert self.patch_len <= self.seq_len, \
            "patch_len must be <= seq_len"
        assert self.seq_len % self.patch_len == 0, \
            "seq_len must be divisible by patch_len"
        assert 0 <= self.dropout < 1, "dropout must be in [0, 1)"
        assert self.activation in ("relu", "gelu"), \
            "activation must be 'relu' or 'gelu'"
        assert self.features in ("M", "MS"), \
            "features must be 'M' or 'MS'"
        return self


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
    family="exogenous_aware",
)
