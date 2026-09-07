"""Configuration for the Temporal Fusion Transformer (TFT) model."""

from dataclasses import dataclass


@dataclass
class TFTConfig:
    """
    Configuration class for Temporal Fusion Transformer model.

    Paper: "Temporal Fusion Transformers for Interpretable
            Multi-horizon Time Series Forecasting"
           (Lim et al., 2021)
    https://arxiv.org/abs/1912.09363
    """

    # Input / Output dimensions
    seq_len: int = 96           # encoder (historical) length
    label_len: int = 48         # decoder label overlap (for batch compatibility)
    pred_len: int = 24          # prediction horizon (decoder steps)
    enc_in: int = 7             # observed input variables
    dec_in: int = 7             # decoder input variables (for batch compatibility)
    c_out: int = 7              # output variables
    d_mark: int = 4             # time feature / known input dimension

    # Model architecture
    d_model: int = 64           # hidden layer size
    n_heads: int = 4            # interpretable multi-head attention heads
    e_layers: int = 1           # number of self-attention stacks
    n_static: int = 0           # number of static covariates (0 = learnable)

    # Dropout
    dropout: float = 0.1

    # Gradient checkpointing
    use_gradient_checkpointing: bool = False

    def validate(self) -> "TFTConfig":
        """Validate configuration parameters."""
        assert self.seq_len > 0, "seq_len must be positive"
        assert self.label_len >= 0, "label_len must be non-negative"
        assert self.pred_len > 0, "pred_len must be positive"
        assert self.enc_in > 0, "enc_in must be positive"
        assert self.dec_in > 0, "dec_in must be positive"
        assert self.c_out > 0, "c_out must be positive"
        assert self.d_mark > 0, "d_mark must be positive"
        assert self.d_model > 0, "d_model must be positive"
        assert self.n_heads > 0, "n_heads must be positive"
        assert self.d_model % self.n_heads == 0, \
            "d_model must be divisible by n_heads"
        assert self.e_layers > 0, "e_layers must be positive"
        assert self.n_static >= 0, "n_static must be non-negative"
        assert 0 <= self.dropout < 1, "dropout must be in [0, 1)"
        return self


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
