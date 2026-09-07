"""Configuration for the Scaleformer model."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ScaleformerConfig:
    """
    Configuration class for Scaleformer model.

    Paper: "Scaleformer: Iterative Multi-scale Refining Transformers
            for Time Series Forecasting" (ICLR 2023)
    https://arxiv.org/abs/2206.04038
    """

    # Input / Output dimensions
    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 24
    enc_in: int = 7
    dec_in: int = 7
    c_out: int = 7

    # Model architecture (base transformer)
    d_model: int = 512
    d_ff: int = 2048
    n_heads: int = 8
    e_layers: int = 2
    d_layers: int = 1
    dropout: float = 0.05
    activation: str = "gelu"
    factor: int = 3

    # Multi-scale parameters
    scales: List[int] = field(default_factory=lambda: [8, 4, 2, 1])
    scale_factor: int = 2

    # Cross-scale normalization
    use_stdev_norm: bool = False

    # Embedding
    embed_type: str = "timeF"   # 'timeF', 'fixed', 'learned'
    freq: str = "h"             # time feature frequency
    n_time_features: int = 4    # number of temporal feature dims

    # Gradient checkpointing
    use_gradient_checkpointing: bool = False

    # Backbone selection
    backbone: str = "default"

    def validate(self) -> "ScaleformerConfig":
        """Validate configuration parameters."""
        assert self.seq_len > 0, "seq_len must be positive"
        assert self.label_len > 0, "label_len must be positive"
        assert self.pred_len > 0, "pred_len must be positive"
        assert self.enc_in > 0, "enc_in must be positive"
        assert self.dec_in > 0, "dec_in must be positive"
        assert self.c_out > 0, "c_out must be positive"
        assert self.d_model > 0, "d_model must be positive"
        assert self.n_heads > 0, "n_heads must be positive"
        assert self.d_model % self.n_heads == 0, \
            "d_model must be divisible by n_heads"
        assert self.e_layers > 0, "e_layers must be positive"
        assert self.d_layers > 0, "d_layers must be positive"
        assert self.d_ff > 0, "d_ff must be positive"
        assert 0 <= self.dropout < 1, "dropout must be in [0, 1)"
        assert self.activation in ("gelu", "relu"), \
            "activation must be 'gelu' or 'relu'"
        assert len(self.scales) >= 1, "scales must have at least one entry"
        assert all(s > 0 for s in self.scales), "all scales must be positive"
        assert self.scales == sorted(self.scales, reverse=True), \
            "scales must be sorted in descending order (coarse → fine)"
        assert self.scale_factor >= 2, "scale_factor must be >= 2"
        assert self.label_len <= self.seq_len, \
            "label_len must be <= seq_len"
        assert self.backbone in ("default",), \
            "backbone must be 'default'"
        # Ensure seq_len is divisible by the coarsest scale
        coarsest = self.scales[0]
        assert self.seq_len % coarsest == 0, \
            f"seq_len ({self.seq_len}) must be divisible by coarsest scale ({coarsest})"
        assert self.pred_len % coarsest == 0, \
            f"pred_len ({self.pred_len}) must be divisible by coarsest scale ({coarsest})"
        assert self.label_len % coarsest == 0, \
            f"label_len ({self.label_len}) must be divisible by coarsest scale ({coarsest})"
        # Multi-scale requires enc_in == dec_in == c_out (paper assumption)
        if len(self.scales) > 1:
            assert self.enc_in == self.c_out, \
                "enc_in must equal c_out when using multiple scales"
            assert self.dec_in == self.c_out, \
                "dec_in must equal c_out when using multiple scales"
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
