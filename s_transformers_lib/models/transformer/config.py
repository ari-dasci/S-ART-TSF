"""Configuration for Vanilla Transformer model"""

from dataclasses import dataclass
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class TransformerConfig(ForecastBaseConfig):
    """
    Configuration for the Vanilla Transformer model adapted for time series forecasting.

    Paper: "Attention Is All You Need" (Vaswani et al., NeurIPS 2017)
    Reference: https://arxiv.org/abs/1706.03762
    """

    # Sequence lengths
    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 24

    # Input / output dimensions
    enc_in: int = 7
    dec_in: int = 7
    c_out: int = 7

    # Model dimensions (override BaseConfig defaults)
    hidden_size: int = 512
    num_attention_heads: int = 8
    num_hidden_layers: int = 2        # encoder layers
    num_decoder_layers: int = 1       # decoder layers
    intermediate_size: int = 2048     # d_ff

    # Dropout
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1

    # Activation
    hidden_act: str = "relu"          # "relu" or "gelu"

    # Time feature embedding
    embed_type: str = "timeF"         # "timeF", "fixed", "learned"
    freq: str = "h"                   # frequency for time features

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
    requires_time_marks=True,
    requires_exogenous=False,
    requires_irregular_times=False,
    requires_spatial_structure=False,
    is_pretrained_zeroshot=False,
    family="seq2seq",
)
