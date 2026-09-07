"""Configuration for Lag-Llama model."""

import dataclasses

from ...config.forecast_base_config import ForecastBaseConfig


@dataclasses.dataclass
class LagLlamaConfig(ForecastBaseConfig):
    """
    Configuration for a Lag-Llama style decoder-only forecasting model.

    Reference architecture:
    - https://github.com/time-series-foundation-models/lag-llama
    - https://arxiv.org/abs/2310.08278

    This implementation keeps core ideas (lags-as-covariates, causal decoder,
    RoPE-ready attention, probabilistic quantile outputs) and adapts them to
    this repository's unified local API.
    """

    # Task
    seq_len: int = 96
    pred_len: int = 24
    enc_in: int = 7
    c_out: int = 7

    # Decoder architecture
    n_layer: int = 4
    n_head: int = 4
    n_embd_per_head: int = 32
    d_ff_multiple_of: int = 256
    dropout: float = 0.0

    # Context/position options
    max_context_length: int = 2048
    use_rope: bool = True
    rope_theta: float = 10000.0

    # Lag covariates
    lags_seq: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 24)

    # Scaling options
    scaling: str = "mean"  # mean | std | none

    # Probabilistic outputs (quantiles)
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    use_pinball_loss: bool = True
    pinball_weight: float = 1.0

    # Runtime options
    use_gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.seq_len <= 0 or self.pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        if self.enc_in <= 0 or self.c_out <= 0:
            raise ValueError("enc_in and c_out must be positive")
        if self.n_layer <= 0 or self.n_head <= 0 or self.n_embd_per_head <= 0:
            raise ValueError("n_layer, n_head and n_embd_per_head must be positive")
        if self.max_context_length <= 0:
            raise ValueError("max_context_length must be positive")
        if len(self.lags_seq) == 0 or any(l <= 0 for l in self.lags_seq):
            raise ValueError("lags_seq must contain positive integers")
        if self.scaling not in {"mean", "std", "none"}:
            raise ValueError("scaling must be one of: mean, std, none")
        if len(self.quantiles) == 0 or any((q <= 0.0 or q >= 1.0) for q in self.quantiles):
            raise ValueError("quantiles must be in (0, 1)")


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
