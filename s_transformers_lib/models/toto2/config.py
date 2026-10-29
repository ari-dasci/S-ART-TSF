"""Configuration for the official Toto 2.0 pretrained model wrapper."""

import dataclasses
from typing import Any, Dict

from ...config.forecast_base_config import ForecastBaseConfig


@dataclasses.dataclass
class Toto2Config(ForecastBaseConfig):
    """Configuration for the zero-shot Toto 2.0 pretrained wrapper.

    This is NOT a re-implementation: the wrapper delegates all inference to the
    official ``toto-2`` package (importable module ``toto2``; install the
    umbrella package with ``pip install toto-models``) and loads weights from
    HuggingFace at runtime via ``from_pretrained`` (``PyTorchModelHubMixin``).
    Requires Python >=3.12, which runs every model of the library (see the package README).

    The model runs zero-shot: ``fit()`` is a no-op and no gradient updates are
    performed. Training hyperparameters inherited from ForecastBaseConfig are
    unused. Toto 2.0 is natively **multivariate** (joint time/variate attention)
    and probabilistic (quantile output head).

    HuggingFace model IDs for Toto 2.0 (u-μP-scaled, downloaded automatically):
        - Datadog/Toto-2.0-4m     (~4 M params, fastest / smoke tests)
        - Datadog/Toto-2.0-22m    (~22 M params, recommended balance)
        - Datadog/Toto-2.0-313m   (~313 M params)
        - Datadog/Toto-2.0-1B     (~1 B params)
        - Datadog/Toto-2.0-2.5B   (~2.5 B params, best accuracy)
    """

    # Core forecasting dimensions (must match the benchmark dataset).
    seq_len: int = 512
    pred_len: int = 96
    enc_in: int = 7
    c_out: int = 7

    # HuggingFace model identifier.
    model_id: str = "Datadog/Toto-2.0-22m"

    # Block-decode chunk size for the autoregressive quantile decoder. Must be
    # >= pred_len; the wrapper raises it to pred_len, rounded up to a multiple of
    # the 32-step patch, when necessary.
    decode_block_size: int = 768

    def __post_init__(self) -> None:
        """Validate the configuration.

        Raises:
            ValueError: If a size or ``decode_block_size`` is not positive.
        """
        if self.seq_len <= 0 or self.pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        if self.enc_in <= 0 or self.c_out <= 0:
            raise ValueError("enc_in and c_out must be positive")
        if self.decode_block_size <= 0:
            raise ValueError("decode_block_size must be positive")

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return dataclasses.asdict(self)


# --- Agentic capability declaration (Component 1). Authoritative per-model
# characterization, read by s_transformers_lib.capabilities via the generated
# capabilities.yaml cache. Toto 2.0 is a zero-shot, natively-multivariate
# foundation model with no time-mark / decoder-context requirement. ---
from ...interfaces.capabilities import ModelCapabilities  # noqa: E402

CAPABILITIES = ModelCapabilities(
    supports_regular_mts=True,
    supports_univariate=True,
    requires_time_marks=False,
    requires_exogenous=False,
    requires_irregular_times=False,
    requires_spatial_structure=False,
    is_pretrained_zeroshot=True,
    family="pretrained_zeroshot",
)
