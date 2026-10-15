"""Configuration for the official Chronos-Bolt pretrained model wrapper."""

import dataclasses
from typing import Any, Dict

from ...config.forecast_base_config import ForecastBaseConfig


@dataclasses.dataclass
class ChronoBoltConfig(ForecastBaseConfig):
    """Configuration for the zero-shot Chronos-Bolt pretrained wrapper.

    This is not Chronos-2 (see ``chronos2``); Chronos-Bolt is its predecessor. This wrapper
    delegates all inference to the official ``chronos-forecasting`` package
    (``ChronosBoltPipeline``) and loads weights from HuggingFace at runtime.

    The model runs zero-shot: ``fit()`` is a no-op and no gradient updates
    are performed. All training hyperparameters (lr, weight_decay, etc.) are
    inherited from ForecastBaseConfig but are unused.

    HuggingFace model IDs for Chronos-Bolt (all free, 9–205 M params):
        - amazon/chronos-bolt-tiny   (~9 M params, fastest)
        - amazon/chronos-bolt-mini   (~21 M params)
        - amazon/chronos-bolt-small  (~48 M params, recommended)
        - amazon/chronos-bolt-base   (~205 M params, best accuracy)
    """

    # Core forecasting dimensions (must match the benchmark dataset).
    seq_len: int = 512
    pred_len: int = 96
    enc_in: int = 7
    c_out: int = 7

    # HuggingFace model identifier.
    model_id: str = "amazon/chronos-bolt-small"

    # Torch dtype passed to from_pretrained(). "float32" is safe on all GPUs.
    # Use "bfloat16" only on Ampere+ (A100) for speed; V100 does not support bf16.
    torch_dtype: str = "float32"

    def __post_init__(self) -> None:
        """Validate the configuration.

        Raises:
            ValueError: If a size is not positive or the dtype is not supported.
        """
        if self.seq_len <= 0 or self.pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        if self.enc_in <= 0 or self.c_out <= 0:
            raise ValueError("enc_in and c_out must be positive")
        if self.torch_dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("torch_dtype must be one of float32, float16, bfloat16")

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return dataclasses.asdict(self)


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
    is_pretrained_zeroshot=True,
    family="pretrained_zeroshot",
)
