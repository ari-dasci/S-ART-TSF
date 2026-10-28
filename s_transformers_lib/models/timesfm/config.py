"""Configuration for the official TimesFM pretrained model wrapper."""

import dataclasses
from typing import Any, Dict

from ...config.forecast_base_config import ForecastBaseConfig

#: Checkpoint of TimesFM 3.0 (Google Research, 2026), the default.
TIMESFM3_MODEL_ID = "google/timesfm-3.0-pytorch"
#: Checkpoint of TimesFM 2.5, the latest one whose weights are Apache-2.0.
TIMESFM25_MODEL_ID = "google/timesfm-2.5-200m-pytorch"


@dataclasses.dataclass
class TimesFMConfig(ForecastBaseConfig):
    """Configuration for the zero-shot TimesFM pretrained wrapper.

    The wrapper delegates all inference to Google Research's official
    ``timesfm`` package and loads the weights from HuggingFace at run time:
    ``fit()`` is a no-op and no gradient updates are performed. The training
    hyper-parameters inherited from ``ForecastBaseConfig`` are unused.

    Two checkpoints are supported, chosen by ``model_id``:

    * ``google/timesfm-3.0-pytorch`` (default; ~0.3 B parameters): forecasts
      the channels of a window jointly when ``multivariate=True``. Its weights
      are released under the **TimesFM Non-Commercial License v1.0**
      (non-commercial, non-production use).
    * ``google/timesfm-2.5-200m-pytorch`` (~200 M parameters): univariate
      (each channel is an independent series), weights under Apache-2.0.

    Attributes:
        seq_len: Context length given to the model (it accepts up to 15 360
            points with 3.0 and 16 384 with 2.5).
        pred_len: Forecast horizon.
        enc_in: Number of input channels.
        c_out: Number of output channels (equal to ``enc_in``).
        model_id: HuggingFace checkpoint (see above) or a local directory.
        multivariate: TimesFM 3.0 only: forecast the ``C`` channels of a window
            as one multivariate series (cross-variate attention, at most 32
            variates per forward pass; more are processed in chunks). With
            ``False`` every channel is an independent univariate series.
        predict_batch_size: Series (3.0: windows) per forward pass.
    """

    # Core forecasting dimensions (must match the dataset).
    seq_len: int = 512
    pred_len: int = 96
    enc_in: int = 7
    c_out: int = 7

    # HuggingFace checkpoint.
    model_id: str = TIMESFM3_MODEL_ID

    # TimesFM 3.0: forecast the channels of a window jointly.
    multivariate: bool = True

    # Inference batch size (the official default of TimesFM 3.0 is 4).
    predict_batch_size: int = 32

    def __post_init__(self) -> None:
        """Validate the configuration.

        Raises:
            ValueError: If a size or the batch size is not positive.
        """
        if self.seq_len <= 0 or self.pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        if self.enc_in <= 0 or self.c_out <= 0:
            raise ValueError("enc_in and c_out must be positive")
        if self.predict_batch_size <= 0:
            raise ValueError("predict_batch_size must be positive")

    @property
    def is_timesfm25(self) -> bool:
        """Whether ``model_id`` names a TimesFM 2.5 checkpoint (univariate API)."""
        return "timesfm-2.5" in self.model_id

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
