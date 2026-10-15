"""Configuration for the official Chronos-2 pretrained model wrapper."""

import dataclasses
from typing import Any, Dict

from ...config.forecast_base_config import ForecastBaseConfig


@dataclasses.dataclass
class Chronos2Config(ForecastBaseConfig):
    """Configuration for the zero-shot Chronos-2 pretrained wrapper.

    This is the official Chronos-2 foundation model (Amazon, 2025; 120 M
    parameters, encoder-only, group attention).  Chronos-2 is meant to be used
    as a pretrained foundation model, so the library does not offer a
    from-scratch version.  All inference is delegated to the official
    ``chronos-forecasting`` package (``Chronos2Pipeline``); weights are loaded
    from HuggingFace at runtime.

    The model runs zero-shot: ``fit()`` is a no-op and no gradient updates
    are performed.  The point forecast is the median (0.5 quantile).

    Args:
        seq_len: Context length (time steps). Default: 96
        pred_len: Forecast horizon. Default: 96
        enc_in: Number of input channels. Default: 7
        c_out: Number of output channels. Default: 7
        model_id: HuggingFace identifier. Default: ``"amazon/chronos-2"``
        torch_dtype: ``"float32"``, ``"float16"`` or ``"bfloat16"``.
            Default: ``"float32"``
        multivariate: If ``True`` (default) the channels of each window are
            forecast jointly as one multivariate series, so the group
            attention shares information across them — Chronos-2's
            distinctive capability.  If ``False`` every channel is forecast
            as an independent univariate series (as Chronos-Bolt does).
        predict_batch_size: Number of series per forward pass of the
            pipeline (targets count individually). Raised automatically to
            at least the number of channels. Default: 256
    """

    # Core forecasting dimensions (must match the benchmark dataset).
    seq_len: int = 96
    pred_len: int = 96
    enc_in: int = 7
    c_out: int = 7

    # HuggingFace model identifier.
    model_id: str = "amazon/chronos-2"

    # Torch dtype passed to from_pretrained(). "float32" is safe on all GPUs.
    torch_dtype: str = "float32"

    # Joint (multivariate) vs. channel-independent inference.
    multivariate: bool = True

    # Series per pipeline forward pass.
    predict_batch_size: int = 256

    def __post_init__(self) -> None:
        """Validate the configuration.

        Raises:
            ValueError: If a size is not positive or the dtype is not supported, or
                ``predict_batch_size`` is not positive.
        """
        if self.seq_len <= 0 or self.pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        if self.enc_in <= 0 or self.c_out <= 0:
            raise ValueError("enc_in and c_out must be positive")
        if self.torch_dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("torch_dtype must be one of float32, float16, bfloat16")
        if self.predict_batch_size <= 0:
            raise ValueError("predict_batch_size must be positive")

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return dataclasses.asdict(self)


# --- Agentic capability declaration (Component 1). Authoritative per-model
# characterization, read by s_transformers_lib.capabilities via the generated
# capabilities.yaml cache. ---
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
