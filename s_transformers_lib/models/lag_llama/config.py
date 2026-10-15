"""Configuration for the official Lag-Llama pretrained model wrapper."""

import dataclasses
from typing import Any, Dict, List

from ...config.forecast_base_config import ForecastBaseConfig

# Lag indices derived from the union of GluonTS get_lags_for_frequency() across
# training frequencies (1min, 30min, 1h, 1D, 1W, 1ME, QE) with lag_ub=1000.
# These 90 lags yield input_dim = 90 + 2 = 92, matching embed_inputs.weight[144, 92].
_OFFICIAL_LAGS_SEQ: List[int] = [
    1, 8, 9, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30, 31,
    35, 36, 37, 47, 48, 49, 51, 52, 53, 56, 58, 59, 60, 61, 62, 71, 72, 73,
    84, 95, 96, 97, 103, 104, 105, 118, 119, 120, 121, 122, 143, 144, 145,
    155, 156, 157, 167, 168, 169, 178, 179, 180, 181, 182, 191, 192, 193,
    239, 240, 241, 287, 288, 289, 335, 336, 337, 363, 364, 365,
    503, 504, 505, 671, 672, 673, 719, 720, 721, 727, 728, 729,
]  # len = 90


@dataclasses.dataclass
class LagLlamaConfig(ForecastBaseConfig):
    """Configuration for the zero-shot Lag-Llama pretrained wrapper.

    Loads official pretrained weights from HuggingFace
    (``time-series-foundation-models/Lag-Llama``).  The weights are stored in
    ``model.safetensors`` format and do NOT require GluonTS or PyTorch Lightning
    at inference time.

    Architecture (derived from safetensors key shapes):
        d_model   = 144      (embed_inputs output / layernorm dim)
        n_layers  = 8        (layers.0 … layers.7)
        n_heads   = 8        (144 / 8 = head_dim 18)
        d_ff      = 512      (gate_proj / up_proj output)
        input_dim = 92       (90 lags + 2 static features)
        n_dist    = 3        (loc, scale, df for Student-t)

    The model predicts autoregressively: one step at a time, appending each
    median-quantile prediction back into the context before the next step.
    For long horizons this is slow (~pred_len × context forward passes).
    """

    # Core forecasting dimensions.
    seq_len: int = 512
    pred_len: int = 96
    enc_in: int = 1   # Lag-Llama is univariate; multi-channel → per-channel
    c_out: int = 1

    # HuggingFace repo and filename.
    hf_repo: str = "time-series-foundation-models/Lag-Llama"
    hf_filename: str = "model.safetensors"

    # Architecture hyperparameters (must match the checkpoint).
    d_model: int = 144
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 512
    n_dist: int = 3     # Student-t has 3 parameters: loc, scale, df

    # Lag indices — fixed at training time; must match input_dim=92.
    lags_seq: List[int] = dataclasses.field(
        default_factory=lambda: list(_OFFICIAL_LAGS_SEQ)
    )

    # Input normalisation (mean absolute scaling, same as official model).
    scaling: str = "mean"  # "mean" = mean-abs, "std" = std-based

    def __post_init__(self) -> None:
        """Validate the configuration.

        Raises:
            ValueError: If a length is not positive or ``d_model`` is not
                divisible by ``n_heads``.
        """
        if self.seq_len <= 0 or self.pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        n_lags = len(self.lags_seq)
        n_static = 2  # log(|loc|+1), log(scale)
        expected_input_dim = n_lags + n_static
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        # input_dim is not stored explicitly; derived at model-build time.

    def to_dict(self) -> Dict[str, Any]:
        """Return the configuration as a dict."""
        d = dataclasses.asdict(self)
        return d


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
