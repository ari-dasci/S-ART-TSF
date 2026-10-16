"""Configuration for the official Lag-Llama pretrained model wrapper."""

import dataclasses
from typing import Any, Dict, List, Optional, Tuple

from ...config.forecast_base_config import ForecastBaseConfig

# The 84 lag indices of the released checkpoint, copied from its hyper-parameters
# (``lag-llama.ckpt`` -> ``hyper_parameters.model_kwargs.lags_seq``). They are
# 0-based: index 0 is the value at the current position itself, index k the value
# k steps earlier. 84 lags + 2 scaling features + 6 calendar features = the 92
# inputs of the checkpoint's embedding layer.
_OFFICIAL_LAGS_SEQ: List[int] = [
    0, 7, 8, 10, 11, 12, 13, 14, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 34, 35, 36,
    46, 47, 48, 50, 51, 52, 55, 57, 58, 59, 60, 61, 70, 71, 72, 83, 94, 95, 96, 102, 103,
    104, 117, 118, 119, 120, 121, 142, 143, 144, 154, 155, 156, 166, 167, 168, 177, 178,
    179, 180, 181, 334, 335, 336, 362, 363, 364, 502, 503, 504, 670, 671, 672, 718, 719,
    720, 726, 727, 728, 1090, 1091, 1092,
]  # len = 84

#: Number of calendar features the checkpoint was trained with (GluonTS
#: ``time_features_from_frequency_str("S")``).
N_TIME_FEATURES = 6

#: Quantile levels returned by ``predict(..., return_quantiles=True)``: the median
#: and the bounds of central 30-95 % intervals.
_DEFAULT_QUANTILES: Tuple[float, ...] = (
    0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.5, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975,
)


@dataclasses.dataclass
class LagLlamaConfig(ForecastBaseConfig):
    """Configuration for the zero-shot Lag-Llama pretrained wrapper.

    Loads the official weights from HuggingFace
    (``time-series-foundation-models/Lag-Llama``, ``model.safetensors``; the same
    tensors as the official ``lag-llama.ckpt``) and reproduces the official
    implementation (github.com/time-series-foundation-models/lag-llama,
    ``lag_llama/model/module.py``) without GluonTS or PyTorch Lightning.

    The defaults are the hyper-parameters stored in the official checkpoint:
    8 layers, 9 heads of 16 dimensions (width 144), SwiGLU MLP of width 512,
    84 lags, robust scaling (median and interquartile range), 6 calendar
    features, a context of 32 positions and a Student-t output.

    Args:
        seq_len: Length of the input window the caller passes. The model uses
            its last ``context_length + max(lags_seq)`` (= 1124) values; shorter
            inputs are left-padded and the padding is ignored by the scaler, as
            in the official predictor.
        pred_len: Forecast horizon (decoded one step at a time).
        enc_in: Number of input channels; each is forecast as its own series.
        c_out: Number of output channels (equal to ``enc_in``).
        hf_repo: HuggingFace repository of the weights.
        hf_filename: Weights file in that repository.
        context_length: Positions the transformer attends over (32 in the
            checkpoint).
        n_layer: Decoder layers.
        n_head: Attention heads.
        n_embd_per_head: Width of each head (model width = ``n_head * n_embd_per_head``).
        lags_seq: 0-based lag indices (84 for the checkpoint).
        scaling: ``"robust"`` (median / IQR, the checkpoint's), ``"mean"``
            (mean absolute value) or ``"std"``.
        rope_scaling_factor: Linear RoPE scaling factor for contexts longer than
            the checkpoint's (``None``: no scaling, as in the checkpoint).
        decoding: ``"greedy"``: each step appends the mean of the predicted
            Student-t to the context (the official single-pass mode;
            deterministic, one pass per step); quantiles come from each step's
            distribution. ``"sample"``: ``num_samples`` sample paths (the
            official default mode); the forecast is their median and the
            quantiles are theirs; ``num_samples`` times more work.
        num_samples: Sample paths for ``decoding="sample"``.
        seed: Random seed of the sample paths.
        quantile_levels: Levels returned with ``return_quantiles=True``
            (must include 0.5).
    """

    # Core forecasting dimensions.
    seq_len: int = 1124
    pred_len: int = 96
    enc_in: int = 1   # Lag-Llama is univariate; multi-channel inputs are forecast per channel
    c_out: int = 1

    # HuggingFace repo and filename.
    hf_repo: str = "time-series-foundation-models/Lag-Llama"
    hf_filename: str = "model.safetensors"

    # Hyper-parameters of the released checkpoint (must match it).
    context_length: int = 32
    n_layer: int = 8
    n_head: int = 9
    n_embd_per_head: int = 16
    lags_seq: List[int] = dataclasses.field(default_factory=lambda: list(_OFFICIAL_LAGS_SEQ))
    scaling: str = "robust"
    rope_scaling_factor: Optional[float] = None

    # Decoding.
    decoding: str = "greedy"
    num_samples: int = 100
    seed: int = 0
    quantile_levels: Tuple[float, ...] = _DEFAULT_QUANTILES

    def __post_init__(self) -> None:
        """Validate the configuration.

        Raises:
            ValueError: If a length is not positive, an option is unknown, the
                lags are not non-negative, or the quantile levels lack 0.5.
        """
        if self.seq_len <= 0 or self.pred_len <= 0 or self.context_length <= 0:
            raise ValueError("seq_len, pred_len and context_length must be positive")
        if self.scaling not in ("robust", "mean", "std"):
            raise ValueError(f"scaling must be 'robust', 'mean' or 'std', got {self.scaling!r}")
        if self.decoding not in ("greedy", "sample"):
            raise ValueError(f"decoding must be 'greedy' or 'sample', got {self.decoding!r}")
        if self.num_samples < 1:
            raise ValueError("num_samples must be at least 1")
        if not self.lags_seq or min(self.lags_seq) < 0:
            raise ValueError("lags_seq must be non-empty 0-based lag indices")
        if self.rope_scaling_factor is not None and self.rope_scaling_factor < 1.0:
            raise ValueError("rope_scaling_factor must be >= 1")
        if 0.5 not in self.quantile_levels or not all(0 < q < 1 for q in self.quantile_levels):
            raise ValueError("quantile_levels must be in (0, 1) and include 0.5")
        self.quantile_levels = tuple(sorted(self.quantile_levels))

    @property
    def d_model(self) -> int:
        """Model width (``n_head * n_embd_per_head``; 144 in the checkpoint)."""
        return self.n_head * self.n_embd_per_head

    @property
    def feature_size(self) -> int:
        """Inputs per position: lags, 2 scaling features and the calendar features (92)."""
        return len(self.lags_seq) + 2 + N_TIME_FEATURES

    @property
    def past_length(self) -> int:
        """History the model reads: ``context_length + max(lags_seq)`` (1124)."""
        return self.context_length + max(self.lags_seq)

    def to_dict(self) -> Dict[str, Any]:
        """Return the configuration as a dict."""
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
