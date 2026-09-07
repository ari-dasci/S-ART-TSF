"""Configuration for DeformableTST model."""

from dataclasses import dataclass, field
from typing import List
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class DeformableTSTConfig(ForecastBaseConfig):
    """
    Configuration for DeformableTST.

    Uses deformable attention with learnable sampling offsets so that
    the model can focus on the most informative time points without
    relying on fixed patching.

    See: NeurIPS 2024
    """

    # Sequence lengths
    seq_len: int = 96
    pred_len: int = 24

    # Channel dimensions
    enc_in: int = 7
    c_out: int = 7

    # Number of stages, dims, depths, heads (lists — one per stage)
    dims: List[int] = field(default_factory=lambda: [64])
    depths: List[int] = field(default_factory=lambda: [6])
    heads: List[int] = field(default_factory=lambda: [8])

    # Stem and downsampling
    stem_ratio: int = 1
    down_ratio: int = 2

    # Deformable attention parameters (lists — one per stage)
    n_groups: List[int] = field(default_factory=lambda: [4])
    offset_range_factor: List[float] = field(default_factory=lambda: [0.5])
    ksize: List[int] = field(default_factory=lambda: [3])
    stride: List[int] = field(default_factory=lambda: [1])
    use_pe: List[bool] = field(default_factory=lambda: [True])
    dwc_pe: List[bool] = field(default_factory=lambda: [False])
    fixed_pe: List[bool] = field(default_factory=lambda: [False])
    no_off: List[bool] = field(default_factory=lambda: [False])
    log_cpb: List[bool] = field(default_factory=lambda: [False])

    # Stage spec characters (must be 'D')
    stage_spec: List[str] = field(default_factory=lambda: ["DDDDDD"])
    window_size: List[int] = field(default_factory=lambda: [0])
    nat_ksize: List[int] = field(default_factory=lambda: [0])

    # Local perception / MLP options (lists — one per stage)
    use_lpu: List[bool] = field(default_factory=lambda: [True])
    local_kernel_size: List[int] = field(default_factory=lambda: [3])
    use_dwc_mlp: List[bool] = field(default_factory=lambda: [True])

    # Expansion factor for FFN
    expansion: int = 4

    # Dropout
    dropout: float = 0.0
    drop_path_rate: float = 0.0
    head_dropout: float = 0.0

    # Layer-scale init value (list — one per stage)
    layer_scale_value: List[float] = field(default_factory=lambda: [1e-5])

    # Prediction head
    head_type: str = "Flatten"
    use_head_norm: bool = True

    # RevIN
    revin: bool = True
    revin_affine: bool = True
    revin_subtract_last: bool = True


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
