"""Configuration for the t-PatchGNN model."""

from dataclasses import dataclass


@dataclass
class tPatchGNNConfig:
    """
    Configuration class for t-PatchGNN model.

    Paper: "Irregular Multivariate Time Series Forecasting:
            A Transformable Patching Graph Neural Networks Approach"
           (ICML 2024)
    https://openreview.net/pdf?id=UZlMXUGI6e
    """

    # Input / Output dimensions
    seq_len: int = 48          # max observations per patch (L)
    pred_len: int = 24         # number of prediction time steps
    enc_in: int = 7            # number of input variables (N)
    c_out: int = 7             # number of output variables
    n_patches: int = 1         # number of patches (M)

    # Model architecture
    d_model: int = 64          # hidden dimension
    te_dim: int = 10           # time encoding dimension
    node_dim: int = 10         # node vector dimension for graph structure learning
    n_heads: int = 1           # number of attention heads in Transformer
    tf_layers: int = 1         # Transformer encoder layers per block
    n_layers: int = 1          # number of overall blocks (Transformer + GCN)
    hop: int = 1               # GCN diffusion order
    outlayer: str = "Linear"   # temporal aggregation: "Linear" or "CNN"

    # Dropout
    dropout: float = 0.0

    # Gradient checkpointing
    use_gradient_checkpointing: bool = False

    def validate(self) -> "tPatchGNNConfig":
        """Validate configuration parameters."""
        assert self.seq_len > 0, "seq_len must be positive"
        assert self.pred_len > 0, "pred_len must be positive"
        assert self.enc_in > 0, "enc_in must be positive"
        assert self.c_out > 0, "c_out must be positive"
        assert self.n_patches > 0, "n_patches must be positive"
        assert self.d_model >= 2, "d_model must be >= 2"
        assert self.te_dim >= 2, "te_dim must be >= 2"
        assert self.node_dim > 0, "node_dim must be positive"
        assert self.n_heads > 0, "n_heads must be positive"
        assert self.d_model % self.n_heads == 0, \
            "d_model must be divisible by n_heads"
        assert self.tf_layers > 0, "tf_layers must be positive"
        assert self.n_layers > 0, "n_layers must be positive"
        assert self.hop >= 1, "hop must be >= 1"
        assert self.outlayer in ("Linear", "CNN"), \
            "outlayer must be 'Linear' or 'CNN'"
        assert 0 <= self.dropout < 1, "dropout must be in [0, 1)"
        return self


# --- Agentic capability declaration (Component 1). Authoritative per-model
# characterization, read by s_transformers_lib.capabilities via the generated
# capabilities.yaml cache. Derived from model evidence (config label_len,
# forward signature, Group-A time-mark access), NOT from the ranking project. ---
from ...interfaces.capabilities import ModelCapabilities  # noqa: E402

CAPABILITIES = ModelCapabilities(
    supports_regular_mts=False,
    supports_univariate=True,
    requires_time_marks=False,
    requires_exogenous=False,
    requires_irregular_times=True,
    requires_spatial_structure=False,
    is_pretrained_zeroshot=False,
    family="irregular",
)
