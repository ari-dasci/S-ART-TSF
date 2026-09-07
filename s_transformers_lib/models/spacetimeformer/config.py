"""Configuration for the Spacetimeformer model."""

from dataclasses import dataclass


@dataclass
class SpacetimeformerConfig:
    """
    Configuration class for Spacetimeformer model.

    Paper: "Long-Range Transformers for Dynamic Spatiotemporal Forecasting"
           (arXiv 2109.12218)
    https://arxiv.org/abs/2109.12218
    """

    # Input / Output dimensions
    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 24
    enc_in: int = 7       # d_yc: number of context (encoder input) variables
    dec_in: int = 7       # d_yt: number of target (decoder output) variables
    c_out: int = 7        # output variables
    d_x: int = 4          # number of time covariate features

    # Model architecture
    d_model: int = 200
    d_ff: int = 800
    d_qk: int = 50        # query/key projection dimension per head
    d_v: int = 50          # value projection dimension per head
    n_heads: int = 4
    e_layers: int = 2
    d_layers: int = 2
    start_token_len: int = 0   # decoder start token from encoder tail

    # Embedding
    embed_method: str = "spatio-temporal"  # "spatio-temporal" or "temporal"
    time_emb_dim: int = 6     # Time2Vec embedding dim per time feature
    pos_emb_type: str = "abs"  # "abs" (learnable lookup) or "t2v" (Time2Vec)
    max_seq_len: int = 512     # needed for absolute positional embedding

    # Attention configuration
    global_self_attn: str = "full"    # "full" or "none"
    local_self_attn: str = "full"     # "full" or "none"
    global_cross_attn: str = "full"   # "full" or "none"
    local_cross_attn: str = "full"    # "full" or "none"
    attn_time_windows: int = 1        # number of time windows (1 = no windowing)
    use_shifted_time_windows: bool = True

    # Dropout
    dropout_emb: float = 0.1
    dropout_ff: float = 0.2
    dropout_attn_out: float = 0.0
    dropout_qkv: float = 0.0

    # Normalization and activation
    activation: str = "gelu"   # "gelu" or "relu"
    norm: str = "batch"        # "layer" or "batch" or "none"
    use_final_norm: bool = True

    # Downsampling
    initial_downsample_convs: int = 0
    intermediate_downsample_convs: int = 0

    # Embedding toggles (for ablation)
    use_val: bool = True
    use_time: bool = True
    use_space: bool = True
    use_given: bool = True

    # Gradient checkpointing
    use_gradient_checkpointing: bool = False

    def validate(self) -> "SpacetimeformerConfig":
        """Validate configuration parameters."""
        assert self.seq_len > 0, "seq_len must be positive"
        assert self.label_len >= 0, "label_len must be non-negative"
        assert self.pred_len > 0, "pred_len must be positive"
        assert self.enc_in > 0, "enc_in must be positive"
        assert self.dec_in > 0, "dec_in must be positive"
        assert self.c_out > 0, "c_out must be positive"
        assert self.d_model > 0, "d_model must be positive"
        assert self.d_ff > 0, "d_ff must be positive"
        assert self.d_qk > 0, "d_qk must be positive"
        assert self.d_v > 0, "d_v must be positive"
        assert self.n_heads > 0, "n_heads must be positive"
        assert self.e_layers > 0, "e_layers must be positive"
        assert self.d_layers > 0, "d_layers must be positive"
        assert self.d_x > 0, "d_x must be positive"
        assert self.time_emb_dim > 0, "time_emb_dim must be positive"
        assert self.start_token_len >= 0, "start_token_len must be non-negative"
        assert 0 <= self.dropout_emb < 1, "dropout_emb must be in [0, 1)"
        assert 0 <= self.dropout_ff < 1, "dropout_ff must be in [0, 1)"
        assert 0 <= self.dropout_attn_out < 1, "dropout_attn_out must be in [0, 1)"
        assert 0 <= self.dropout_qkv < 1, "dropout_qkv must be in [0, 1)"
        assert self.activation in ("gelu", "relu"), \
            "activation must be 'gelu' or 'relu'"
        assert self.norm in ("layer", "batch", "none"), \
            "norm must be 'layer', 'batch', or 'none'"
        assert self.embed_method in ("spatio-temporal", "temporal"), \
            "embed_method must be 'spatio-temporal' or 'temporal'"
        assert self.pos_emb_type in ("abs", "t2v"), \
            "pos_emb_type must be 'abs' or 't2v'"
        assert self.attn_time_windows >= 1, "attn_time_windows must be >= 1"
        assert self.initial_downsample_convs >= 0
        assert self.intermediate_downsample_convs >= 0
        if self.e_layers > 0 and self.intermediate_downsample_convs > 0:
            assert self.intermediate_downsample_convs <= self.e_layers - 1, \
                "intermediate_downsample_convs must be <= e_layers - 1"
        if self.embed_method == "temporal":
            assert self.local_self_attn == "none", \
                "local attention not compatible with temporal-only embedding"
            assert self.local_cross_attn == "none", \
                "local attention not compatible with temporal-only embedding"
        valid_attn = ("full", "none")
        assert self.global_self_attn in valid_attn, \
            f"global_self_attn must be one of {valid_attn}"
        assert self.local_self_attn in valid_attn, \
            f"local_self_attn must be one of {valid_attn}"
        assert self.global_cross_attn in valid_attn, \
            f"global_cross_attn must be one of {valid_attn}"
        assert self.local_cross_attn in valid_attn, \
            f"local_cross_attn must be one of {valid_attn}"
        if self.pos_emb_type == "abs":
            assert self.max_seq_len is not None and self.max_seq_len > 0, \
                "max_seq_len must be positive for absolute positional embedding"
        return self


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
