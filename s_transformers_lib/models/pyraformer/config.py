"""
Pyraformer configuration class.

Architecture: Low-complexity Pyramidal Attention for Long-range Time Series Modeling and Forecasting.
Reference: https://github.com/ant-research/Pyraformer (ICLR 2022)
"""

from dataclasses import dataclass, field
from typing import List
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class PyraformerConfig(ForecastBaseConfig):
    """
    Configuration for Pyraformer model.
    
    Attributes:
        seq_len: Sequence length of input time series.
        label_len: Length of labels (for decoder input in some settings).
        pred_len: Prediction horizon length.
        enc_in: Number of input channels/variables.
        dec_in: Number of decoder input channels.
        c_out: Number of output channels.
        d_model: Dimension of model hidden states.
        n_head: Number of attention heads.
        n_layer: Number of encoder/decoder layers.
        d_k: Dimension of key/query projections per head.
        d_v: Dimension of value projections per head.
        d_inner: Dimension of feed-forward network hidden layer.
        window_size: Pyramid window sizes for each scale (list of integers).
        inner_size: Size of inner window for intra-scale attention.
        dropout: Dropout probability.
        activation: Activation function name (default: 'gelu').
        norm_first: Apply normalization before attention (default: True).
        use_tvm: Whether to use TVM optimized kernel (default: False).
        decoder_type: Type of decoder - 'FC' or 'attention' (default: 'FC').
        embed_type: Embedding type - 'DataEmbedding' or 'CustomEmbedding' (default: 'DataEmbedding').
        covariate_size: Number of covariate features (for CustomEmbedding).
        seq_num: Number of sequences (for CustomEmbedding).
        CSCM: Convolution cross-scale connection module type (default: 'Bottleneck_Construct').
        d_bottleneck: Bottleneck dimension for CSCM (default: 128).
        truncate: Truncate decoder mask (default: False).
    """
    
    # Sequence dimensions
    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 24
    
    # Model input/output dimensions
    enc_in: int = 7
    dec_in: int = 7
    c_out: int = 7
    
    # Model architecture
    d_model: int = 512
    n_head: int = 4
    n_layer: int = 2
    d_k: int = 128
    d_v: int = 128
    d_inner: int = 512
    
    # Pyramidal attention settings
    window_size: List[int] = field(default_factory=lambda: [4, 4, 4])
    inner_size: int = 3
    
    # Training/regularization
    dropout: float = 0.05
    activation: str = 'gelu'
    norm_first: bool = True
    
    # Optimization options
    use_tvm: bool = False
    decoder_type: str = 'FC'  # 'FC' or 'attention'
    embed_type: str = 'DataEmbedding'  # 'DataEmbedding' or 'CustomEmbedding'
    
    # CustomEmbedding parameters
    covariate_size: int = 4
    seq_num: int = 1
    
    # CSCM (Convolution Cross-Scale Connection Module)
    CSCM: str = 'Bottleneck_Construct'
    d_bottleneck: int = 128
    
    # Decoder mask settings
    truncate: bool = False
    
    def __post_init__(self):
        """Validate configuration parameters."""
        # Validate sequence lengths
        if self.seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}")
        if self.pred_len <= 0:
            raise ValueError(f"pred_len must be positive, got {self.pred_len}")
        if self.label_len < 0:
            raise ValueError(f"label_len cannot be negative, got {self.label_len}")
        
        # Validate channels
        if self.enc_in <= 0:
            raise ValueError(f"enc_in must be positive, got {self.enc_in}")
        if self.dec_in <= 0:
            raise ValueError(f"dec_in must be positive, got {self.dec_in}")
        if self.c_out <= 0:
            raise ValueError(f"c_out must be positive, got {self.c_out}")
        
        # Validate model dimensions
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})")
        if self.n_head <= 0:
            raise ValueError(f"n_head must be positive, got {self.n_head}")
        if self.n_layer <= 0:
            raise ValueError(f"n_layer must be positive, got {self.n_layer}")
        if self.d_k <= 0:
            raise ValueError(f"d_k must be positive, got {self.d_k}")
        if self.d_v <= 0:
            raise ValueError(f"d_v must be positive, got {self.d_v}")
        if self.d_inner <= 0:
            raise ValueError(f"d_inner must be positive, got {self.d_inner}")
        
        # Validate pyramidal attention settings
        if len(self.window_size) == 0:
            raise ValueError("window_size cannot be empty")
        for ws in self.window_size:
            if ws <= 0:
                raise ValueError(f"window_size elements must be positive, got {ws}")
        if self.inner_size <= 0:
            raise ValueError(f"inner_size must be positive, got {self.inner_size}")
        if self.inner_size > self.seq_len:
            raise ValueError(f"inner_size ({self.inner_size}) cannot exceed seq_len ({self.seq_len})")
        
        # Validate dropout
        if not (0 <= self.dropout < 1):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        
        # Validate decoder type
        if self.decoder_type not in ['FC', 'attention']:
            raise ValueError(f"decoder_type must be 'FC' or 'attention', got {self.decoder_type}")
        
        # Validate embedding type
        if self.embed_type not in ['DataEmbedding', 'CustomEmbedding']:
            raise ValueError(f"embed_type must be 'DataEmbedding' or 'CustomEmbedding', got {self.embed_type}")
        
        # Validate CSCM type
        if self.CSCM not in ['Bottleneck_Construct', 'Conv_Construct', 'MaxPooling_Construct', 'AvgPooling_Construct']:
            raise ValueError(f"CSCM must be one of ['Bottleneck_Construct', 'Conv_Construct', 'MaxPooling_Construct', 'AvgPooling_Construct'], got {self.CSCM}")
        
        # CustomEmbedding validation
        if self.embed_type == 'CustomEmbedding':
            if self.covariate_size <= 0:
                raise ValueError(f"covariate_size must be positive for CustomEmbedding, got {self.covariate_size}")
            if self.seq_num <= 0:
                raise ValueError(f"seq_num must be positive for CustomEmbedding, got {self.seq_num}")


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
