"""Configuration for the PatchTST model."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PatchTSTConfig:
    """
    Configuration class for PatchTST model.
    
    PatchTST decomposes time series into patches, embeds them, and uses
    a Transformer encoder for long-term time series forecasting.
    
    Paper: "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers"
    (ICLR 2023) - https://arxiv.org/abs/2211.14730
    """
    
    # Input/Output dimensions
    seq_len: int = 96
    """Input sequence length (history window)."""
    
    pred_len: int = 24
    """Prediction length (forecast horizon)."""
    
    enc_in: int = 7
    """Number of input channels (multivariate features)."""
    
    c_out: int = 7
    """Number of output channels (usually same as enc_in)."""
    
    # Patch parameters
    patch_len: int = 16
    """Length of each patch. Number of patches = seq_len // patch_len."""
    
    stride: int = 8
    """Stride for patching. If stride < patch_len, patches overlap."""
    
    padding_patch: str = 'end'
    """Padding strategy: 'end', 'start', or None."""
    
    # Model architecture — defaults tuned for 8 GB VRAM; original paper uses d_model=128
    d_model: int = 256
    """Dimension of the model (embedding dimension)."""

    n_heads: int = 8
    """Number of attention heads."""

    n_layers: int = 3
    """Number of Transformer encoder layers."""

    d_ff: int = 512
    """Dimension of feed-forward networks."""
    
    dropout: float = 0.1
    """Dropout probability."""
    
    fc_dropout: float = 0.1
    """Dropout in fully-connected layers."""
    
    head_dropout: float = 0.0
    """Dropout in prediction head."""
    
    # Normalization and decomposition
    revin: bool = True
    """Whether to use Reversible Instance Normalization."""
    
    affine: bool = True
    """Whether RevIN has learnable affine parameters."""
    
    subtract_last: bool = False
    """Whether to subtract last value instead of mean in RevIN."""
    
    decomposition: bool = False
    """Whether to use series decomposition (trend + residual)."""
    
    kernel_size: int = 25
    """Kernel size for series decomposition."""
    
    # Attention parameters
    attn_dropout: float = 0.0
    """Attention dropout."""
    
    activation: str = 'gelu'
    """Activation function ('relu', 'gelu', etc.)."""
    
    norm: str = 'BatchNorm'
    """Normalization type in transformer."""
    
    # Positional encoding
    pe: str = 'zeros'
    """Positional encoding type ('zeros', 'sincos', 'lin1d', 'exp1d', etc.)."""
    
    learn_pe: bool = True
    """Whether positional encoding is learnable."""
    
    # Individual channel processing
    individual: bool = False
    """Whether to use individual models per channel (channel independence)."""
    
    # Miscellaneous
    use_norm: bool = True
    """Whether to apply normalization."""
    
    max_seq_len: int = 1024
    """Maximum sequence length for positional encoding."""
    
    def validate(self):
        """Validate configuration parameters."""
        assert self.seq_len > 0, "seq_len must be positive"
        assert self.pred_len > 0, "pred_len must be positive"
        assert self.enc_in > 0, "enc_in must be positive"
        assert self.c_out > 0, "c_out must be positive"
        assert self.patch_len > 0, "patch_len must be positive"
        assert self.patch_len <= self.seq_len, "patch_len must be <= seq_len"
        assert self.d_model > 0, "d_model must be positive"
        assert self.n_heads > 0, "n_heads must be positive"
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_layers > 0, "n_layers must be positive"
        assert self.d_ff > 0, "d_ff must be positive"
        assert 0 <= self.dropout < 1, "dropout must be in [0, 1)"
        assert self.padding_patch in ['end', 'start', None], "Invalid padding_patch"
        assert self.pe in ['zeros', 'sincos', 'lin1d', 'exp1d', 'lin2d', 'exp2d'], "Invalid pe"
        return self
    
    @property
    def n_patches(self) -> int:
        """Calculate number of patches using Conv1d formula."""
        # Conv1d output: (seq_len - kernel_size) / stride + 1
        # This is the standard formula for convolution output size
        return (self.seq_len - self.patch_len) // self.stride + 1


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
