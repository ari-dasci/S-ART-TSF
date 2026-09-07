"""
FEDformer configuration module.

This module defines the FEDformerConfig class for configuring FEDformer models
with support for both Fourier and Wavelets attention mechanisms.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class FEDformerConfig(ForecastBaseConfig):
    """
    Configuration class for FEDformer model.
    
    FEDformer supports two attention modes:
    - 'Fourier': Frequency domain attention with Fourier basis
    - 'Wavelets': Wavelet-based attention with multi-resolution decomposition
    """
    
    # Sequence dimensions
    seq_len: int = 96
    """Length of input sequence"""
    
    label_len: int = 48
    """Length of label (decoder input) sequence"""
    
    pred_len: int = 24
    """Length of prediction (forecast) horizon"""
    
    # Channel dimensions
    enc_in: int = 7
    """Number of input channels"""
    
    dec_in: int = 7
    """Number of decoder input channels"""
    
    c_out: int = 7
    """Number of output channels"""
    
    # Attention version selection
    version: str = "Fourier"
    """Attention mechanism version: 'Fourier' or 'Wavelets'"""
    
    # Fourier specific parameters
    modes: int = 32
    """Number of Fourier modes to use in frequency domain filtering"""
    
    mode_select: str = "random"
    """Mode selection strategy: 'random' or deterministic"""
    
    # Wavelet specific parameters
    L: int = 1
    """Number of wavelet decomposition levels"""
    
    base: str = "legendre"
    """Orthogonal polynomial basis: 'legendre' or 'chebyshev'"""
    
    # Decomposition parameters
    moving_avg: int = 25
    """Window size for moving average decomposition"""
    
    # Encoder/Decoder layers
    # Inherited from BaseConfig: num_hidden_layers
    # d_layers represents decoder layers specifically
    d_layers: int = 1
    """Number of decoder layers"""
    
    # Attention parameters
    factor: int = 1
    """Sparsity factor for attention computation"""
    
    # Embedding parameters
    embed_type: str = "timeF"
    """Embedding type: 'timeF' for time features, 'fixed' for fixed, 'learned' for learned"""
    
    freq: str = "h"
    """Frequency of time features: 'h' for hourly, 'd' for daily, etc."""
    
    # Model parameters — defaults tuned for 8 GB VRAM; paper uses hidden_size=512
    hidden_size: int = 256
    """Hidden dimension used across embeddings, attention, and MLP blocks."""

    num_attention_heads: int = 4
    """Number of attention heads."""

    num_hidden_layers: int = 4
    """Number of encoder layers."""

    intermediate_size: int = 512
    """Feed-forward hidden dimension."""

    hidden_dropout_prob: float = 0.1
    """Dropout probability for hidden states and embeddings"""

    attention_probs_dropout_prob: float = 0.1
    """Dropout probability applied inside attention blocks"""

    activation: str = "gelu"
    """Activation function: 'gelu', 'relu', 'sigmoid', etc."""
    
    cross_activation: str = "tanh"
    """Activation function for cross-attention layers"""
    
    output_attention: bool = False
    """Whether to output attention weights"""
    
    def __post_init__(self):
        """Validate configuration parameters after initialization."""
        if self.version not in ["Fourier", "Wavelets"]:
            raise ValueError(f"version must be 'Fourier' or 'Wavelets', got {self.version}")
        
        if self.mode_select not in ["random"]:
            # Add more strategies if needed
            raise ValueError(f"mode_select must be 'random', got {self.mode_select}")
        
        if self.base not in ["legendre", "chebyshev"]:
            raise ValueError(f"base must be 'legendre' or 'chebyshev', got {self.base}")
        
        if self.version == "Wavelets" and self.L < 1:
            raise ValueError(f"L (wavelet decomposition level) must be >= 1, got {self.L}")
        
        if self.modes < 1:
            raise ValueError(f"modes must be >= 1, got {self.modes}")
        
        # Validate sequence dimensions
        if self.label_len >= self.seq_len:
            raise ValueError(f"label_len ({self.label_len}) must be < seq_len ({self.seq_len})")
        
        if self.pred_len < 1:
            raise ValueError(f"pred_len must be >= 1, got {self.pred_len}")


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
    family="seq2seq",
)
