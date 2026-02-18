"""Configuration for Autoformer model"""

from dataclasses import dataclass
from typing import Union
from src.config.base_config import BaseConfig


@dataclass
class AutoformerConfig(BaseConfig):
    """
    Configuration for Autoformer model.
    
    Extends BaseConfig with Autoformer-specific parameters.
    Autoformer uses Auto-Correlation mechanism and progressive decomposition
    for long-term time series forecasting.
    
    See: https://arxiv.org/abs/2106.13008
    """
    
    # Time series parameters
    seq_len: int = 96  # Input sequence length
    label_len: int = 48  # Start token length (for decoder input)
    pred_len: int = 24  # Prediction sequence length
    
    # Feature dimensions
    enc_in: int = 7  # Encoder input size (number of features)
    dec_in: int = 7  # Decoder input size
    c_out: int = 7  # Output size
    
    # Model architecture
    d_model: int = 512  # Hidden dimension
    d_ff: int = 2048  # Feed-forward dimension
    n_heads: int = 8  # Number of attention heads
    e_layers: int = 2  # Number of encoder layers
    d_layers: int = 1  # Number of decoder layers
    
    # Autoformer-specific parameters
    moving_avg: int = 25  # Moving average window size for decomposition
    factor: int = 3  # Factor for AutoCorrelation
    
    # Time features
    embed_type: str = "timeF"  # 'timeF', 'fixed', 'learned'
    freq: str = "h"  # frequency for time features: 's','t','h','d','b','w','m'
    
    # dropout
    dropout: float = 0.1
    
    # Activation function
    activation: str = "gelu"  # 'relu' or 'gelu'
    
    # Output
    output_attention: bool = False  # Whether to output attention weights
    
    def to_dict(self):
        """Convert config to dictionary"""
        d = super().to_dict()
        return d
