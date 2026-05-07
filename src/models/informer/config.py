"""Configuration for Informer model"""

from dataclasses import dataclass
from typing import Union
from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class InformerConfig(ForecastBaseConfig):
    """
    Configuration for Informer model.
    
    Extends BaseConfig with Informer-specific parameters.
    See: https://arxiv.org/abs/2012.07436
    """
    
    # Informer-specific parameters
    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 24
    
    # Encoder/Decoder
    enc_in: int = 7
    dec_in: int = 7
    c_out: int = 7
    
    # Attention
    attn_type: str = "prob"  # 'prob' for ProbSparse, 'full' for standard
    factor: int = 5  # ProbSparse attention factor
    
    # Time features
    embed_type: str = "timeF"  # 'timeF', 'fixed', 'learned'
    freq: str = "h"  # frequency for time features
    
    # Architecture specifics
    padding: int = 0
    distil: bool = True
    mix: bool = True
    
    def to_dict(self):
        """Convert config to dictionary"""
        d = super().to_dict()
        return d
