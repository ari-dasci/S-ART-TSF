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
    hidden_size: int = 512
    num_attention_heads: int = 8
    num_hidden_layers: int = 2
    intermediate_size: int = 2048
    hidden_dropout_prob: float = 0.05
    attention_probs_dropout_prob: float = 0.1
    hidden_act: str = "gelu"

    padding: int = 0
    distil: bool = True
    mix: bool = True
    
    def to_dict(self):
        """Convert config to dictionary"""
        d = super().to_dict()
        return d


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
