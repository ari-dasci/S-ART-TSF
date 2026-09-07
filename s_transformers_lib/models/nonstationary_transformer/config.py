"""Configuration for Non-stationary Transformer model."""

from dataclasses import dataclass, field
from typing import Tuple

from ...config.forecast_base_config import ForecastBaseConfig


@dataclass
class NonstationaryTransformerConfig(ForecastBaseConfig):
    """
    Configuration for Non-stationary Transformer.

    Extends BaseConfig with model-specific parameters.
    See: https://arxiv.org/abs/2205.14415
    """

    # Sequence lengths
    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 24

    # Channel dimensions
    enc_in: int = 7
    dec_in: int = 7
    c_out: int = 7

    # Model architecture
    d_model: int = 512
    d_ff: int = 2048
    n_heads: int = 8
    e_layers: int = 2
    d_layers: int = 1
    dropout: float = 0.1
    activation: str = "gelu"

    # Time-feature embedding
    freq: str = "h"

    # De-stationary Projector MLP
    p_hidden_dims: Tuple[int, ...] = (256, 256)
    p_hidden_layers: int = 2

    # Output
    output_attention: bool = False

    # Backbone selection
    backbone: str = "default"
