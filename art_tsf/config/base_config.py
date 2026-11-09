"""Base configuration class for transformer models"""

from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional

from .forecast_base_config import ForecastBaseConfig


@dataclass
class BaseConfig(ForecastBaseConfig):
    """
    Legacy base configuration.

    New forecasting model configs should prefer ``ForecastBaseConfig``.
    The fields below are retained for backward compatibility only.
    """

    # Model architecture
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 512
    type_vocab_size: int = 2
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12

    # Tokenizer and data (legacy NLP-centric field)
    vocab_size: int = 30522

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "BaseConfig":
        """Create config from dictionary."""
        return cls(**config_dict)
