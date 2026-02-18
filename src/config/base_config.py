"""Base configuration class for transformer models"""

from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional


@dataclass
class BaseConfig:
    """
    Base configuration for transformer models.
    
    All model-specific configs should inherit from this class
    and add their own parameters.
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
    
    # Training parameters
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 0
    eps: float = 1e-8
    
    # Tokenizer and data
    vocab_size: int = 30522
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "BaseConfig":
        """Create config from dictionary."""
        return cls(**config_dict)
