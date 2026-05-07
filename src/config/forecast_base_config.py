"""Forecasting-oriented base configuration for time-series models."""

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class ForecastBaseConfig:
    """Minimal shared configuration for time-series forecasting models.

    Keep this class focused on forecasting concerns and generic optimization
    knobs that are broadly useful across architectures.
    """

    # Optimization defaults
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    warmup_steps: int = 0
    eps: float = 1e-8

    # Reproducibility
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ForecastBaseConfig":
        """Create config from dictionary."""
        return cls(**config_dict)
