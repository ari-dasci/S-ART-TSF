"""S-TransformerTS: Unified Transformer Models Library."""

__version__ = "0.1.0"
__maintainer__ = "S-TransformerTS contributors"

from .interfaces import (
	BaseTransformerModel,
	ForecastInput,
	ForecastOutput,
	TrainingConfig,
)
from .models import create_model, get_config_class, get_model_class, list_models

# Agentic integration layer (capabilities, model cards, selection).
from .interfaces.capabilities import ModelCapabilities, capabilities, filter_models
from .model_cards import ModelCard, describe_model
from .selection import TaskDescriptor, recommend_models

__all__ = [
	"BaseTransformerModel",
	"ForecastInput",
	"ForecastOutput",
	"TrainingConfig",
	"create_model",
	"get_model_class",
	"get_config_class",
	"list_models",
	# agentic layer
	"ModelCapabilities",
	"capabilities",
	"filter_models",
	"ModelCard",
	"describe_model",
	"TaskDescriptor",
	"recommend_models",
]
