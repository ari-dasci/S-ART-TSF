"""ART-TSF: Agent-Ready Transformers for Time Series Forecasting."""

__version__ = "1.0.1"
__maintainer__ = "ART-TSF contributors"

from .interfaces import (
	BaseTransformerModel,
	ForecastInput,
	ForecastOutput,
	TrainingConfig,
)
from .models import (
	create_model,
	get_config_class,
	get_model_class,
	list_models,
	resolve_model_name,
)

# Agentic integration layer (capabilities, model cards, selection, schemas,
# availability). Importing these does not import any model.
from .interfaces.capabilities import ModelCapabilities, capabilities, filter_models
from .model_cards import ModelCard, benchmark_ranks, describe_model, load_benchmark_evidence
from .selection import TaskDescriptor, recommend_models
from .availability import Availability, check_availability
from .schemas import (
	forecast_input_schema,
	forecast_output_schema,
	model_config_schema,
	training_config_schema,
)

__all__ = [
	"BaseTransformerModel",
	"ForecastInput",
	"ForecastOutput",
	"TrainingConfig",
	"create_model",
	"get_model_class",
	"get_config_class",
	"list_models",
	"resolve_model_name",
	# agentic layer
	"ModelCapabilities",
	"capabilities",
	"filter_models",
	"ModelCard",
	"describe_model",
	"load_benchmark_evidence",
	"benchmark_ranks",
	"TaskDescriptor",
	"recommend_models",
	"Availability",
	"check_availability",
	"forecast_input_schema",
	"forecast_output_schema",
	"model_config_schema",
	"training_config_schema",
]
