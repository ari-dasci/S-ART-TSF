"""Public API tests for third-party usage ergonomics."""

import warnings

from s_transformers_lib import (
    BaseTransformerModel,
    ForecastInput,
    ForecastOutput,
    TrainingConfig,
    create_model,
    list_models,
)
from s_transformers_lib import models as public_models
from s_transformers_lib.models.registry import get_model_class
from s_transformers_lib.models.scaleformer import ScaleformerConfig


def test_root_exports_factory_helpers() -> None:
    assert "scaleformer" in list_models()

    model = create_model(
        "scaleformer",
        ScaleformerConfig(
            d_model=64,
            n_heads=4,
            d_ff=128,
            e_layers=1,
            d_layers=1,
            seq_len=96,
            label_len=48,
            pred_len=24,
            enc_in=7,
            dec_in=7,
            c_out=7,
            n_time_features=4,
            scales=[8, 4, 2, 1],
        ),
    )
    assert isinstance(model, BaseTransformerModel)


def test_root_exports_canonical_forecasting_api() -> None:
    assert ForecastInput.__name__ == "ForecastInput"
    assert ForecastOutput.__name__ == "ForecastOutput"
    assert TrainingConfig.__name__ == "TrainingConfig"


def test_registry_accepts_alias_names() -> None:
    assert get_model_class("vanilla_transformer").__name__ == "VanillaTransformer"
    assert get_model_class("timesfm3").__name__ == "TimesFM"
    assert get_model_class("space_time_former").__name__ == "Spacetimeformer"


def test_lazy_api_compat_aliases() -> None:
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("ignore", DeprecationWarning)
        assert public_models.ETSFormerConfig is public_models.ETSformerConfig
        assert public_models.SpaceTimeFormer.__name__ == "Spacetimeformer"


def test_lazy_api_compat_aliases_emit_deprecation_warnings() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        _ = public_models.ITransformer
        _ = public_models.SpaceTimeFormer

    messages = [str(item.message) for item in caught]
    assert any("Use 'iTransformer' instead." in message for message in messages)
    assert any("Use 'Spacetimeformer' instead." in message for message in messages)
