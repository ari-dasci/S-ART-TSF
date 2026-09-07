"""API contract checks across all registered models."""

import inspect

from s_transformers_lib.interfaces.base_model import BaseTransformerModel
from s_transformers_lib.models.registry import get_config_class, get_model_class, list_models


def test_all_registered_models_subclass_base_transformer_model() -> None:
    for model_name in list_models():
        model_cls = get_model_class(model_name)
        assert issubclass(model_cls, BaseTransformerModel), (
            f"{model_name}: class {model_cls.__name__} must inherit BaseTransformerModel"
        )


def test_all_registered_models_expose_unified_step_methods() -> None:
    required_train = {"batch", "optimizer", "loss_fn"}
    required_eval = {"batch", "loss_fn"}

    for model_name in list_models():
        model_cls = get_model_class(model_name)

        train_sig = inspect.signature(model_cls.train_step)
        eval_sig = inspect.signature(model_cls.eval_step)

        train_params = set(train_sig.parameters.keys())
        eval_params = set(eval_sig.parameters.keys())

        assert required_train.issubset(train_params), (
            f"{model_name}: train_step must include {sorted(required_train)}"
        )
        assert required_eval.issubset(eval_params), (
            f"{model_name}: eval_step must include {sorted(required_eval)}"
        )


def test_all_registered_models_expose_public_fit_predict_methods() -> None:
    for model_name in list_models():
        model_cls = get_model_class(model_name)
        assert hasattr(model_cls, "fit"), f"{model_name}: missing fit() public API"
        assert hasattr(model_cls, "predict"), f"{model_name}: missing predict() public API"


def test_all_registered_configs_are_instantiable_with_defaults() -> None:
    for model_name in list_models():
        config_cls = get_config_class(model_name)
        _ = config_cls()
