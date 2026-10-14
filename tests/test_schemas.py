"""Tests for the JSON Schema generation (s_transformers_lib.schemas).

Every registered model's config must produce a schema that is JSON
serialisable, lists exactly the arguments its constructor accepts, and whose
defaults rebuild the config. Agents fill these schemas, so a missing or wrong
property is a real failure.
"""

import dataclasses
import inspect
import json
import typing

import pytest

from s_transformers_lib import (
    forecast_input_schema,
    forecast_output_schema,
    list_models,
    model_config_schema,
    training_config_schema,
)
from s_transformers_lib.models import get_config_class
from s_transformers_lib.schemas import config_class_schema, parse_docstring_args, type_schema


def _own_arguments(cls: type) -> set[str]:
    """Arguments of the ``__init__`` that ``cls`` itself uses (no inherited ones)."""
    owner = next(k for k in cls.__mro__ if "__init__" in k.__dict__)
    params = inspect.signature(owner.__dict__["__init__"]).parameters.values()
    return {p.name for p in params if p.name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}


def _reachable_arguments(cls: type) -> set[str]:
    """Upper bound: every named argument of every ``__init__`` reachable through ``**kwargs``."""
    names: set[str] = set()
    for klass in cls.__mro__:
        if klass is object:
            break
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        params = inspect.signature(init).parameters.values()
        names |= {p.name for p in params if p.name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}
        if not any(p.kind is p.VAR_KEYWORD for p in params):
            break
    return names


class TestTypeSchema:
    """The type-hint to JSON Schema mapping."""

    def test_primitives_and_none(self):
        """bool/int/float/str and None map to their JSON types."""
        assert type_schema(int) == {"type": "integer"}
        assert type_schema(float) == {"type": "number"}
        assert type_schema(bool) == {"type": "boolean"}
        assert type_schema(str) == {"type": "string"}
        assert type_schema(type(None)) == {"type": "null"}

    def test_optional_and_pep604_unions(self):
        """Optional[X] and X | None become nullable; plain unions become anyOf."""
        nullable_int = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
        assert type_schema(typing.Optional[int]) == nullable_int
        assert type_schema(int | None) == nullable_int
        assert type_schema(int | str) == {"anyOf": [{"type": "integer"}, {"type": "string"}]}

    def test_tuples_lists_dicts_literals(self):
        """Fixed and variable tuples, nested lists, dicts and Literal."""
        fixed = type_schema(typing.Tuple[int, int, int])
        assert fixed["prefixItems"] == [{"type": "integer"}] * 3 and fixed["minItems"] == fixed["maxItems"] == 3
        assert type_schema(tuple[float, ...]) == {"type": "array", "items": {"type": "number"}}
        nested = type_schema(typing.List[typing.List[int]])
        assert nested == {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}
        assert type_schema(dict[str, float]) == {"type": "object", "additionalProperties": {"type": "number"}}
        assert type_schema(typing.Literal["a", "b"]) == {"enum": ["a", "b"]}

    def test_unknown_types_are_unconstrained(self):
        """Types with no JSON equivalent give an empty (always valid) schema."""
        assert type_schema(typing.Any) == {}
        assert type_schema(object) == {}


class TestDocstringArgs:
    """Descriptions are read from Google-style ``Args:`` blocks."""

    def test_parse_multiline_args(self):
        """Continuation lines are joined; other sections are ignored."""
        doc = """Summary.

        Args:
            seq_len: Length of the input.
                Default: 96
            c_out: Output channels.

        Returns:
            Nothing.
        """
        assert parse_docstring_args(doc) == {"seq_len": "Length of the input. Default: 96", "c_out": "Output channels."}

    def test_no_args_section(self):
        """A docstring without Args gives an empty dict."""
        assert parse_docstring_args("Only a summary.") == {}
        assert parse_docstring_args(None) == {}


@pytest.mark.parametrize("name", list_models())
class TestModelConfigSchemas:
    """One schema per registered model."""

    def test_config_schema_is_json_serialisable(self, name):
        """The schema is a JSON object with properties."""
        schema = model_config_schema(name)
        json.dumps(schema)
        assert schema["type"] == "object" and schema["properties"]

    def test_config_schema_lists_every_constructor_argument(self, name):
        """Properties cover the constructor's own arguments and nothing it cannot accept."""
        cls = get_config_class(name)
        props = set(config_class_schema(cls)["properties"])
        assert _own_arguments(cls) <= props <= _reachable_arguments(cls)

    def test_config_defaults_rebuild_the_config(self, name):
        """Passing every schema default back to the constructor works."""
        cls = get_config_class(name)
        schema = config_class_schema(cls)
        defaults = {k: v["default"] for k, v in schema["properties"].items() if "default" in v}
        cls(**defaults)

    def test_unknown_keys_flag_matches_constructor(self, name):
        """additionalProperties is false exactly when the constructor rejects unknown keys."""
        cls = get_config_class(name)
        schema = config_class_schema(cls)
        try:
            cls(__surely_not_a_field__=1)
            accepts_unknown = True
        except TypeError:
            accepts_unknown = False
        assert schema["additionalProperties"] is accepts_unknown


class TestConstructorConfigs:
    """Configs with a hand-written __init__ (the six that used to show 5 fields)."""

    @pytest.mark.parametrize("name", ["airformer", "card", "contiformer", "crossformer"])
    def test_forwarded_kwargs_include_base_fields(self, name):
        """**kwargs forwarded to the base config: its fields are listed, unknown keys rejected."""
        schema = model_config_schema(name)
        assert {"seq_len", "pred_len", "learning_rate", "seed"} <= set(schema["properties"])
        assert schema["additionalProperties"] is False

    def test_contiformer_fast_follows_two_levels_of_kwargs(self):
        """contiformer_fast -> contiformer -> base config: all three levels appear."""
        props = model_config_schema("contiformer_fast")["properties"]
        assert {"trajectory_mode", "atol_ode", "learning_rate"} <= set(props)
        assert props["trajectory_mode"]["default"] == "shared"

    def test_earthformer_swallowed_kwargs_are_flagged(self):
        """earthformer accepts **kwargs without using them: the schema says so."""
        schema = model_config_schema("earthformer")
        assert "learning_rate" not in schema["properties"]
        assert schema["additionalProperties"] is True and "ignored" in schema["description"]

    def test_descriptions_come_from_docstrings(self):
        """Property descriptions are read from the Args: sections."""
        props = model_config_schema("airformer")["properties"]
        assert "clamped" in props["logvar_clamp"]["description"]
        assert props["logvar_clamp"]["anyOf"][1] == {"type": "null"}


class TestInterfaceSchemas:
    """ForecastInput / ForecastOutput / TrainingConfig."""

    def test_forecast_input_schema(self):
        """x is required and a tensor descriptor; every field is present."""
        from s_transformers_lib import ForecastInput

        schema = forecast_input_schema()
        assert schema["required"] == ["x"]
        assert set(schema["properties"]) == {f.name for f in dataclasses.fields(ForecastInput)}
        assert "shape" in schema["properties"]["x"]["properties"]
        for tensor_field in ("x_mark", "t", "x_future_covariates", "group_ids"):
            assert tensor_field in schema["properties"]

    def test_forecast_output_and_training_schemas(self):
        """The output schema requires prediction; TrainingConfig has defaults only."""
        assert forecast_output_schema()["required"] == ["prediction"]
        training = training_config_schema()
        assert "required" not in training and training["properties"]["epochs"]["default"] == 1
        json.dumps(training)

    def test_invalid_input_raises(self):
        """Non-dataclasses are rejected by dataclass_schema."""
        from s_transformers_lib.schemas import dataclass_schema

        with pytest.raises(TypeError):
            dataclass_schema(int)
