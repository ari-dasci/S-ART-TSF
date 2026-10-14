"""JSON Schema generation for the library's typed objects.

Turns ``ForecastInput``, ``ForecastOutput``, ``TrainingConfig`` and each model's
config into Draft 2020-12 JSON Schema, so a function-calling agent can produce
valid arguments and a caller can validate what it receives. No dependency beyond
the standard library: the schemas are derived from type hints, signatures and
docstrings.

Two kinds of config are supported:

* **dataclass configs** (most models): one property per dataclass field;
* **constructor configs** (``airformer``, ``card``, ``contiformer``,
  ``contiformer_fast``, ``crossformer``, ``earthformer``): one property per
  ``__init__`` parameter. When ``__init__`` forwards ``**kwargs`` to its parent,
  the parent's parameters are added too, so the schema lists every argument the
  constructor really accepts.

Property descriptions are read from the ``Args:`` section of the class and
``__init__`` docstrings (Google style). Tensor fields cannot be written as plain
JSON, so they are described as ``{shape, dtype, values}`` descriptor objects.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import inspect
import json
import re
import types
import typing
from typing import Any

_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"

_PRIMITIVES: dict[type, dict[str, Any]] = {
    bool: {"type": "boolean"},
    int: {"type": "integer"},
    float: {"type": "number"},
    str: {"type": "string"},
}

#: How a tensor field is described: the host turns ``values`` into a tensor.
TENSOR_DESCRIPTOR: dict[str, Any] = {
    "type": "object",
    "description": "A tensor: its shape, dtype and (row-major, nested) values.",
    "properties": {
        "shape": {"type": "array", "items": {"type": "integer", "minimum": 0}},
        "dtype": {"type": "string", "default": "float32"},
        "values": {"type": "array", "description": "Nested lists matching `shape`."},
    },
    "required": ["shape"],
}

# Google-style section headers that end an ``Args:`` block.
_SECTION_RE = re.compile(
    r"^(Args|Arguments|Parameters|Attributes|Returns|Yields|Raises|Examples?|Notes?|Warnings?|See Also|References)\s*:\s*$"
)


def _is_tensor_type(tp: Any) -> bool:
    """Return ``True`` if ``tp`` is ``torch.Tensor`` or an optional/union containing it."""
    if typing.get_origin(tp) in (typing.Union, types.UnionType):
        return any(_is_tensor_type(arg) for arg in typing.get_args(tp))
    return getattr(tp, "__module__", "").startswith("torch") and getattr(tp, "__name__", "") == "Tensor"


def _is_torch_device(tp: Any) -> bool:
    """Return ``True`` if ``tp`` is ``torch.device``."""
    return getattr(tp, "__module__", "").startswith("torch") and getattr(tp, "__name__", "") == "device"


def _dedupe(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop repeated schema fragments, keeping the first occurrence."""
    seen: list[str] = []
    out: list[dict[str, Any]] = []
    for schema in schemas:
        key = json.dumps(schema, sort_keys=True)
        if key not in seen:
            seen.append(key)
            out.append(schema)
    return out


def type_schema(tp: Any) -> dict[str, Any]:
    """Map a Python type hint to a JSON Schema fragment.

    Handles the primitives, ``None``, ``Optional[X]`` / ``X | None``, unions,
    ``Literal``, ``list`` / ``Sequence`` / ``set``, fixed and variable-length
    tuples (nested too), ``dict`` / ``Mapping``, ``torch.device`` (a string) and
    ``torch.Tensor`` (a tensor descriptor). Anything else is unconstrained
    (``{}``), which is valid JSON Schema.

    Args:
        tp: A type hint, as returned by :func:`typing.get_type_hints`.

    Returns:
        A JSON Schema fragment.
    """
    if tp is Any or tp is inspect.Parameter.empty:
        return {}
    if tp is type(None):
        return {"type": "null"}
    if tp in _PRIMITIVES:
        return dict(_PRIMITIVES[tp])
    if _is_torch_device(tp):
        return {"type": "string", "description": "A device name such as 'cpu' or 'cuda'."}
    if _is_tensor_type(tp):
        return json.loads(json.dumps(TENSOR_DESCRIPTOR))

    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        nullable = type(None) in args
        branches = _dedupe([type_schema(a) for a in args if a is not type(None)])
        if any(not b for b in branches):  # one branch is unconstrained -> the union is too
            return {}
        schema = branches[0] if len(branches) == 1 else {"anyOf": branches}
        return {"anyOf": [schema, {"type": "null"}]} if nullable else schema
    if origin is typing.Literal:
        return {"enum": list(args)}
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": type_schema(args[0])}
        if not args:
            return {"type": "array"}
        return {
            "type": "array",
            "prefixItems": [type_schema(a) for a in args],
            "minItems": len(args),
            "maxItems": len(args),
        }
    if origin in (list, set, frozenset, collections.abc.Sequence, collections.abc.Iterable):
        items = type_schema(args[0]) if args else {}
        return {"type": "array", "items": items} if items else {"type": "array"}
    if origin in (dict, collections.abc.Mapping):
        values = type_schema(args[1]) if len(args) == 2 else {}
        return {"type": "object", "additionalProperties": values} if values else {"type": "object"}
    if tp in (list, tuple, set):
        return {"type": "array"}
    if tp is dict:
        return {"type": "object"}
    return {}


def _json_default(value: Any) -> tuple[bool, Any]:
    """Return ``(ok, value)`` with tuples turned into lists; ``ok`` is False if not JSON-safe."""

    def convert(v: Any) -> Any:
        """Recursively turn tuples into lists and dict keys into strings."""
        if isinstance(v, tuple):
            return [convert(x) for x in v]
        if isinstance(v, list):
            return [convert(x) for x in v]
        if isinstance(v, dict):
            return {str(k): convert(x) for k, x in v.items()}
        return v

    converted = convert(value)
    try:
        json.dumps(converted)
    except (TypeError, ValueError):
        return False, None
    return True, converted


def parse_docstring_args(doc: str | None) -> dict[str, str]:
    """Return ``{name: description}`` from the ``Args:`` section of a Google-style docstring.

    Continuation lines (indented deeper than the argument name) are joined to
    the description; ``Default: ...`` suffixes are kept.

    Args:
        doc: The docstring (raw or already cleaned).

    Returns:
        Descriptions keyed by argument name; empty if there is no ``Args:`` block.
    """
    if not doc:
        return {}
    lines = inspect.cleandoc(doc).splitlines()
    out: dict[str, str] = {}
    in_args = False
    arg_indent: int | None = None
    current: str | None = None
    for raw in lines:
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip())
        if _SECTION_RE.match(stripped) and indent == 0:
            in_args = stripped.split(":")[0] in ("Args", "Arguments", "Parameters")
            arg_indent, current = None, None
            continue
        if not in_args or not stripped:
            continue
        match = re.match(r"^(\*{0,2}\w+)\s*(\([^)]*\))?\s*:\s*(.*)$", stripped)
        if match and (arg_indent is None or indent <= arg_indent):
            arg_indent = indent
            current = match.group(1).lstrip("*")
            out[current] = match.group(3).strip()
        elif current is not None and arg_indent is not None and indent > arg_indent:
            out[current] = f"{out[current]} {stripped}".strip()
    return out


def _owner_of_init(cls: type) -> type:
    """Return the class in ``cls``'s MRO that defines the ``__init__`` it uses."""
    return next(klass for klass in cls.__mro__ if "__init__" in klass.__dict__)


def _forwards_kwargs(init: Any, var_kw: str) -> bool:
    """Return ``True`` if ``init`` passes its ``**var_kw`` on to another ``__init__`` call.

    Reads the source with :mod:`ast` and looks for a call such as
    ``super().__init__(..., **kwargs)`` or ``Parent.__init__(self, **kwargs)``.
    """
    import ast  # noqa: PLC0415
    import textwrap  # noqa: PLC0415

    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
    except (OSError, TypeError, SyntaxError):
        return False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "__init__"
            and any(k.arg is None and isinstance(k.value, ast.Name) and k.value.id == var_kw for k in node.keywords)
        ):
            return True
    return False


def _dataclass_props(cls: type) -> list[tuple[str, Any, Any, str]]:
    """Return ``(name, type, default, description)`` for each init field of a dataclass."""
    hints = typing.get_type_hints(cls)
    docs = parse_docstring_args(cls.__doc__)
    props = []
    for f in dataclasses.fields(cls):
        if not f.init:
            continue
        if f.default is not dataclasses.MISSING:
            default = f.default
        elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            default = f.default_factory()  # type: ignore[misc]
        else:
            default = inspect.Parameter.empty
        props.append((f.name, hints.get(f.name, Any), default, docs.get(f.name, "")))
    return props


def _constructor_props(cls: type) -> tuple[list[tuple[str, Any, Any, str]], bool]:
    """Return the constructor's parameters (following forwarded ``**kwargs``).

    Returns:
        ``(props, open_kwargs)``: the ``(name, type, default, description)``
        tuples, and whether a trailing ``**kwargs`` is swallowed without being
        forwarded (then unknown keys are accepted but ignored).
    """
    owner = _owner_of_init(cls)
    init = owner.__dict__["__init__"]
    signature = inspect.signature(init)
    names = [p for p in signature.parameters.values() if p.name != "self"]
    if dataclasses.is_dataclass(owner) and {p.name for p in names} == {
        f.name for f in dataclasses.fields(owner) if f.init
    }:
        return _dataclass_props(owner), False

    try:
        hints = typing.get_type_hints(init)
    except Exception:  # unresolvable forward references: fall back to raw annotations
        hints = {p.name: p.annotation for p in names}
    # The class docstring is usually the detailed one; __init__'s only fills gaps.
    docs = {k: v for k, v in parse_docstring_args(init.__doc__).items() if v}
    docs.update({k: v for k, v in parse_docstring_args(owner.__doc__).items() if v})
    docs.update({k: v for k, v in parse_docstring_args(cls.__doc__).items() if v})
    props: list[tuple[str, Any, Any, str]] = []
    var_kw: str | None = None
    for p in names:
        if p.kind is p.VAR_KEYWORD:
            var_kw = p.name
            continue
        if p.kind is p.VAR_POSITIONAL:
            continue
        props.append((p.name, hints.get(p.name, Any), p.default, docs.get(p.name, "")))

    if var_kw is None:
        return props, False
    parent = owner.__mro__[1]
    if parent is object or not _forwards_kwargs(init, var_kw):
        return props, True  # extra keys are swallowed without effect
    known = {name for name, *_ in props}
    parent_props, open_kwargs = _constructor_props(parent)
    props.extend(prop for prop in parent_props if prop[0] not in known)
    return props, open_kwargs


def _object_schema(title: str, props: list[tuple[str, Any, Any, str]], *, description: str = "") -> dict[str, Any]:
    """Build a JSON Schema ``object`` from ``(name, type, default, description)`` tuples."""
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, tp, default, doc in props:
        schema = type_schema(tp)
        if doc:
            schema["description"] = doc
        if default is inspect.Parameter.empty:
            required.append(name)
        else:
            ok, value = _json_default(default)
            if ok:
                schema["default"] = value
        properties[name] = schema
    schema: dict[str, Any] = {"$schema": _SCHEMA_DIALECT, "title": title, "type": "object"}
    if description:
        schema["description"] = description
    schema["properties"] = properties
    if required:
        schema["required"] = required
    return schema


def _first_paragraph(doc: str | None) -> str:
    """Return the first paragraph of a docstring, on one line."""
    if not doc:
        return ""
    return " ".join(inspect.cleandoc(doc).split("\n\n", 1)[0].split())


def dataclass_schema(cls: type) -> dict[str, Any]:
    """Return a JSON Schema ``object`` for a dataclass.

    Args:
        cls: A dataclass, such as ``ForecastInput`` or a model config.

    Returns:
        The schema. Fields without a default are listed in ``required``.

    Raises:
        TypeError: If ``cls`` is not a dataclass.
    """
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass.")
    return _object_schema(cls.__name__, _dataclass_props(cls), description=_first_paragraph(cls.__doc__))


def config_class_schema(cls: type) -> dict[str, Any]:
    """Return a JSON Schema ``object`` for any config class.

    Dataclass configs give one property per field. Other configs give one
    property per constructor parameter, including the parameters of the parent
    classes that receive forwarded ``**kwargs``. If a constructor swallows extra
    keyword arguments without forwarding them, the schema says so
    (``additionalProperties`` is ``true`` and the description warns that
    unknown keys are ignored); otherwise unknown keys are rejected.

    Args:
        cls: A config class.

    Returns:
        The schema; every listed property can be passed to ``cls(...)``.
    """
    props, open_kwargs = _constructor_props(cls)
    schema = _object_schema(cls.__name__, props, description=_first_paragraph(cls.__doc__))
    schema["additionalProperties"] = open_kwargs
    if open_kwargs:
        schema["description"] = (schema.get("description", "") + " Unknown keys are accepted but ignored.").strip()
    return schema


def forecast_input_schema() -> dict[str, Any]:
    """Return the JSON Schema of :class:`~s_transformers_lib.interfaces.forecasting.ForecastInput`."""
    from .interfaces.forecasting import ForecastInput  # noqa: PLC0415

    return dataclass_schema(ForecastInput)


def forecast_output_schema() -> dict[str, Any]:
    """Return the JSON Schema of :class:`~s_transformers_lib.interfaces.forecasting.ForecastOutput`."""
    from .interfaces.forecasting import ForecastOutput  # noqa: PLC0415

    return dataclass_schema(ForecastOutput)


def training_config_schema() -> dict[str, Any]:
    """Return the JSON Schema of :class:`~s_transformers_lib.interfaces.forecasting.TrainingConfig`."""
    from .interfaces.forecasting import TrainingConfig  # noqa: PLC0415

    return dataclass_schema(TrainingConfig)


def model_config_schema(name: str) -> dict[str, Any]:
    """Return the JSON Schema of a model's config class.

    Args:
        name: Canonical model key or alias.

    Returns:
        The schema (see :func:`config_class_schema`). Imports the model package.

    Raises:
        KeyError: If the model name is unknown.
    """
    from .models import get_config_class  # noqa: PLC0415

    return config_class_schema(get_config_class(name))
