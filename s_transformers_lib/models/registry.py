"""Lazy model/config registry for public model API."""

from __future__ import annotations

from importlib import import_module
from typing import Any


# Canonical model key -> class name mapping
MODEL_REGISTRY: dict[str, str] = {
    "airformer": "AirFormer",
    "autoformer": "Autoformer",
    "basisformer": "BasisFormer",
    "card": "CARD",
    "cats": "CATS",
    "chronos2": "Chronos2",
    "chronos_bolt": "ChronoBoltPretrained",
    "contiformer_fast": "ContiFormerFast",
    "crossformer": "Crossformer",
    "deformable_tst": "DeformableTST",
    "earthformer": "Earthformer",
    "etsformer": "ETSformer",
    "fedformer": "FEDformer",
    "informer": "Informer",
    "itransformer": "iTransformer",
    "lag_llama": "LagLlama",
    "multipatchformer": "MultiPatchFormer",
    "nonstationary_transformer": "NonstationaryTransformer",
    "patchtst": "PatchTST",
    "pathformer": "Pathformer",
    "pyraformer": "Pyraformer",
    "quatformer": "Quatformer",
    "reformer": "Reformer",
    "scaleformer": "Scaleformer",
    "spacetimeformer": "Spacetimeformer",
    "tft": "TFT",
    "timesfm": "TimesFM",
    "timexer": "TimeXer",
    "toto2": "Toto2",
    "tpatchgnn": "tPatchGNN",
    "transformer": "VanillaTransformer",
    "triformer": "Triformer",
}

# Canonical model key -> config class name mapping
CONFIG_REGISTRY: dict[str, str] = {
    "airformer": "AirFormerConfig",
    "autoformer": "AutoformerConfig",
    "basisformer": "BasisFormerConfig",
    "card": "CARDConfig",
    "cats": "CATSConfig",
    "chronos2": "Chronos2Config",
    "chronos_bolt": "ChronoBoltConfig",
    "contiformer_fast": "ContiFormerFastConfig",
    "crossformer": "CrossformerConfig",
    "deformable_tst": "DeformableTSTConfig",
    "earthformer": "EarthformerConfig",
    "etsformer": "ETSformerConfig",
    "fedformer": "FEDformerConfig",
    "informer": "InformerConfig",
    "itransformer": "iTransformerConfig",
    "lag_llama": "LagLlamaConfig",
    "multipatchformer": "MultiPatchFormerConfig",
    "nonstationary_transformer": "NonstationaryTransformerConfig",
    "patchtst": "PatchTSTConfig",
    "pathformer": "PathformerConfig",
    "pyraformer": "PyraformerConfig",
    "quatformer": "QuatformerConfig",
    "reformer": "ReformerConfig",
    "scaleformer": "ScaleformerConfig",
    "spacetimeformer": "SpacetimeformerConfig",
    "tft": "TFTConfig",
    "timesfm": "TimesFMConfig",
    "timexer": "TimeXerConfig",
    "toto2": "Toto2Config",
    "tpatchgnn": "tPatchGNNConfig",
    "transformer": "TransformerConfig",
    "triformer": "TriformerConfig",
}


# Backward-compat and ergonomics aliases (all normalized to lowercase).
MODEL_ALIASES: dict[str, str] = {
    "vanillatransformer": "transformer",
    "vanilla_transformer": "transformer",
    "nonstationary": "nonstationary_transformer",
    "non_stationary_transformer": "nonstationary_transformer",
    "spacetime_former": "spacetimeformer",
    "space_time_former": "spacetimeformer",
    "i_transformer": "itransformer",
    "lagllama": "lag_llama",
    "lag-llama": "lag_llama",
    "lag_llama_pretrained": "lag_llama",
    "lag_llama_pt": "lag_llama",
    "lag-llama-pretrained": "lag_llama",
    "chronos_2": "chronos2",
    "chronos2_pretrained": "chronos2",
    "chronos2-pretrained": "chronos2",
    "chronos_2_pretrained": "chronos2",
    "contiformer-fast": "contiformer_fast",
    "contiformerfast": "contiformer_fast",
    # The published ContiFormer solves one ODE per pair of time steps, far too slow to
    # train in practice; contiformer_fast replaces it (same model and parameters), so
    # the original name resolves to it. Its code stays as the base of contiformer_fast.
    "contiformer": "contiformer_fast",
    "chronos-bolt": "chronos_bolt",
    "chronosbolt": "chronos_bolt",
    "t_patchgnn": "tpatchgnn",
    "times_fm": "timesfm",
    "timesfm3": "timesfm",
    "timesfm_3": "timesfm",
    "t_patch_gnn": "tpatchgnn",
}


def _module_name(model_key: str) -> str:
    """Return the import path of the package that implements ``model_key``."""
    return f"s_transformers_lib.models.{model_key}"


def _load_symbol(model_key: str, symbol_name: str) -> Any:
    """Import the model package of ``model_key`` and return ``symbol_name`` from it."""
    module = import_module(_module_name(model_key))
    return getattr(module, symbol_name)


def _normalize_model_name(name: str) -> str:
    """Lower-case ``name`` and turn dashes and spaces into underscores."""
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _resolve_model_key(model_name: str) -> str:
    """Map a name or alias to its canonical key; unknown names come back normalized."""
    normalized = _normalize_model_name(model_name)
    if normalized in MODEL_REGISTRY:
        return normalized
    return MODEL_ALIASES.get(normalized, normalized)


def suggest_model_names(model_name: str, n: int = 3) -> list[str]:
    """Return up to ``n`` canonical model keys spelled similarly to ``model_name``.

    Used to build "did you mean ...?" messages for people and agents. Aliases
    are matched too, but the suggestions are always canonical keys.

    Args:
        model_name: The name that could not be resolved.
        n: Maximum number of suggestions.

    Returns:
        Canonical keys, closest first; empty if nothing is similar.
    """
    from difflib import get_close_matches  # noqa: PLC0415

    normalized = _normalize_model_name(model_name)
    candidates = list(MODEL_REGISTRY) + list(MODEL_ALIASES)
    suggestions: list[str] = []
    for match in get_close_matches(normalized, candidates, n=3 * n, cutoff=0.6):
        key = MODEL_ALIASES.get(match, match)
        if key not in suggestions:
            suggestions.append(key)
    return suggestions[:n]


def resolve_model_name(model_name: str) -> str:
    """Return the canonical registry key for a model name or alias.

    Matching ignores case, surrounding spaces, dashes and spaces
    (``"Chronos-Bolt"`` -> ``"chronos_bolt"``) and accepts the aliases in
    ``MODEL_ALIASES`` (``"lag_llama_pretrained"`` -> ``"lag_llama"``).
    Calling it imports neither torch nor any model.

    Args:
        model_name: A canonical key, an alias, or a spelling variant of either.

    Returns:
        The canonical key, as listed by :func:`list_models`.

    Raises:
        KeyError: If the name is unknown. The message suggests close names.
    """
    key = _resolve_model_key(model_name)
    if key in MODEL_REGISTRY:
        return key
    suggestions = suggest_model_names(model_name)
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    raise KeyError(
        f"Unknown model {model_name!r}.{hint} "
        f"Available ({len(MODEL_REGISTRY)}): {', '.join(list_models())}."
    )


def get_model_class(model_name: str) -> type:
    """Return the model class for a model name or alias.

    Args:
        model_name: Canonical key or alias (see :func:`resolve_model_name`).

    Returns:
        The model class (imports the model package on first use).

    Raises:
        KeyError: If the name is unknown.
    """
    key = resolve_model_name(model_name)
    return _load_symbol(key, MODEL_REGISTRY[key])


def get_config_class(model_name: str) -> type:
    """Return the config class for a model name or alias.

    Args:
        model_name: Canonical key or alias (see :func:`resolve_model_name`).

    Returns:
        The config class (imports the model package on first use).

    Raises:
        KeyError: If the name is unknown.
    """
    key = resolve_model_name(model_name)
    return _load_symbol(key, CONFIG_REGISTRY[key])


def create_model(model_name: str, config: Any, **kwargs: Any) -> Any:
    """Create a model from its registry name and a config.

    Args:
        model_name: Canonical key or alias (see :func:`resolve_model_name`).
        config: A config object of the model's config class, or a dict of its fields.
        **kwargs: Forwarded to the model constructor.

    Returns:
        The model instance.
    """
    model_cls = get_model_class(model_name)
    return model_cls(config, **kwargs)


def list_models() -> list[str]:
    """Return the canonical keys of all registered models, sorted."""
    return sorted(MODEL_REGISTRY.keys())
