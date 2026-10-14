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
    "contiformer": "ContiFormer",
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
    "contiformer": "ContiFormerConfig",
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
    "chronos-bolt": "chronos_bolt",
    "chronosbolt": "chronos_bolt",
    "t_patchgnn": "tpatchgnn",
    "t_patch_gnn": "tpatchgnn",
}


def _module_name(model_key: str) -> str:
    return f"s_transformers_lib.models.{model_key}"


def _load_symbol(model_key: str, symbol_name: str) -> Any:
    module = import_module(_module_name(model_key))
    return getattr(module, symbol_name)


def _normalize_model_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _resolve_model_key(model_name: str) -> str:
    normalized = _normalize_model_name(model_name)
    if normalized in MODEL_REGISTRY:
        return normalized
    return MODEL_ALIASES.get(normalized, normalized)


def get_model_class(model_name: str):
    """Return model class by canonical model key."""
    key = _resolve_model_key(model_name)
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{model_name}'. Available: {list_models()}")
    return _load_symbol(key, MODEL_REGISTRY[key])


def get_config_class(model_name: str):
    """Return config class by canonical model key."""
    key = _resolve_model_key(model_name)
    if key not in CONFIG_REGISTRY:
        raise KeyError(f"Unknown model '{model_name}'. Available: {list_models()}")
    return _load_symbol(key, CONFIG_REGISTRY[key])


def create_model(model_name: str, config: Any, **kwargs: Any):
    """Factory helper to create a model from registry name and config."""
    model_cls = get_model_class(model_name)
    return model_cls(config, **kwargs)


def list_models() -> list[str]:
    """List available canonical model keys."""
    return sorted(MODEL_REGISTRY.keys())
