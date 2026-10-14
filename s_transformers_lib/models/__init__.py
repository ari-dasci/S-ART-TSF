"""Transformer model implementations.

This module exposes model and config classes via lazy imports to avoid
importing every submodule (and optional dependencies) at package import time.
"""

import warnings
from typing import TYPE_CHECKING

from .registry import (
    MODEL_REGISTRY,
    CONFIG_REGISTRY,
    get_model_class,
    get_config_class,
    create_model,
    list_models,
    resolve_model_name,
    suggest_model_names,
)

if TYPE_CHECKING:
    from ..models.airformer import AirFormer, AirFormerConfig
    from ..models.autoformer import Autoformer, AutoformerConfig
    from ..models.basisformer import BasisFormer, BasisFormerConfig
    from ..models.card import CARD, CARDConfig
    from ..models.cats import CATS, CATSConfig
    from ..models.chronos2 import Chronos2, Chronos2Config
    from ..models.contiformer import ContiFormer, ContiFormerConfig
    from ..models.contiformer_fast import ContiFormerFast, ContiFormerFastConfig
    from ..models.crossformer import Crossformer, CrossformerConfig
    from ..models.deformable_tst import DeformableTST, DeformableTSTConfig
    from ..models.earthformer import Earthformer, EarthformerConfig
    from ..models.etsformer import ETSformer, ETSformerConfig
    from ..models.fedformer import FEDformer, FEDformerConfig
    from ..models.informer import Informer, InformerConfig
    from ..models.itransformer import iTransformer, iTransformerConfig
    from ..models.lag_llama import LagLlama, LagLlamaConfig
    from ..models.multipatchformer import MultiPatchFormer, MultiPatchFormerConfig
    from ..models.nonstationary_transformer import (
        NonstationaryTransformer,
        NonstationaryTransformerConfig,
    )
    from ..models.patchtst import PatchTST, PatchTSTConfig
    from ..models.pathformer import Pathformer, PathformerConfig
    from ..models.pyraformer import Pyraformer, PyraformerConfig
    from ..models.quatformer import Quatformer, QuatformerConfig
    from ..models.reformer import Reformer, ReformerConfig
    from ..models.scaleformer import Scaleformer, ScaleformerConfig
    from ..models.spacetimeformer import Spacetimeformer, SpacetimeformerConfig
    from ..models.tft import TFT, TFTConfig
    from ..models.timexer import TimeXer, TimeXerConfig
    from ..models.tpatchgnn import tPatchGNN, tPatchGNNConfig
    from ..models.transformer import VanillaTransformer, TransformerConfig
    from ..models.triformer import Triformer, TriformerConfig
    from ..models.toto2 import Toto2, Toto2Config

# Public symbols exposed by this module.
__all__ = [
    "AirFormer", "AirFormerConfig",
    "Autoformer", "AutoformerConfig",
    "BasisFormer", "BasisFormerConfig",
    "CARD", "CARDConfig",
    "CATS", "CATSConfig",
    "Chronos2", "Chronos2Config",
    "ContiFormer", "ContiFormerConfig",
    "ContiFormerFast", "ContiFormerFastConfig",
    "Crossformer", "CrossformerConfig",
    "DeformableTST", "DeformableTSTConfig",
    "Earthformer", "EarthformerConfig",
    "ETSformer", "ETSformerConfig",
    "FEDformer", "FEDformerConfig",
    "Informer", "InformerConfig",
    "iTransformer", "iTransformerConfig",
    "LagLlama", "LagLlamaConfig",
    "MultiPatchFormer", "MultiPatchFormerConfig",
    "NonstationaryTransformer", "NonstationaryTransformerConfig",
    "PatchTST", "PatchTSTConfig",
    "Pathformer", "PathformerConfig",
    "Pyraformer", "PyraformerConfig",
    "Quatformer", "QuatformerConfig",
    "Reformer", "ReformerConfig",
    "Scaleformer", "ScaleformerConfig",
    "Spacetimeformer", "SpacetimeformerConfig",
    "tPatchGNN", "tPatchGNNConfig",
    "TFT", "TFTConfig",
    "TimeXer", "TimeXerConfig",
    "Toto2", "Toto2Config",
    "VanillaTransformer", "TransformerConfig",
    "Triformer", "TriformerConfig",
    # Registry helpers
    "MODEL_REGISTRY", "CONFIG_REGISTRY",
    "get_model_class", "get_config_class", "create_model", "list_models",
    "resolve_model_name", "suggest_model_names",
]


# Backward-compat alias (old typo in __all__).
_COMPAT_ALIASES = {
    "LagLlamaPretrained": "LagLlama",
    "LagLlamaPretrainedConfig": "LagLlamaConfig",
    "ETSFormerConfig": "ETSformerConfig",
    "SpaceTimeFormer": "Spacetimeformer",
    "SpaceTimeFormerConfig": "SpacetimeformerConfig",
    "TPatchGNN": "tPatchGNN",
    "TPatchGNNConfig": "tPatchGNNConfig",
    "ITransformer": "iTransformer",
    "ITransformerConfig": "iTransformerConfig",
}


_CANONICAL_NAME_POLICY = {
    "LagLlamaPretrained": "LagLlama",
    "LagLlamaPretrainedConfig": "LagLlamaConfig",
    "ETSFormerConfig": "ETSformerConfig",
    "SpaceTimeFormer": "Spacetimeformer",
    "SpaceTimeFormerConfig": "SpacetimeformerConfig",
    "TPatchGNN": "tPatchGNN",
    "TPatchGNNConfig": "tPatchGNNConfig",
    "ITransformer": "iTransformer",
    "ITransformerConfig": "iTransformerConfig",
}


def __getattr__(name: str):
    """Lazy-load model/config classes on first access."""
    target_name = _COMPAT_ALIASES.get(name, name)

    if name in _CANONICAL_NAME_POLICY:
        warnings.warn(
            (
                f"'{name}' is deprecated and will be removed in a future release. "
                f"Use '{_CANONICAL_NAME_POLICY[name]}' instead."
            ),
            DeprecationWarning,
            stacklevel=2,
        )

    for model_name, model_cls_name in MODEL_REGISTRY.items():
        if target_name == model_cls_name:
            return get_model_class(model_name)

    for model_name, config_cls_name in CONFIG_REGISTRY.items():
        if target_name == config_cls_name:
            return get_config_class(model_name)

    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    """List the public names, including the lazily loaded classes and compat aliases."""
    return sorted(set(__all__ + list(_COMPAT_ALIASES.keys())))
