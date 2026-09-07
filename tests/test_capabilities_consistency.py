"""The capabilities.yaml cache must match the per-model config.py declarations.

Guards against the cache drifting from the authoritative ``CAPABILITIES``
declared in each model's config.py (regenerate with scripts/gen_capabilities.py).
"""

from __future__ import annotations

import dataclasses
import importlib

from s_transformers_lib.interfaces.capabilities import ModelCapabilities, load_capabilities
from s_transformers_lib.models import list_models


def test_cache_matches_declarations():
    cached = load_capabilities()  # loaded from the YAML cache (no torch import)
    for name in list_models():
        mod = importlib.import_module(f"s_transformers_lib.models.{name}.config")
        declared = getattr(mod, "CAPABILITIES", None)
        assert isinstance(declared, ModelCapabilities), f"{name} lacks CAPABILITIES"
        assert name in cached, f"{name} missing from capabilities.yaml cache"
        assert dataclasses.asdict(declared) == dataclasses.asdict(cached[name]), (
            f"{name}: capabilities.yaml is stale — run scripts/gen_capabilities.py"
        )


def test_every_model_declares_capabilities():
    cached = load_capabilities()
    assert set(cached) >= set(list_models())
