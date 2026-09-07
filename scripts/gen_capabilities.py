"""Regenerate ``s_transformers_lib/capabilities.yaml`` from per-model declarations.

Each ``models/<name>/config.py`` declares an authoritative ``CAPABILITIES``
(:class:`ModelCapabilities`). Importing a config triggers its model package
(torch + model deps), so we materialize the declarations into a small YAML cache
at dev time; ``s_transformers_lib.capabilities()`` then loads that cache at
runtime WITHOUT importing torch or any model.

Run from the repo root (in an env with the models importable):

    python scripts/gen_capabilities.py

A CI test (tests/test_capabilities_consistency.py) asserts the cache stays in
sync with the declarations.
"""

from __future__ import annotations

import dataclasses
import importlib
import pathlib

import yaml

from s_transformers_lib.models import list_models

_HEADER = (
    "# Generated from per-model ModelCapabilities declarations in each\n"
    "# models/<name>/config.py (run scripts/gen_capabilities.py). Do NOT hand-edit;\n"
    "# edit the CAPABILITIES in the model's config.py and regenerate. This cache lets\n"
    "# capabilities() load without importing torch/model deps.\n"
)


def collect() -> dict[str, dict]:
    """Return ``{model: asdict(CAPABILITIES)}`` read from every config.py."""
    out: dict[str, dict] = {}
    for name in list_models():
        mod = importlib.import_module(f"s_transformers_lib.models.{name}.config")
        caps = getattr(mod, "CAPABILITIES", None)
        if caps is None:
            raise RuntimeError(f"{name}: config.py does not declare CAPABILITIES")
        out[name] = dataclasses.asdict(caps)
    return out


def main() -> None:
    """Write the capabilities cache next to the package."""
    data = collect()
    path = pathlib.Path(__file__).resolve().parent.parent / "s_transformers_lib" / "capabilities.yaml"
    with path.open("w") as fh:
        fh.write(_HEADER)
        yaml.safe_dump(data, fh, sort_keys=True, default_flow_style=False)
    print(f"wrote {len(data)} capability entries -> {path}")


if __name__ == "__main__":
    main()
