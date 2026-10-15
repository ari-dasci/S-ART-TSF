"""Model cards: one description of each model that people and agents both read.

A card composes three sources, each authored once:

1. **Declared**: :class:`~s_transformers_lib.interfaces.capabilities.ModelCapabilities`
   (from the model's ``config.py``, cached in ``capabilities.yaml``) and the JSON
   Schema of the model's config (:mod:`s_transformers_lib.schemas`).
2. **Documented**: summary, paper, selection hints and, for the pretrained
   wrappers, the runtime requirements, hand-written in ``model_docs.yaml``.
3. **Empirical** (optional): runtime evidence measured by an external benchmark
   (``runtime_evidence.json``, not shipped yet), kept apart so that declared and
   measured facts stay distinguishable.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from .interfaces.capabilities import ModelCapabilities, capabilities
from .models.registry import resolve_model_name

# Hand-written docs (shipped) and benchmark-fed runtime evidence (optional).
_DOCS_FILE = Path(__file__).resolve().parent / "model_docs.yaml"
_RUNTIME_FILE = Path(__file__).resolve().parent / "runtime_evidence.json"


@dataclass
class ModelCard:
    """A complete, machine- and human-readable description of one model.

    Attributes:
        name: Canonical model key.
        family: Batch/architecture family (see ``ModelCapabilities.family``).
        capabilities: Declared capabilities.
        summary: One-sentence description of the architecture.
        paper: Reference of the original method.
        needs_training: ``True`` unless the model ships pretrained weights.
        selection_hints: ``{"good_for": [...], "avoid_when": [...]}``.
        requirements: Packages, Python version and weights a pretrained wrapper
            needs at run time (empty for models trained from scratch).
        config_schema: JSON Schema of the model's config (empty when not requested).
        runtime: Empirical evidence from a benchmark, with its provenance.
        known_issue: A verified problem that makes the model unfit for use
            (empty when there is none).
        notes: Problems found while building the card (for example a config
            schema that could not be generated).
    """

    name: str
    family: str
    capabilities: ModelCapabilities
    summary: str = ""
    paper: str = ""
    needs_training: bool = True
    selection_hints: dict[str, Any] = field(default_factory=dict)
    requirements: dict[str, Any] = field(default_factory=dict)
    config_schema: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)
    known_issue: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Flatten the card to a plain, JSON-serialisable dict."""
        d = asdict(self)
        d["capabilities"] = asdict(self.capabilities)
        return d


@lru_cache(maxsize=1)
def load_model_docs() -> dict[str, dict[str, Any]]:
    """Return the hand-written docs of every model, keyed by canonical name.

    Reads ``model_docs.yaml`` once per process.
    """
    import yaml  # noqa: PLC0415

    return yaml.safe_load(_DOCS_FILE.read_text(encoding="utf-8")) or {}


def _load_runtime_evidence() -> dict[str, Any]:
    """Return the optional benchmark evidence (``{}`` while none is shipped)."""
    if not _RUNTIME_FILE.is_file():
        return {}
    return json.loads(_RUNTIME_FILE.read_text(encoding="utf-8"))


def describe_model(name: str, *, with_config_schema: bool = True) -> ModelCard:
    """Assemble the :class:`ModelCard` of a model.

    Args:
        name: Canonical model key or alias (``"Chronos-Bolt"`` works).
        with_config_schema: Include the JSON Schema of the model's config. This
            imports the model package (and torch); pass ``False`` for a light card.

    Returns:
        The card, under the canonical name.

    Raises:
        KeyError: If the name is unknown (the message suggests close names).
    """
    key = resolve_model_name(name)
    caps = capabilities(key)
    docs = load_model_docs().get(key, {})
    notes: list[str] = []

    config_schema: dict[str, Any] = {}
    if with_config_schema:
        from .schemas import model_config_schema  # noqa: PLC0415

        try:
            config_schema = model_config_schema(key)
        except Exception as exc:  # the card stays useful, but the failure is reported
            notes.append(f"config schema unavailable: {type(exc).__name__}: {exc}")

    return ModelCard(
        name=key,
        family=caps.family,
        capabilities=caps,
        summary=docs.get("summary", ""),
        paper=docs.get("paper", ""),
        needs_training=not caps.is_pretrained_zeroshot,
        selection_hints=docs.get("selection_hints", {}),
        requirements=docs.get("requirements", {}),
        config_schema=config_schema,
        runtime=_load_runtime_evidence().get(key, {}),
        known_issue=docs.get("known_issue", ""),
        notes=notes,
    )
