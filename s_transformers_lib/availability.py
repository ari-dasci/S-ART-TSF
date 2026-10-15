"""Can a model run here? Runtime availability checks for the pretrained wrappers.

The declared capabilities say what a model *is*; this module says whether it can
*run in the current environment*. An agent (or a person) should not be offered
a model whose package is missing, whose Python is too old, or whose weights
cannot be loaded because the machine is offline.

The checks are cheap and import nothing heavy:

* packages: ``importlib.util.find_spec`` (the module is located, not imported);
* Python version: ``sys.version_info``;
* weights: the HuggingFace cache directory is inspected on disk (no network).

The requirements come from the ``requirements`` block of ``model_docs.yaml``. Models
trained from scratch have no such block: they can always be built, but they must
be trained with ``fit()`` before their forecasts mean anything.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .interfaces.capabilities import capabilities
from .model_cards import load_model_docs
from .models.registry import resolve_model_name

#: Values of ``HF_HUB_OFFLINE`` that mean "never download".
_TRUTHY = {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Availability:
    """Whether a model can run in the current environment, and why not.

    Attributes:
        model: Canonical model key.
        is_pretrained_zeroshot: The model ships pretrained weights.
        needs_training: The model must be trained with ``fit()`` before use.
        can_forecast_zero_shot: The model is pretrained, everything it needs to
            forecast right now is present (or can be downloaded) and it has no
            known issue (``known_issue`` in ``model_docs.yaml``).
        missing_packages: Importable modules that are not installed.
        python_ok: The running Python satisfies the model's minimum version.
        weights: Status of each weight repository: ``"cached"`` (on disk),
            ``"will_download"`` (not on disk, downloads are allowed) or
            ``"unavailable_offline"`` (not on disk and ``HF_HUB_OFFLINE`` is set).
        install: Command that installs the missing packages, if any.
        reasons: Human-readable explanations of everything that blocks the model.
    """

    model: str
    is_pretrained_zeroshot: bool
    needs_training: bool
    can_forecast_zero_shot: bool
    missing_packages: list[str] = field(default_factory=list)
    python_ok: bool = True
    weights: dict[str, str] = field(default_factory=dict)
    install: str | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the availability as a JSON-serialisable dict."""
        return asdict(self)


def _module_installed(module: str) -> bool:
    """Return ``True`` if ``module`` can be imported (it is located, not imported)."""
    return importlib.util.find_spec(module) is not None


def hf_offline() -> bool:
    """Return ``True`` if HuggingFace downloads are disabled (``HF_HUB_OFFLINE``)."""
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in _TRUTHY


def hf_hub_cache_dir() -> Path:
    """Return the HuggingFace hub cache directory, honouring ``HF_HUB_CACHE`` / ``HF_HOME``.

    Falls back to the documented default (``~/.cache/huggingface/hub``) when
    ``huggingface_hub`` is not installed.
    """
    try:
        from huggingface_hub import constants  # noqa: PLC0415

        return Path(constants.HF_HUB_CACHE)
    except ImportError:  # pragma: no cover - huggingface_hub ships with the pretrained extra
        home = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
        return Path(os.environ.get("HF_HUB_CACHE", os.path.join(home, "hub")))


def weights_cached(repo_id: str, cache_dir: Path | None = None) -> bool:
    """Return ``True`` if a snapshot of ``repo_id`` is in the HuggingFace cache.

    Args:
        repo_id: HuggingFace model repository, e.g. ``"amazon/chronos-bolt-small"``.
        cache_dir: Hub cache to inspect; defaults to :func:`hf_hub_cache_dir`.

    Returns:
        Whether at least one non-empty snapshot directory exists. Nothing is
        downloaded and no network access is attempted.
    """
    root = (cache_dir or hf_hub_cache_dir()) / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not root.is_dir():
        return False
    return any(snapshot.is_dir() and any(snapshot.iterdir()) for snapshot in root.iterdir())


def _python_satisfies(minimum: str | None) -> bool:
    """Return ``True`` if the running Python is at least ``minimum`` (``"3.12"``)."""
    if not minimum:
        return True
    wanted = tuple(int(part) for part in str(minimum).split("."))
    return sys.version_info[: len(wanted)] >= wanted


def check_availability(name: str, *, cache_dir: Path | None = None) -> Availability:
    """Check whether ``name`` can forecast in the current environment.

    Args:
        name: Canonical model key or alias.
        cache_dir: HuggingFace hub cache to inspect (defaults to the active one).

    Returns:
        An :class:`Availability`. For models trained from scratch,
        ``needs_training`` is ``True`` and ``can_forecast_zero_shot`` is ``False``.

    Raises:
        KeyError: If the model name is unknown.
    """
    key = resolve_model_name(name)
    caps = capabilities(key)
    if not caps.is_pretrained_zeroshot:
        return Availability(
            model=key,
            is_pretrained_zeroshot=False,
            needs_training=True,
            can_forecast_zero_shot=False,
            reasons=[
                f"{key} has no pretrained weights: train it with fit() on your data "
                "before predicting (an untrained model returns meaningless numbers)."
            ],
        )

    docs = load_model_docs().get(key, {})
    runtime = docs.get("requirements", {})
    reasons: list[str] = []
    if docs.get("known_issue"):
        reasons.append(f"known issue: {docs['known_issue']}")

    missing = [m for m in runtime.get("python_packages", []) if not _module_installed(m)]
    if missing:
        reasons.append(f"missing Python package(s) {', '.join(missing)}: {runtime.get('install', '')}".strip())

    python_ok = _python_satisfies(runtime.get("python_min"))
    if not python_ok:
        running = ".".join(str(v) for v in sys.version_info[:3])
        reasons.append(f"needs Python >= {runtime['python_min']} (running {running}).")

    offline = hf_offline()
    weights: dict[str, str] = {}
    for repo in runtime.get("weights", []):
        if weights_cached(repo, cache_dir):
            weights[repo] = "cached"
        elif offline:
            weights[repo] = "unavailable_offline"
            reasons.append(
                f"weights {repo} are not in the HuggingFace cache and HF_HUB_OFFLINE is set: "
                "download them once with downloads enabled."
            )
        else:
            weights[repo] = "will_download"

    return Availability(
        model=key,
        is_pretrained_zeroshot=True,
        needs_training=False,
        can_forecast_zero_shot=not reasons,
        missing_packages=missing,
        python_ok=python_ok,
        weights=weights,
        install=runtime.get("install") if missing else None,
        reasons=reasons,
    )
