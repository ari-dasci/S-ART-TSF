"""
Chronos-Bolt: Zero-shot pretrained foundation model wrapper.

Wraps Amazon's official Chronos-Bolt pipeline (``chronos-forecasting``)
in the unified benchmark API. Weights are downloaded from HuggingFace
automatically on the first ``predict()`` call.

Model IDs:
    - amazon/chronos-bolt-tiny   (~1 M params)
    - amazon/chronos-bolt-mini   (~7 M params)
    - amazon/chronos-bolt-small  (~21 M params, default)
    - amazon/chronos-bolt-base   (~205 M params)
"""

from .config import ChronoBoltConfig
from .model import ChronoBoltPretrained

__all__ = [
    "ChronoBoltPretrained",
    "ChronoBoltConfig",
]
