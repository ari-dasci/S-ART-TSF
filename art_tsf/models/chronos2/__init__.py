"""
Chronos-2: zero-shot pretrained foundation model wrapper.

Wraps Amazon's official Chronos-2 pipeline (``chronos-forecasting`` >= 2.0)
in the unified benchmark API. Weights (``amazon/chronos-2``, 120 M params)
are downloaded from HuggingFace automatically on the first ``predict()`` call.

Chronos-2 is a foundation model: the library offers it only with its
official pretrained weights (``fit()`` is a no-op).  ``chronos2_pretrained``
is accepted as an alias of ``chronos2``.
"""

from .config import Chronos2Config
from .model import Chronos2

__all__ = [
    "Chronos2",
    "Chronos2Config",
]
