"""
Toto 2.0: Zero-shot pretrained foundation model wrapper.

Wraps Datadog's official Toto 2.0 model (importable module ``toto2``, from the
``toto-2`` package — install the umbrella package with ``pip install
toto-models``) in the unified benchmark API. Weights are downloaded from
HuggingFace automatically on the first ``predict()`` call. Natively
multivariate and probabilistic (quantile output; the wrapper returns the 0.5
quantile).

Requires Python >=3.12 in a DEDICATED environment — see the package-level
README for `uv`-based setup instructions; it is incompatible with a Python
3.11 (or older) install of this library.

Paper: Toto (Time Series Optimized Transformer for Observability), DataDog.
Repo:  https://github.com/DataDog/toto

Model IDs:
    - Datadog/Toto-2.0-4m    (~4 M params)
    - Datadog/Toto-2.0-22m   (~22 M params, default)
    - Datadog/Toto-2.0-313m  (~313 M params)
    - Datadog/Toto-2.0-1B    (~1 B params)
    - Datadog/Toto-2.0-2.5B  (~2.5 B params)
"""

from .config import Toto2Config
from .model import Toto2

__all__ = [
    "Toto2",
    "Toto2Config",
]
