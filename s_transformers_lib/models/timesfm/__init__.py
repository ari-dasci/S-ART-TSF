"""
TimesFM: zero-shot pretrained foundation model wrapper (Google Research).

ICML 2024: A decoder-only foundation model for time-series forecasting
(Das, Kong, Sen and Zhou). GitHub: https://github.com/google-research/timesfm

Wraps the official TimesFM inference code in the unified API. Weights are
downloaded from HuggingFace on the first ``predict()`` call.

Model IDs:
    - google/timesfm-3.0-pytorch       (~0.3 B params, multivariate, default;
      TimesFM Non-Commercial License v1.0)
    - google/timesfm-2.5-200m-pytorch  (~200 M params, univariate; Apache-2.0)
"""

from .config import TIMESFM3_MODEL_ID, TIMESFM25_MODEL_ID, TimesFMConfig
from .model import TimesFM

__all__ = [
    "TimesFM",
    "TimesFMConfig",
    "TIMESFM3_MODEL_ID",
    "TIMESFM25_MODEL_ID",
]
