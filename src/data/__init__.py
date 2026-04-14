"""Data utilities for time-series Transformer models.

Submodules
----------
- **metrics** — Pure-PyTorch forecasting metrics (MSE, MAE, RMSE, MAPE, sMAPE, MASE).
- **scalers** — Reversible channel-wise scalers (Standard, MinMax, Robust).
- **revin** — Reversible Instance Normalization (``nn.Module``).
- **time_features** — Calendar extraction, cyclical encoding, Time2Vec.
- **masking** — Padding / NaN masks and SDPA-compatible attention masks.
- **imputation** — Vectorised fill strategies (zero, mean, forward-fill, linear interp).
- **datasets** — Sliding-window ``Dataset`` and ``DataLoader`` factory.
"""

# -- Metrics --
from src.data.metrics import (
    compute_all_metrics,
    mae,
    mape,
    mase,
    mse,
    rmse,
    smape,
)

# -- Scalers --
from src.data.scalers import MinMaxScaler, RobustScaler, StandardScaler

# -- RevIN --
from src.data.revin import RevIN

# -- Time features --
from src.data.time_features import (
    FREQ_MAP,
    Time2Vec,
    cyclical_encode,
    extract_time_features,
)

# -- Masking --
from src.data.masking import (
    combine_masks,
    create_nan_mask,
    create_padding_mask,
    to_attention_mask,
)

# -- Imputation --
from src.data.imputation import forward_fill, linear_interpolate, mean_fill, zero_fill

# -- Datasets --
from src.data.datasets import TimeSeriesDataset, create_dataloaders

__all__ = [
    # metrics
    "mse", "mae", "rmse", "mape", "smape", "mase", "compute_all_metrics",
    # scalers
    "StandardScaler", "MinMaxScaler", "RobustScaler",
    # revin
    "RevIN",
    # time features
    "FREQ_MAP", "extract_time_features", "cyclical_encode", "Time2Vec",
    # masking
    "create_padding_mask", "create_nan_mask", "combine_masks", "to_attention_mask",
    # imputation
    "zero_fill", "mean_fill", "forward_fill", "linear_interpolate",
    # datasets
    "TimeSeriesDataset", "create_dataloaders",
]
