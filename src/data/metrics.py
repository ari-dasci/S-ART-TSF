"""Pure-PyTorch forecasting metrics.

All functions accept and return :class:`torch.Tensor` so computations stay on
the GPU when possible.  Call ``.item()`` on the result when a plain float is
needed.

Typical usage::

    from src.data.metrics import mse, mae, compute_all_metrics

    loss = mse(pred, target)               # tensor scalar
    report = compute_all_metrics(pred, target)  # dict[str, Tensor]
"""

from __future__ import annotations

from typing import Dict

import torch


# --------------------------------------------------------------------------- #
#  Core metrics
# --------------------------------------------------------------------------- #


def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean Squared Error."""
    return torch.mean((pred - target) ** 2)


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean Absolute Error."""
    return torch.mean(torch.abs(pred - target))


def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Root Mean Squared Error."""
    return torch.sqrt(mse(pred, target))


def mape(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean Absolute Percentage Error (×100).

    An *eps* term is added to the denominator to avoid division-by-zero when
    ``target`` contains exact zeros.
    """
    return torch.mean(torch.abs((target - pred) / (torch.abs(target) + eps))) * 100.0


def smape(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Symmetric Mean Absolute Percentage Error (×100).

    .. math::

        \\text{sMAPE} = \\frac{100}{n} \\sum
        \\frac{|y - \\hat{y}|}{(|y| + |\\hat{y}|) / 2 + \\epsilon}
    """
    numerator = torch.abs(target - pred)
    denominator = (torch.abs(target) + torch.abs(pred)) / 2.0 + eps
    return torch.mean(numerator / denominator) * 100.0


def mase(
    pred: torch.Tensor,
    target: torch.Tensor,
    insample: torch.Tensor,
    freq: int = 1,
) -> torch.Tensor:
    """Mean Absolute Scaled Error.

    ``insample`` is the training portion of the series used to compute the
    naive-forecast scaling factor.  ``freq`` is the seasonal period (1 for
    non-seasonal data).

    Parameters
    ----------
    pred : Tensor
        Predictions, any shape compatible with *target*.
    target : Tensor
        Ground-truth values with the same shape as *pred*.
    insample : Tensor
        Historical values **before** the forecast window.  Shape
        ``(..., T_hist, *)`` where ``T_hist > freq``.
    freq : int
        Seasonal period for the naïve forecast denominator.
    """
    naive_errors = torch.abs(insample[..., freq:, :] - insample[..., :-freq, :])
    scale = torch.mean(naive_errors) + 1e-8  # avoid /0
    return torch.mean(torch.abs(pred - target)) / scale


def r2_score(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
) -> torch.Tensor:
    """Coefficient of determination (R²).

    Accepts NumPy arrays or PyTorch tensors.  NumPy inputs are converted to
    tensors internally so the function can serve as a drop-in replacement for
    ``sklearn.metrics.r2_score``.

    Parameters follow the sklearn convention: *y_true* first, *y_pred* second.

    .. math::

        R^2 = 1 - \\frac{\\sum (y - \\hat{y})^2}{\\sum (y - \\bar{y})^2}
    """
    import numpy as np

    if isinstance(y_pred, np.ndarray):
        y_pred = torch.from_numpy(y_pred.astype(np.float32))
    if isinstance(y_true, np.ndarray):
        y_true = torch.from_numpy(y_true.astype(np.float32))
    y_pred = y_pred.float().reshape(-1)
    y_true = y_true.float().reshape(-1)
    ss_res = torch.sum((y_true - y_pred) ** 2)
    ss_tot = torch.sum((y_true - y_true.mean()) ** 2) + 1e-8
    return 1.0 - ss_res / ss_tot


# --------------------------------------------------------------------------- #
#  Convenience
# --------------------------------------------------------------------------- #


def compute_all_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute MSE, MAE, RMSE, MAPE and sMAPE in a single pass.

    MASE is excluded because it requires additional *insample* data.
    """
    return {
        "mse": mse(pred, target),
        "mae": mae(pred, target),
        "rmse": rmse(pred, target),
        "mape": mape(pred, target),
        "smape": smape(pred, target),
    }
