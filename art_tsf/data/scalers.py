"""Reversible channel-wise scalers for time-series data.

Each scaler exposes the same three-method API:

* ``fit(data)`` — compute statistics from the training set.
* ``transform(data)`` — scale data using the fitted statistics.
* ``inverse_transform(data)`` — undo the scaling (e.g. on model predictions).

Scalers work transparently with both **NumPy arrays** and **PyTorch tensors**.
Statistics are stored as :class:`torch.Tensor`, so ``inverse_transform`` can
run directly on GPU tensors without a CPU round-trip.

Typical usage::

    from .scalers import StandardScaler

    scaler = StandardScaler()
    scaler.fit(train_array)             # np.ndarray or torch.Tensor
    X_scaled = scaler.transform(train_array)
    preds_original = scaler.inverse_transform(preds_tensor)  # GPU OK
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch


Arraylike = Union[np.ndarray, torch.Tensor]


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #

def _to_tensor(data: Arraylike) -> torch.Tensor:
    """Convert *data* to a :class:`torch.Tensor` (float32)."""
    if isinstance(data, torch.Tensor):
        return data.float()
    return torch.from_numpy(np.asarray(data, dtype=np.float32))


def _match_output(result: torch.Tensor, reference: Arraylike) -> Arraylike:
    """Return *result* in the same type as *reference*."""
    if isinstance(reference, torch.Tensor):
        return result
    # np.ndarray, pandas DataFrame/Series, or any other array-like → ndarray
    return result.detach().cpu().numpy()


# --------------------------------------------------------------------------- #
#  Base class
# --------------------------------------------------------------------------- #

class _BaseScaler:
    """Abstract scaler with common ``to`` / ``state_dict`` helpers."""

    _fitted: bool = False

    # -- public helpers ---------------------------------------------------

    def fit_transform(self, data: Arraylike) -> Arraylike:
        """Convenience method: ``fit`` then ``transform`` in one call."""
        self.fit(data)
        return self.transform(data)

    def to(self, device: Union[str, torch.device]) -> "_BaseScaler":
        """Move internal statistics to *device* (e.g. ``'cuda'``)."""
        for attr in self._stat_names():
            val = getattr(self, attr, None)
            if isinstance(val, torch.Tensor):
                setattr(self, attr, val.to(device))
        return self

    def state_dict(self) -> dict:
        """Serialise statistics to a plain dict of tensors."""
        return {k: getattr(self, k) for k in self._stat_names() if hasattr(self, k)}

    def load_state_dict(self, state: dict) -> None:
        """Restore statistics from a dict produced by :meth:`state_dict`."""
        for k, v in state.items():
            setattr(self, k, v)
        self._fitted = True

    # -- private ----------------------------------------------------------

    def _stat_names(self) -> list[str]:
        """Return the names of the fitted statistic attributes (implemented by subclasses)."""
        raise NotImplementedError

    def _ensure_fitted(self) -> None:
        """Raise if :meth:`fit` has not been called.

        Raises:
            RuntimeError: If the scaler is not fitted.
        """
        if not self._fitted:
            raise RuntimeError(
                f"{self.__class__.__name__} has not been fitted yet. "
                "Call .fit(data) first."
            )

    @staticmethod
    def _reduce(data: torch.Tensor, dim: int) -> tuple[int, ...]:
        """Return all dims *except* ``dim`` to reduce over."""
        return tuple(i for i in range(data.ndim) if i != dim)


# --------------------------------------------------------------------------- #
#  StandardScaler
# --------------------------------------------------------------------------- #

class StandardScaler(_BaseScaler):
    """Per-channel zero-mean, unit-variance scaling.

    Args:
        dim (int): The *feature* (channel) dimension that should **not** be reduced.
            Statistics are computed over all other dims.  Default ``-1`` means the
            last axis is treated as channels.
        eps (float): Added to std to prevent division by zero for constant features.
    """

    def __init__(self, dim: int = -1, eps: float = 1e-8) -> None:
        """Store the settings; see the class docstring for the arguments."""
        self.dim = dim
        self.eps = eps
        self.mean_: Optional[torch.Tensor] = None
        self.std_: Optional[torch.Tensor] = None

    def _stat_names(self) -> list[str]:
        """Return the fitted statistics: ``mean_`` and ``std_``."""
        return ["mean_", "std_"]

    def fit(self, data: Arraylike) -> "StandardScaler":
        """Compute the mean and standard deviation over every axis except ``dim``.

        Args:
            data: Array or tensor to fit on.

        Returns:
            The scaler itself.
        """
        t = _to_tensor(data)
        rdims = self._reduce(t, self.dim)
        self.mean_ = t.mean(dim=rdims, keepdim=True)
        self.std_ = t.std(dim=rdims, keepdim=True) + self.eps
        self._fitted = True
        return self

    def transform(self, data: Arraylike) -> Arraylike:
        """Standardise ``data`` with the fitted statistics.

        Args:
            data: Array or tensor with the fitted layout.

        Returns:
            ``(data - mean_) / std_``, of the same type as ``data``.
        """
        self._ensure_fitted()
        t = _to_tensor(data)
        result = (t - self.mean_.to(t.device)) / self.std_.to(t.device)
        return _match_output(result, data)

    def inverse_transform(self, data: Arraylike) -> Arraylike:
        """Undo :meth:`transform`.

        Args:
            data: Standardised array or tensor.

        Returns:
            ``data * std_ + mean_``, of the same type as ``data``.
        """
        self._ensure_fitted()
        t = _to_tensor(data)
        result = t * self.std_.to(t.device) + self.mean_.to(t.device)
        return _match_output(result, data)


# --------------------------------------------------------------------------- #
#  MinMaxScaler
# --------------------------------------------------------------------------- #

class MinMaxScaler(_BaseScaler):
    """Per-channel min-max scaling to ``[feature_range[0], feature_range[1]]``.

    Args:
        feature_range (tuple[float, float]): Target range.
        dim (int): Channel dimension (not reduced).
        eps (float): Stability term for constant features.
    """

    def __init__(
        self,
        feature_range: tuple[float, float] = (0.0, 1.0),
        dim: int = -1,
        eps: float = 1e-8,
    ) -> None:
        """Store the settings; see the class docstring for the arguments."""
        self.feature_range = feature_range
        self.dim = dim
        self.eps = eps
        self.min_: Optional[torch.Tensor] = None
        self.max_: Optional[torch.Tensor] = None

    def _stat_names(self) -> list[str]:
        """Return the fitted statistics: ``min_`` and ``max_``."""
        return ["min_", "max_"]

    def fit(self, data: Arraylike) -> "MinMaxScaler":
        """Compute the minimum and maximum over every axis except ``dim``.

        Args:
            data: Array or tensor to fit on.

        Returns:
            The scaler itself.
        """
        t = _to_tensor(data)
        rdims = self._reduce(t, self.dim)
        self.min_ = t.amin(dim=rdims, keepdim=True)
        self.max_ = t.amax(dim=rdims, keepdim=True)
        self._fitted = True
        return self

    def transform(self, data: Arraylike) -> Arraylike:
        """Rescale ``data`` linearly into ``feature_range``.

        Args:
            data: Array or tensor with the fitted layout.

        Returns:
            The rescaled data, of the same type as ``data``.
        """
        self._ensure_fitted()
        t = _to_tensor(data)
        d_min = self.min_.to(t.device)
        d_max = self.max_.to(t.device)
        scale = (d_max - d_min) + self.eps
        lo, hi = self.feature_range
        result = (t - d_min) / scale * (hi - lo) + lo
        return _match_output(result, data)

    def inverse_transform(self, data: Arraylike) -> Arraylike:
        """Undo :meth:`transform`.

        Args:
            data: Rescaled array or tensor.

        Returns:
            The data in its original range, of the same type as ``data``.
        """
        self._ensure_fitted()
        t = _to_tensor(data)
        d_min = self.min_.to(t.device)
        d_max = self.max_.to(t.device)
        scale = (d_max - d_min) + self.eps
        lo, hi = self.feature_range
        result = (t - lo) / (hi - lo) * scale + d_min
        return _match_output(result, data)


# --------------------------------------------------------------------------- #
#  RobustScaler
# --------------------------------------------------------------------------- #

class RobustScaler(_BaseScaler):
    """Per-channel scaling using median and IQR, robust to outliers.

    Args:
        dim (int): Channel dimension (not reduced).
        eps (float): Stability term.
    """

    def __init__(self, dim: int = -1, eps: float = 1e-8) -> None:
        """Store the settings; see the class docstring for the arguments."""
        self.dim = dim
        self.eps = eps
        self.median_: Optional[torch.Tensor] = None
        self.iqr_: Optional[torch.Tensor] = None

    def _stat_names(self) -> list[str]:
        """Return the fitted statistics: ``median_`` and ``iqr_``."""
        return ["median_", "iqr_"]

    def fit(self, data: Arraylike) -> "RobustScaler":
        """Compute the median and the interquartile range for each index of ``dim``.

        Args:
            data: Array or tensor to fit on.

        Returns:
            The scaler itself.
        """
        t = _to_tensor(data)
        # Flatten all dims except channel dim into one, then compute quantiles
        dim = self.dim if self.dim >= 0 else t.ndim + self.dim
        perm = [dim] + [i for i in range(t.ndim) if i != dim]
        flat = t.permute(*perm).reshape(t.shape[dim], -1)  # (C, -1)
        q25 = flat.quantile(0.25, dim=1)
        q50 = flat.quantile(0.50, dim=1)
        q75 = flat.quantile(0.75, dim=1)

        # Reshape to broadcastable form
        shape = [1] * t.ndim
        shape[dim] = -1
        self.median_ = q50.reshape(shape)
        self.iqr_ = (q75 - q25).reshape(shape) + self.eps
        self._fitted = True
        return self

    def transform(self, data: Arraylike) -> Arraylike:
        """Centre on the median and divide by the interquartile range.

        Args:
            data: Array or tensor with the fitted layout.

        Returns:
            ``(data - median_) / iqr_``, of the same type as ``data``.
        """
        self._ensure_fitted()
        t = _to_tensor(data)
        result = (t - self.median_.to(t.device)) / self.iqr_.to(t.device)
        return _match_output(result, data)

    def inverse_transform(self, data: Arraylike) -> Arraylike:
        """Undo :meth:`transform`.

        Args:
            data: Scaled array or tensor.

        Returns:
            ``data * iqr_ + median_``, of the same type as ``data``.
        """
        self._ensure_fitted()
        t = _to_tensor(data)
        result = t * self.iqr_.to(t.device) + self.median_.to(t.device)
        return _match_output(result, data)
