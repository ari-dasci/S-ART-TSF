"""Base class for zero-shot pretrained foundation models.

Provides the shared boilerplate for models that:
- Load pre-trained weights from an external source (e.g. HuggingFace).
- Are evaluated zero-shot: ``fit()`` is a no-op.
- Follow the sklearn-style benchmark API: ``create_model → fit → predict``.
- Operate on original-scale values internally (they have their own normalisation)
  while the benchmark engine works in StandardScaler-normalised space.

Subclasses must implement exactly one method:

    def _run_pretrained_predict(
        self, x_orig: np.ndarray, device: str
    ) -> np.ndarray:
        ...

The base class handles the scaler round-trip, ``ForecastInput`` unpacking,
and ``ForecastOutput`` construction.  No-op stubs for ``fit``,
``train_step``, and ``eval_step`` are provided so that the benchmark engine
can treat every model identically without special-casing.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import torch
import torch.nn as nn

from .base_model import BaseTransformerModel
from .forecasting import ForecastInput, ForecastOutput


class PretrainedZeroShotModel(BaseTransformerModel):
    """Shared base for zero-shot pretrained foundation models.

    Inheriting from this class instead of ``BaseTransformerModel`` directly
    gives you:

    * A no-op ``fit()`` that appends ``float("nan")`` to ``history_`` so
      the engine's convergence-curve logging is satisfied.
    * No-op ``train_step`` / ``eval_step`` (both return ``nan``).
    * A ``predict()`` implementation that handles the StandardScaler
      round-trip and delegates to ``_run_pretrained_predict()``.
    * A ``_is_pretrained_zeroshot = True`` class-level sentinel that the
      benchmark engine reads to inject ``_benchmark_scaler``.

    Subclasses implement only ``_run_pretrained_predict()`` and whatever
    lazy weight-loading they need.
    """

    #: Sentinel read by the benchmark engine to inject the dataset scaler.
    _is_pretrained_zeroshot: bool = True

    #: Whether :meth:`_run_pretrained_quantiles` is implemented, i.e. whether
    #: ``predict`` can return quantile forecasts (``return_quantiles=True``).
    supports_quantiles: bool = False

    def __init__(self, config: Dict[str, Any]) -> None:
        """Store the config and register a frozen dummy parameter.

        Args:
            config: The model's configuration as a dict.
        """
        super().__init__(config)
        # Dummy parameter so nn.Module.parameters() is not empty.
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def pretrained_param_count(self) -> int:
        """Number of parameters of the loaded checkpoint (0 before the first ``predict()``).

        Subclasses that load their weights lazily override it; the benchmark
        records this count instead of the placeholder's.

        Returns:
            The parameter count, or 0 while the checkpoint is not loaded.
        """
        return 0

    def _repr_parameters_line(self) -> str:
        """The *Parameters* line of ``repr``: the checkpoint's size, not the placeholder's.

        Before the first ``predict()`` only a one-element placeholder exists, so
        counting module parameters would report "1"; the line says instead that
        the checkpoint is loaded on first use.

        Returns:
            The line, indented as the other ``__repr__`` lines.
        """
        n = self.pretrained_param_count()
        if n > 0:
            return f"  Parameters:   {self._format_number(n)} pretrained (frozen, zero-shot)"
        return "  Parameters:   pretrained checkpoint, loaded on the first predict()"

    # ------------------------------------------------------------------
    # Abstract method stubs required by BaseTransformerModel ABC
    # ------------------------------------------------------------------

    def _validate_config(self) -> None:
        """Validation delegated to the concrete config's __post_init__."""

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Not used: inference goes through :meth:`predict`.

        Pretrained foundation models bypass the standard
        ``BaseTransformerModel.predict() -> forward()`` chain. Calling
        ``forward()`` directly is an error.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not use forward(). "
            "Call predict() with a ForecastInput instead."
        )

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """No-op — zero-shot model requires no gradient updates."""
        return float("nan")

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """No-op — evaluation is performed by the engine via predict()."""
        return float("nan"), {}

    # ------------------------------------------------------------------
    # Zero-shot fit
    # ------------------------------------------------------------------

    def fit(
        self,
        train_data: Any = None,
        val_data: Any = None,
        *,
        training: Any = None,
        optimizer: torch.optim.Optimizer | None = None,
        loss_fn: nn.Module | None = None,
    ) -> "PretrainedZeroShotModel":
        """No-op training pass.

        Appends ``nan`` to ``history_["train_loss"]`` (and optionally
        ``"val_loss"``) so the benchmark engine's per-epoch convergence
        logging sees a well-formed history without any actual gradient
        updates.
        """
        self.history_["train_loss"].append(float("nan"))
        if val_data is not None:
            self.history_["val_loss"].append(float("nan"))
        return self

    # ------------------------------------------------------------------
    # Unified predict — scaler round-trip + delegation
    # ------------------------------------------------------------------

    def predict(
        self,
        batch: ForecastInput | Mapping[str, Any],
        device: str | torch.device = "cpu",
    ) -> ForecastOutput:
        """Run zero-shot inference with automatic scaler round-trip.

        The benchmark engine feeds inputs in StandardScaler-normalised space
        and inverse-transforms model predictions after this call.  Pretrained
        models were trained on original-value data distributions, so:

        1. Inverse-scale ``x`` → ``x_orig`` (original values).
        2. Call ``_run_pretrained_predict(x_orig, device)`` → ``pred_orig``.
        3. Forward-scale ``pred_orig`` → scaled space for the engine.

        If ``_benchmark_scaler`` has not been injected (e.g. during unit
        tests), steps 1 and 3 are skipped and the model operates on whatever
        values it receives.

        Args:
            batch: ``ForecastInput`` or a mapping with at least an ``x`` key.
            device: Target computation device (e.g. ``"cuda"`` or ``"cpu"``).

        With ``return_quantiles=True`` and a model that supports it, the
        point forecast is the median and ``quantiles`` holds every quantile
        forecast, ``(B, Q, pred_len, C)``, with the levels in
        ``metadata["quantile_levels"]``.

        Returns:
            ``ForecastOutput`` with ``prediction`` shape ``(B, pred_len, C)``
            in the engine's scaled space.
        """
        inputs = ForecastInput.from_value(batch)
        x_scaled = inputs.x  # (B, L, C)
        B, L, C = x_scaled.shape
        device_str = str(device)

        scaler = getattr(self, "_benchmark_scaler", None)
        x_np = x_scaled.detach().cpu().numpy()

        # Step 1: inverse-scale → original values
        if scaler is not None:
            x_orig = scaler.inverse_transform(x_np.reshape(-1, C)).reshape(B, L, C)
        else:
            x_orig = x_np

        # Step 2: pretrained inference (original scale in, original scale out)
        quantiles_orig, levels = None, None
        if inputs.return_quantiles and self.supports_quantiles:
            quantiles_orig, levels = self._run_pretrained_quantiles(x_orig, device_str)  # (B, Q, pred_len, C)
            if 0.5 not in levels:
                raise ValueError(f"{type(self).__name__} quantile levels do not include 0.5: {levels}")
            pred_orig = quantiles_orig[:, levels.index(0.5)]
        else:
            pred_orig = self._run_pretrained_predict(x_orig, device_str)  # (B, pred_len, C)

        # Step 3: forward-scale → engine's normalised space (an affine map per
        # channel, so quantiles stay quantiles)
        def to_engine(a: np.ndarray) -> np.ndarray:
            """Scale ``a`` (any leading shape, channels last) with the injected scaler."""
            return scaler.transform(a.reshape(-1, C)).reshape(a.shape) if scaler is not None else a

        out = ForecastOutput(prediction=torch.tensor(to_engine(pred_orig), dtype=torch.float32))
        if quantiles_orig is not None:
            out.quantiles = torch.tensor(to_engine(quantiles_orig), dtype=torch.float32)
            out.metadata["quantile_levels"] = list(levels)
        return out

    # ------------------------------------------------------------------
    # Abstract inference hook
    # ------------------------------------------------------------------

    @abstractmethod
    def _run_pretrained_predict(
        self,
        x_orig: np.ndarray,
        device: str,
    ) -> np.ndarray:
        """Run the actual pretrained model inference in original-value space.

        Args:
            x_orig: Context window in the ORIGINAL (unscaled) value range,
                    shape ``(B, L, C)``, dtype float32.
            device: Device string (e.g. ``"cuda"`` or ``"cpu"``).

        Returns:
            Point-forecast array, shape ``(B, pred_len, C)``, dtype float32,
            in the ORIGINAL value range.
        """
        raise NotImplementedError

    def _run_pretrained_quantiles(self, x_orig: np.ndarray, device: str) -> Tuple[np.ndarray, list]:
        """Quantile forecasts in original-value space (models with ``supports_quantiles``).

        Args:
            x_orig: Context window in the ORIGINAL value range, ``(B, L, C)``.
            device: Device string.

        Returns:
            ``(quantiles, levels)``: array ``(B, Q, pred_len, C)`` in the
            original value range and the ``Q`` quantile levels (ascending,
            including 0.5).

        Raises:
            NotImplementedError: The model only gives point forecasts.
        """
        raise NotImplementedError(f"{type(self).__name__} does not provide quantile forecasts.")
