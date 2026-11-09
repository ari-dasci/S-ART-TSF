"""Zero-shot Chronos-Bolt pretrained model wrapper.

Wraps Amazon's official ``ChronosBoltPipeline`` (pip package
``chronos-forecasting``) in the unified benchmark API.  Inherits all
zero-shot boilerplate (no-op ``fit``, scaler round-trip, etc.) from
``PretrainedZeroShotModel``; only the pipeline loading and the actual
inference call are specific to this class.

Model IDs
---------
    amazon/chronos-bolt-tiny   ~9 M params
    amazon/chronos-bolt-mini   ~21 M params
    amazon/chronos-bolt-small  ~48 M params  (default)
    amazon/chronos-bolt-base   ~205 M params
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from ...interfaces.pretrained import PretrainedZeroShotModel
from .config import ChronoBoltConfig


class ChronoBoltPretrained(PretrainedZeroShotModel):
    """Zero-shot wrapper around Amazon's official Chronos-Bolt pipeline.

    This class is NOT a re-implementation of Chronos-Bolt.  All computation
    is delegated to ``chronos.ChronosBoltPipeline``.  Weights are downloaded
    from HuggingFace on the first ``predict()`` call.

    Multi-channel inputs are handled by reshaping ``(B, L, C)`` to
    ``(B*C, L)`` (each channel as an independent univariate series) before
    passing to the pipeline.

    In benchmark results this model is tagged
    ``pretrained_weights=config.model_id`` so that leaderboard tables can
    distinguish it from from-scratch models.

    ``predict(ForecastInput(..., return_quantiles=True))`` also returns the
    pipeline's quantile forecasts (levels 0.1 to 0.9).
    """

    supports_quantiles = True

    def __init__(self, config: Dict[str, Any] | ChronoBoltConfig) -> None:
        """Store the configuration; the pipeline and its weights load on the first ``predict()``.

        Args:
            config: A :class:`ChronoBoltConfig` or a dict of its fields (unknown keys are dropped).
        """
        if isinstance(config, dict):
            valid = {f.name for f in dataclasses.fields(ChronoBoltConfig)}
            config = ChronoBoltConfig(**{k: v for k, v in config.items() if k in valid})

        super().__init__(config.to_dict())
        self.config_obj  = config
        self.pred_len    = config.pred_len
        self.seq_len     = config.seq_len
        self.enc_in      = config.enc_in
        self.c_out       = config.c_out
        self._model_id   = config.model_id
        self._torch_dtype_str = config.torch_dtype

        # Stored outside nn.Module tracking to prevent unwanted device moves.
        object.__setattr__(self, "_pipeline", None)
        object.__setattr__(self, "_pipeline_device", None)

    # ------------------------------------------------------------------
    # repr helper
    # ------------------------------------------------------------------

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        return [
            ("model_id", self._model_id),
            ("pred_len", self.pred_len),
            ("enc_in", self.enc_in),
            ("dtype", self._torch_dtype_str),
        ]

    # ------------------------------------------------------------------
    # Pretrained inference hook (called by PretrainedZeroShotModel.predict)
    # ------------------------------------------------------------------

    def _run_pretrained_predict(
        self,
        x_orig: np.ndarray,
        device: str,
    ) -> np.ndarray:
        """Run ChronosBoltPipeline on original-scale values (median forecast).

        Args:
            x_orig: ``(B, L, C)`` float32 array in original value range.
            device: Target device string.

        Returns:
            ``(B, pred_len, C)`` float32 array in original value range.
        """
        quantiles, _ = self._run_pretrained_quantiles(x_orig, device)
        return quantiles[:, self._median_quantile_index()]

    def _run_pretrained_quantiles(self, x_orig: np.ndarray, device: str) -> Tuple[np.ndarray, list]:
        """Run ChronosBoltPipeline and keep every quantile.

        Args:
            x_orig: ``(B, L, C)`` float32 array in original value range.
            device: Target device string.

        Returns:
            ``(quantiles, levels)``: ``(B, Q, pred_len, C)`` float32 array in
            original value range (Q = 9 for the official checkpoints) and the
            quantile levels.
        """
        B, L, C = x_orig.shape
        self._ensure_pipeline(device)

        # Reshape (B, L, C) → (B*C, L) — pipeline expects univariate batches.
        x_flat = torch.tensor(
            x_orig.transpose(0, 2, 1).reshape(B * C, L),
            dtype=torch.float32,
        )

        with torch.no_grad():
            # Returns (B*C, num_quantiles, pred_len); num_quantiles=9 for bolt.
            q_forecast = self._pipeline.predict(
                x_flat,
                prediction_length=self.pred_len,
                limit_prediction_length=False,
            )

        q = q_forecast.cpu().numpy()
        # (B*C, Q, pred_len) → (B, C, Q, pred_len) → (B, Q, pred_len, C).
        q = q.reshape(B, C, q.shape[1], self.pred_len).transpose(0, 2, 3, 1)
        return q.astype(np.float32), self._quantile_levels(q.shape[1])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _ensure_pipeline(self, device: str) -> None:
        """Load the ChronosBoltPipeline lazily on the first call."""
        if self._pipeline is not None and self._pipeline_device == device:
            return

        try:
            from chronos import ChronosBoltPipeline  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "chronos-forecasting is required for ChronoBoltPretrained. "
                "Install it with: pip install chronos-forecasting"
            ) from exc

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(self._torch_dtype_str, torch.float32)

        pipeline = ChronosBoltPipeline.from_pretrained(
            self._model_id,
            device_map=device,
            dtype=torch_dtype,
        )
        object.__setattr__(self, "_pipeline", pipeline)
        object.__setattr__(self, "_pipeline_device", device)

    def _quantile_levels(self, n_quantiles: int = 9) -> list:
        """Quantile levels of the pipeline's output (ascending)."""
        try:
            return [round(float(q), 6) for q in self._pipeline.quantiles]
        except Exception:
            # Official Chronos-Bolt uses [0.1, 0.2, ..., 0.9].
            return [round((i + 1) / (n_quantiles + 1), 6) for i in range(n_quantiles)]

    def _median_quantile_index(self) -> int:
        """Return the index of the 0.5 quantile in the pipeline's output."""
        levels = self._quantile_levels()
        # Official Chronos-Bolt uses [0.1, 0.2, ..., 0.9] → median is index 4.
        return levels.index(0.5) if 0.5 in levels else 4

    def pretrained_param_count(self) -> int:
        """Number of parameters in the loaded pipeline (for the efficiency table)."""
        if self._pipeline is None:
            return 0
        try:
            return sum(p.numel() for p in self._pipeline.model.parameters())
        except Exception:
            return 0
