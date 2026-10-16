"""Zero-shot Chronos-2 pretrained model wrapper.

Wraps Amazon's official ``Chronos2Pipeline`` (pip package
``chronos-forecasting`` >= 2.0) in the unified benchmark API.  Inherits all
zero-shot boilerplate (no-op ``fit``, scaler round-trip, etc.) from
``PretrainedZeroShotModel``; only the pipeline loading and the inference call
are specific to this class.

Chronos-2 (Ansari et al., 2025, https://arxiv.org/abs/2510.15821) is the
successor of Chronos and Chronos-Bolt: a 120 M-parameter encoder-only model
with group attention that forecasts univariate and multivariate series (and
covariates) zero-shot.  Weights: ``amazon/chronos-2`` on HuggingFace.

Chronos-2 is meant to be used as a pretrained foundation model, so the
library only offers it with its official weights (no from-scratch training).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from ...interfaces.pretrained import PretrainedZeroShotModel
from .config import Chronos2Config


class Chronos2(PretrainedZeroShotModel):
    """Official pretrained Chronos-2, evaluated zero-shot.

    With ``multivariate=True`` the ``C`` channels of each input window are
    passed as one multivariate series of shape ``(C, L)``, so Chronos-2's
    group attention shares information across them.  With
    ``multivariate=False`` each channel is an independent univariate series.
    The point forecast is the median quantile;
    ``predict(ForecastInput(..., return_quantiles=True))`` also returns every
    quantile forecast of the pipeline.

    In benchmark results this model is tagged
    ``pretrained_weights=config.model_id``.

    Args:
        config: ``Chronos2Config`` or a plain dict (unknown keys
            are ignored).
    """

    supports_quantiles = True

    def __init__(self, config: Dict[str, Any] | Chronos2Config) -> None:
        """Store the configuration; the pipeline and its weights load on the first ``predict()``.

        Args:
            config: A :class:`Chronos2Config` or a dict of its fields (unknown keys are dropped).
        """
        if isinstance(config, dict):
            valid = {f.name for f in dataclasses.fields(Chronos2Config)}
            config = Chronos2Config(**{k: v for k, v in config.items() if k in valid})
        super().__init__(config.to_dict())
        self.config_obj = config
        self.pred_len = config.pred_len
        self.seq_len = config.seq_len
        self.enc_in = config.enc_in
        self.c_out = config.c_out
        self._model_id = config.model_id
        self._torch_dtype_str = config.torch_dtype
        self._multivariate = config.multivariate
        self._predict_batch_size = config.predict_batch_size
        # Stored outside nn.Module tracking to prevent unwanted device moves.
        object.__setattr__(self, "_pipeline", None)
        object.__setattr__(self, "_pipeline_device", None)

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        return [
            ("model_id", self._model_id),
            ("pred_len", self.pred_len),
            ("enc_in", self.enc_in),
            ("multivariate", self._multivariate),
            ("dtype", self._torch_dtype_str),
        ]

    # ------------------------------------------------------------------
    # Pretrained inference hook (called by PretrainedZeroShotModel.predict)
    # ------------------------------------------------------------------

    def _run_pretrained_predict(self, x_orig: np.ndarray, device: str) -> np.ndarray:
        """Run Chronos2Pipeline on original-scale values (median forecast).

        Args:
            x_orig: ``(B, L, C)`` float32 array in original value range.
            device: Target device string.

        Returns:
            ``(B, pred_len, C)`` float32 array in original value range.
        """
        quantiles, _ = self._run_pretrained_quantiles(x_orig, device)
        return quantiles[:, self._median_quantile_index()]

    def _run_pretrained_quantiles(self, x_orig: np.ndarray, device: str) -> Tuple[np.ndarray, list]:
        """Run Chronos2Pipeline and keep every quantile.

        Args:
            x_orig: ``(B, L, C)`` float32 array in original value range.
            device: Target device string.

        Returns:
            ``(quantiles, levels)``: ``(B, Q, pred_len, C)`` float32 array in
            original value range and the pipeline's quantile levels.
        """
        B, L, C = x_orig.shape
        self._ensure_pipeline(device)
        if self._multivariate:
            # (B, L, C) -> (B, C, L): one multivariate task per window.
            inputs = torch.tensor(x_orig.transpose(0, 2, 1), dtype=torch.float32)
        else:
            # (B, L, C) -> (B*C, 1, L): one univariate task per channel.
            inputs = torch.tensor(
                x_orig.transpose(0, 2, 1).reshape(B * C, 1, L), dtype=torch.float32
            )
        # The pipeline's batch size counts individual series; a multivariate
        # task must fit in one batch.
        batch_size = max(self._predict_batch_size, C)
        with torch.no_grad():
            # List of (n_variates, n_quantiles, pred_len) tensors, one per task.
            forecasts = self._pipeline.predict(
                inputs,
                prediction_length=self.pred_len,
                batch_size=batch_size,
                limit_prediction_length=False,
            )
        q = torch.stack([f for f in forecasts]).cpu().numpy()
        # multivariate: (B, C, Q, pred_len); univariate: (B*C, 1, Q, pred_len).
        q = q.reshape(B, C, q.shape[-2], self.pred_len).transpose(0, 2, 3, 1)  # (B, Q, pred_len, C)
        levels = [round(float(level), 6) for level in self._pipeline.quantiles]
        return q.astype(np.float32), levels

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _ensure_pipeline(self, device: str) -> None:
        """Load the Chronos2Pipeline lazily on the first call."""
        if self._pipeline is not None and self._pipeline_device == device:
            return
        try:
            from chronos import Chronos2Pipeline  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "chronos-forecasting>=2.0 is required for Chronos2. "
                "Install it with: pip install 'chronos-forecasting>=2.0'"
            ) from exc
        dtype_map = {"float32": torch.float32, "float16": torch.float16,
                     "bfloat16": torch.bfloat16}
        pipeline = Chronos2Pipeline.from_pretrained(
            self._model_id,
            device_map=device,
            dtype=dtype_map.get(self._torch_dtype_str, torch.float32),
        )
        object.__setattr__(self, "_pipeline", pipeline)
        object.__setattr__(self, "_pipeline_device", device)

    def _median_quantile_index(self) -> int:
        """Index of the 0.5 quantile in the pipeline's output."""
        quantiles = [round(float(q), 6) for q in self._pipeline.quantiles]
        if 0.5 not in quantiles:
            raise ValueError(f"Chronos-2 quantiles do not include 0.5: {quantiles}")
        return quantiles.index(0.5)

    def pretrained_param_count(self) -> int:
        """Number of parameters in the loaded pipeline (for the efficiency table)."""
        if self._pipeline is None:
            return 0
        return int(sum(p.numel() for p in self._pipeline.model.parameters()))
