"""Zero-shot TimesFM pretrained model wrapper.

Wraps Google Research's official TimesFM inference code (pip package
``timesfm``; TimesFM 3.0 lives in its ``timesfm3`` module) in the unified API.
Inherits all zero-shot boilerplate (no-op ``fit``, scaler round-trip, etc.)
from ``PretrainedZeroShotModel``; only the forecaster loading and the
inference call are specific to this class.

TimesFM (Das et al., ICML 2024, https://arxiv.org/abs/2310.10688) is a
decoder-only foundation model pretrained on a large corpus of real and
synthetic series. Version 3.0 (2026) adds attention across the variates of a
multivariate series.

Checkpoints
-----------
    google/timesfm-3.0-pytorch       ~0.3 B params, multivariate (default);
                                     TimesFM Non-Commercial License v1.0
    google/timesfm-2.5-200m-pytorch  ~200 M params, univariate; Apache-2.0
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from ...interfaces.pretrained import PretrainedZeroShotModel
from .config import TimesFMConfig

#: Patch lengths of TimesFM 2.5: the compiled context is a multiple of the input
#: patch and the compiled horizon a multiple of the output patch.
_TIMESFM25_INPUT_PATCH = 32
_TIMESFM25_OUTPUT_PATCH = 128
#: Longest horizon of TimesFM 2.5's continuous quantile head.
_TIMESFM25_QUANTILE_HORIZON = 1024


class TimesFM(PretrainedZeroShotModel):
    """Official pretrained TimesFM, evaluated zero-shot.

    This class is not a re-implementation of TimesFM: all computation is
    delegated to the official forecaster, created on the first ``predict()``
    (when the weights are downloaded from HuggingFace).

    TimesFM 3.0 runs through ``TimesFM3Evaluator``, the official class for
    zero-shot benchmark evaluation, with its defaults (symmetric averaging,
    sorted quantiles, non-negative forecasts for non-negative contexts, no
    extra normalisation). With ``multivariate=True`` the ``C`` channels of each
    window are one multivariate series ``(C, L)``; otherwise every channel is an
    independent series. TimesFM 2.5 is univariate and runs through its
    ``forecast`` API with the continuous quantile head when the horizon allows.

    The point forecast is the median quantile;
    ``predict(ForecastInput(..., return_quantiles=True))`` also returns the
    quantile forecasts (levels 0.1 to 0.9).

    Args:
        config: ``TimesFMConfig`` or a plain dict (unknown keys are ignored).
    """

    supports_quantiles = True

    def __init__(self, config: Dict[str, Any] | TimesFMConfig) -> None:
        """Store the configuration; the forecaster and its weights load on the first ``predict()``.

        Args:
            config: A :class:`TimesFMConfig` or a dict of its fields (unknown keys are dropped).
        """
        if isinstance(config, dict):
            valid = {f.name for f in dataclasses.fields(TimesFMConfig)}
            config = TimesFMConfig(**{k: v for k, v in config.items() if k in valid})

        super().__init__(config.to_dict())
        self.config_obj = config
        self.pred_len = config.pred_len
        self.seq_len = config.seq_len
        self.enc_in = config.enc_in
        self.c_out = config.c_out
        self._model_id = config.model_id
        self._multivariate = config.multivariate and not config.is_timesfm25
        self._predict_batch_size = config.predict_batch_size

        # Stored outside nn.Module tracking to prevent unwanted device moves.
        object.__setattr__(self, "_forecaster", None)
        object.__setattr__(self, "_forecaster_device", None)
        object.__setattr__(self, "_compiled_for", None)

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        return [
            ("model_id", self._model_id),
            ("pred_len", self.pred_len),
            ("enc_in", self.enc_in),
            ("multivariate", self._multivariate),
        ]

    # ------------------------------------------------------------------
    # Pretrained inference hooks (called by PretrainedZeroShotModel.predict)
    # ------------------------------------------------------------------

    def _run_pretrained_predict(self, x_orig: np.ndarray, device: str) -> np.ndarray:
        """Run TimesFM on original-scale values (median forecast).

        Args:
            x_orig: ``(B, L, C)`` float32 array in original value range.
            device: Target device string.

        Returns:
            ``(B, pred_len, C)`` float32 array in original value range.
        """
        quantiles, levels = self._run_pretrained_quantiles(x_orig, device)
        return quantiles[:, levels.index(0.5)]

    def _run_pretrained_quantiles(self, x_orig: np.ndarray, device: str) -> Tuple[np.ndarray, list]:
        """Run TimesFM and keep every quantile.

        Args:
            x_orig: ``(B, L, C)`` float32 array in original value range.
            device: Target device string.

        Returns:
            ``(quantiles, levels)``: ``(B, Q, pred_len, C)`` float32 array in
            original value range (Q = 9) and the quantile levels (0.1 to 0.9).
        """
        if self.config_obj.is_timesfm25:
            return self._quantiles_timesfm25(x_orig, device)
        return self._quantiles_timesfm3(x_orig, device)

    # ------------------------------------------------------------------
    # TimesFM 3.0
    # ------------------------------------------------------------------

    def _quantiles_timesfm3(self, x_orig: np.ndarray, device: str) -> Tuple[np.ndarray, list]:
        """Quantile forecasts of TimesFM 3.0 (see :meth:`_run_pretrained_quantiles`)."""
        B, L, C = x_orig.shape
        self._ensure_timesfm3(device)
        # One context (C, L) per window; univariate mode splits it per channel.
        contexts = [np.ascontiguousarray(x_orig[b].T, dtype=np.float32) for b in range(B)]
        with torch.no_grad():
            outputs = list(self._forecaster.predict_batch(
                contexts,
                horizon=self.pred_len,
                return_quantiles=True,
                univariate=not self._multivariate,
            ))
        # Each output holds quantiles (C, pred_len, Q): stack and reorder.
        q = np.stack([np.asarray(o.quantiles).reshape(C, self.pred_len, -1) for o in outputs])
        q = q.transpose(0, 3, 2, 1)  # (B, Q, pred_len, C)
        levels = [round(float(level), 6) for level in self._forecaster.config.quantiles]
        return q.astype(np.float32), levels

    def _ensure_timesfm3(self, device: str) -> None:
        """Create the TimesFM 3.0 forecaster lazily on the first call (or on a new device)."""
        if self._forecaster is not None and self._forecaster_device == device:
            return
        try:
            from timesfm3.torch import ModelConfig, TimesFM3Evaluator  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "TimesFM 3.0 needs Google's timesfm package from GitHub (the PyPI release "
                "does not include it): pip install \"timesfm[torch] @ "
                "git+https://github.com/google-research/timesfm\""
            ) from exc
        forecaster = TimesFM3Evaluator(ModelConfig(
            checkpoint_path=self._model_id,
            per_core_batch_size=self._predict_batch_size,
            device=device,
        ))
        object.__setattr__(self, "_forecaster", forecaster)
        object.__setattr__(self, "_forecaster_device", device)

    # ------------------------------------------------------------------
    # TimesFM 2.5
    # ------------------------------------------------------------------

    def _quantiles_timesfm25(self, x_orig: np.ndarray, device: str) -> Tuple[np.ndarray, list]:
        """Quantile forecasts of TimesFM 2.5 (see :meth:`_run_pretrained_quantiles`).

        TimesFM 2.5 places itself on the first GPU when one is visible,
        whatever ``device`` says.
        """
        B, L, C = x_orig.shape
        self._ensure_timesfm25(device, L)
        # (B, L, C) -> B*C univariate series of length L.
        series = list(x_orig.transpose(0, 2, 1).reshape(B * C, L).astype(np.float32))
        with torch.no_grad():
            _, q = self._forecaster.forecast(horizon=self.pred_len, inputs=series)
        # q: (B*C, pred_len, 10) = the mean, then the quantiles 0.1 ... 0.9.
        q = np.asarray(q)[:, : self.pred_len, 1:]
        q = q.reshape(B, C, self.pred_len, -1).transpose(0, 3, 2, 1)  # (B, Q, pred_len, C)
        levels = [round(0.1 * (i + 1), 6) for i in range(q.shape[1])]
        return q.astype(np.float32), levels

    def _ensure_timesfm25(self, device: str, context_len: int) -> None:
        """Load TimesFM 2.5 lazily and compile its decoder for this context and horizon."""
        try:
            import timesfm  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "TimesFM 2.5 needs Google's timesfm package: pip install \"timesfm[torch]\""
            ) from exc
        if self._forecaster is None:
            # torch.compile is skipped: it is slow to warm up and not needed for inference.
            forecaster = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self._model_id, torch_compile=False)
            object.__setattr__(self, "_forecaster", forecaster)
            object.__setattr__(self, "_forecaster_device", device)
        max_context = math.ceil(context_len / _TIMESFM25_INPUT_PATCH) * _TIMESFM25_INPUT_PATCH
        max_horizon = math.ceil(self.pred_len / _TIMESFM25_OUTPUT_PATCH) * _TIMESFM25_OUTPUT_PATCH
        if self._compiled_for == (max_context, max_horizon):
            return
        # The settings of the official TimesFM 2.5 example.
        self._forecaster.compile(timesfm.ForecastConfig(
            max_context=max_context,
            max_horizon=max_horizon,
            normalize_inputs=True,
            per_core_batch_size=self._predict_batch_size,
            use_continuous_quantile_head=max_horizon <= _TIMESFM25_QUANTILE_HORIZON,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        ))
        object.__setattr__(self, "_compiled_for", (max_context, max_horizon))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def pretrained_param_count(self) -> int:
        """Number of parameters of the loaded checkpoint (for the efficiency table)."""
        if self._forecaster is None:
            return 0
        model = self._forecaster.model
        return int(sum(p.numel() for p in model.parameters()))
