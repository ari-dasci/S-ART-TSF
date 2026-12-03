"""Zero-shot Toto 2.0 pretrained model wrapper.

Loads the official Datadog Toto 2.0 weights from HuggingFace (e.g.
``Datadog/Toto-2.0-22m``) via the ``toto-2`` package (importable module ``toto2``)
and wraps them in the unified benchmark API. This is NOT a re-implementation —
it delegates inference to ``toto2.Toto2Model``.

Inherits all zero-shot boilerplate (no-op ``fit``, scaler round-trip,
``ForecastInput``/``ForecastOutput`` handling) from ``PretrainedZeroShotModel``;
only weight loading and the prediction call are specific to this class.

Toto 2.0 specifics (verified against DataDog/toto @ toto2):
- Input to ``Toto2Model.forecast`` is a dict of tensors shaped
  ``(batch, n_variates, time)``: ``target``, boolean ``target_mask`` and integer
  ``series_ids``.  Toto is natively **multivariate**, so all channels are
  forecast jointly (no per-channel loop).
- ``forecast(...)`` returns quantiles of shape ``(9, batch, n_variates, horizon)``
  for levels [0.1..0.9]; the point forecast is the 0.5 quantile (index 4).
- Requires Python >=3.12 and the optional ``toto-2`` package
  (``pip install toto-models``; NOT ``toto-ts``, which is Toto 1.0). The whole
  library runs on Python 3.12, so one 3.12 environment serves every model. The
  import is lazy so the rest of the library works without it.
- The context is read in patches (32 steps): a context whose length is not a
  multiple of the patch is left-padded with unobserved positions.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Dict

import numpy as np
import torch

from ...interfaces.pretrained import PretrainedZeroShotModel
from .config import Toto2Config

# Quantile levels emitted by Toto 2.0's forecast head, in order.
_QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
_MEDIAN_INDEX = _QUANTILE_LEVELS.index(0.5)  # 4

# Set by Lightning on import; see Toto2._ensure_model.
_NVML_CHECK_VAR = "PYTORCH_NVML_BASED_CUDA_CHECK"


def _restore_env(name: str, value: str | None) -> None:
    """Put environment variable ``name`` back to ``value`` (``None``: unset)."""
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


class Toto2(PretrainedZeroShotModel):
    """Zero-shot wrapper around the official Toto 2.0 pretrained weights.

    In benchmark results this model is tagged
    ``pretrained_weights=<model_id>`` so leaderboard tables can distinguish it
    from from-scratch models.
    """

    def __init__(self, config: Dict[str, Any] | Toto2Config) -> None:
        """Store the configuration; the Toto 2.0 model and its weights load on the first ``predict()``.

        Args:
            config: A :class:`Toto2Config` or a dict of its fields (unknown keys are dropped).
        """
        if isinstance(config, dict):
            valid = {f.name for f in dataclasses.fields(Toto2Config)}
            config = Toto2Config(**{k: v for k, v in config.items() if k in valid})

        super().__init__(config.to_dict())
        self.config_obj = config
        self.pred_len = config.pred_len
        self.seq_len = config.seq_len
        self.enc_in = config.enc_in
        self.c_out = config.c_out
        self.model_id = config.model_id  # read by engine → RunResult.pretrained_weights
        self._model_id = config.model_id
        self._decode_block_size = config.decode_block_size
        self._toto: Any = None  # lazily loaded Toto2Model

    def _ensure_model(self, device: str) -> None:
        """Lazily download + load the pretrained Toto 2.0 weights onto ``device``."""
        if self._toto is not None:
            return
        # toto2 imports Lightning (through gluonts.torch), which sets
        # PYTORCH_NVML_BASED_CUDA_CHECK=1 for the whole process. torch then answers
        # torch.cuda.is_available() from NVML alone: True on a GPU whose driver is too old
        # for the installed torch, and every later optimizer.step(), even on the CPU,
        # fails trying to start CUDA. The library does not use Lightning, so the variable
        # is put back as it was.
        nvml_check = os.environ.get(_NVML_CHECK_VAR)
        try:
            from toto2 import Toto2Model  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - optional dependency
            import sys  # noqa: PLC0415

            py_hint = ""
            if sys.version_info < (3, 12):
                py_hint = (
                    f" NOTE: the 'toto-2' package requires Python >=3.12; this "
                    f"interpreter is {sys.version.split()[0]}. The whole library runs "
                    f"on Python 3.12, so install it and toto-models in a 3.12 "
                    f"environment (e.g. `uv venv --python 3.12`)."
                )
            raise ImportError(
                "Toto 2.0 requires the 'toto-2' package (the importable module is "
                "'toto2'): pip install toto-models  (NOT 'toto-ts', which is "
                "Toto 1.0)." + py_hint
            ) from exc
        finally:
            _restore_env(_NVML_CHECK_VAR, nvml_check)

        model = Toto2Model.from_pretrained(self._model_id)
        self._toto = model.to(device).eval()

    def pretrained_param_count(self) -> int:
        """Number of parameters in the loaded Toto 2.0 model (0 before the first ``predict()``)."""
        if self._toto is None:
            return 0
        return int(sum(p.numel() for p in self._toto.parameters()))

    def _run_pretrained_predict(self, x_orig: np.ndarray, device: str) -> np.ndarray:
        """Run Toto 2.0 on original-scale values.

        Args:
            x_orig: ``(B, L, C)`` float32 array in original value range.
            device: Target device string.

        Returns:
            ``(B, pred_len, C)`` float32 array in original value range.
        """
        B, L, C = x_orig.shape
        self._ensure_model(device)

        # Library layout (B, L, C) → Toto layout (B, n_variates=C, time=L).
        target = torch.tensor(
            x_orig.transpose(0, 2, 1), dtype=torch.float32, device=device
        )
        target_mask = torch.ones_like(target, dtype=torch.bool)
        # Toto reads the context in patches, so its length must be a multiple of the patch
        # size. A remainder is left-padded with zeros marked as unobserved, which is how the
        # official model represents missing history.
        patch_size = self._toto.config.patch_size
        pad = (-L) % patch_size
        if pad:
            target = torch.nn.functional.pad(target, (pad, 0))
            target_mask = torch.nn.functional.pad(target_mask, (pad, 0), value=False)
        # One multivariate series per batch item: its variates share a series id.
        series_ids = torch.zeros(B, C, dtype=torch.long, device=device)
        # The decode block must cover the horizon and be a multiple of the patch size.
        block = max(self._decode_block_size, -(-self.pred_len // patch_size) * patch_size)

        with torch.no_grad():
            quantiles = self._toto.forecast(
                {"target": target, "target_mask": target_mask, "series_ids": series_ids},
                horizon=self.pred_len,
                decode_block_size=block,
                has_missing_values=bool(pad),
            )

        # quantiles: (9, B, C, horizon) → median (B, C, horizon) → (B, horizon, C).
        median = quantiles[_MEDIAN_INDEX]
        pred = median.detach().cpu().numpy().transpose(0, 2, 1)
        return pred.astype(np.float32)
