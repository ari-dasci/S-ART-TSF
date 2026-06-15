"""Zero-shot Lag-Llama pretrained model wrapper.

Loads official weights from ``time-series-foundation-models/Lag-Llama``
(``model.safetensors``) and wraps them in the ``BaseTransformerModel``
interface without requiring GluonTS or PyTorch Lightning.

Design notes
------------
- ``fit()`` is a no-op: the model is used zero-shot.
- Weights are loaded lazily on the first ``predict()`` call.
- Inference is autoregressive: the model generates one step at a time,
  feeding each median prediction back as context for the next step.
  This is ~pred_len× slower than parallel models; see the efficiency
  table in the paper.
- Multi-channel inputs are handled by predicting each channel independently
  (Lag-Llama is intrinsically univariate).
- Scaling contract (same as ChronoBoltPretrained):
  If the engine injects ``_benchmark_scaler``, the wrapper inverse-scales
  batch inputs before normalisation, then forward-scales the output so
  the engine's own ``scaler.inverse_transform()`` step is correct.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import dataclasses
import numpy as np
import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from ...interfaces.forecasting import ForecastInput, ForecastOutput
from .backbone import LagLlamaBackbone
from .config import LagLlamaPretrainedConfig


class LagLlamaPretrained(BaseTransformerModel):
    """Zero-shot wrapper around the official Lag-Llama pretrained weights.

    This is NOT a re-implementation.  It re-creates the exact architecture
    described in the official ``model.safetensors`` (derived from weight
    key shapes) and loads those weights via ``safetensors.torch``.

    In benchmark results this model is labelled ``lag_llama_pretrained`` and
    tagged ``pretrained_weights=time-series-foundation-models/Lag-Llama`` so
    that leaderboard tables can distinguish it from the from-scratch models.
    """

    #: Sentinel consumed by the benchmark engine to inject the dataset scaler.
    _is_pretrained_zeroshot: bool = True

    def __init__(self, config: Dict[str, Any] | LagLlamaPretrainedConfig) -> None:
        if isinstance(config, dict):
            valid = {f.name for f in dataclasses.fields(LagLlamaPretrainedConfig)}
            config = LagLlamaPretrainedConfig(**{k: v for k, v in config.items() if k in valid})

        super().__init__(config.to_dict())
        self.config_obj = config

        self.pred_len    = config.pred_len
        self.seq_len     = config.seq_len
        self.enc_in      = config.enc_in
        self.c_out       = config.c_out
        self._hf_repo    = config.hf_repo
        self._model_id   = config.hf_repo   # used by engine to tag pretrained_weights in RunResult
        self._hf_filename = config.hf_filename
        self._lags_seq   = list(config.lags_seq)
        self._max_lag    = max(self._lags_seq)
        self._scaling    = config.scaling
        self._d_model    = config.d_model
        self._n_layers   = config.n_layers
        self._n_heads    = config.n_heads
        self._d_ff       = config.d_ff
        self._n_dist     = config.n_dist

        # Dummy param so nn.Module is not parameter-less.
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

        # Backbone and weights loaded lazily on first predict().
        object.__setattr__(self, "_backbone", None)
        object.__setattr__(self, "_backbone_device", None)

    # ------------------------------------------------------------------
    # Abstract method stubs
    # ------------------------------------------------------------------

    def _validate_config(self) -> None:
        """Validated by LagLlamaPretrainedConfig.__post_init__."""

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Not used; inference goes through predict()."""
        raise NotImplementedError(
            "LagLlamaPretrained does not use forward(). Call predict() instead."
        )

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """No-op: zero-shot model, no training."""
        return float("nan")

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """No-op: evaluation is done via predict() in the engine."""
        return float("nan"), {"mse": float("nan"), "mae": float("nan")}

    def _repr_params(self) -> List[Tuple[str, Any]]:
        return [
            ("hf_repo", self._hf_repo),
            ("d_model", self._d_model),
            ("n_layers", self._n_layers),
            ("n_heads", self._n_heads),
            ("lags", len(self._lags_seq)),
            ("pred_len", self.pred_len),
        ]

    # ------------------------------------------------------------------
    # Zero-shot fit — no-op
    # ------------------------------------------------------------------

    def fit(
        self,
        train_data: Any = None,
        val_data: Any = None,
        *,
        training: Any = None,
        optimizer: torch.optim.Optimizer | None = None,
        loss_fn: nn.Module | None = None,
    ) -> "LagLlamaPretrained":
        """No-op: appends NaN to history to satisfy the engine contract."""
        self.history_["train_loss"].append(float("nan"))
        if val_data is not None:
            self.history_["val_loss"].append(float("nan"))
        return self

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def predict(
        self,
        batch: ForecastInput | Any,
        device: str | torch.device = "cpu",
    ) -> ForecastOutput:
        """Run Lag-Llama zero-shot autoregressive inference.

        The backbone is loaded from HuggingFace on the first call.
        Multi-channel inputs are split into independent univariate series.

        Args:
            batch: ``ForecastInput`` or mapping with at least an ``x`` key.
            device: Target device.

        Returns:
            ``ForecastOutput`` with ``prediction`` of shape
            ``(B, pred_len, C)`` in the engine's scaled space.
        """
        from ...interfaces.forecasting import ForecastInput as FI  # noqa: PLC0415

        inputs = FI.from_value(batch)
        x_scaled = inputs.x  # (B, L, C)
        B, L, C = x_scaled.shape

        device_str = str(device)
        self._ensure_backbone(device_str)
        backbone: LagLlamaBackbone = self._backbone  # type: ignore[assignment]

        # ---- 1. Inverse-scale inputs to original value range ----------
        x_np = x_scaled.detach().cpu().numpy()
        scaler = getattr(self, "_benchmark_scaler", None)
        if scaler is not None:
            x_orig = scaler.inverse_transform(x_np.reshape(-1, C)).reshape(B, L, C)
        else:
            x_orig = x_np

        # ---- 2. Autoregressive prediction per channel ------------------
        all_preds = np.zeros((B, self.pred_len, C), dtype=np.float32)

        for c in range(C):
            series = x_orig[:, :, c]  # (B, L)
            channel_preds = self._predict_channel(backbone, series, device_str)
            all_preds[:, :, c] = channel_preds

        # ---- 3. Forward-scale so engine inverse-transform is correct ---
        if scaler is not None:
            pred_scaled = scaler.transform(
                all_preds.reshape(-1, C)
            ).reshape(B, self.pred_len, C)
        else:
            pred_scaled = all_preds

        return ForecastOutput(prediction=torch.tensor(pred_scaled, dtype=torch.float32))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _predict_channel(
        self,
        backbone: LagLlamaBackbone,
        series: np.ndarray,
        device: str,
    ) -> np.ndarray:
        """Autoregressively predict ``pred_len`` steps for one channel.

        Args:
            backbone: Loaded LagLlamaBackbone.
            series:   (B, L) numpy array of ORIGINAL-scale values.
            device:   Device string.

        Returns:
            (B, pred_len) array of point predictions in original scale.
        """
        B, L = series.shape

        # Compute input normalisation statistics (mean-absolute scaling).
        loc, scale = self._compute_loc_scale(series)  # each (B, 1)

        # Normalise context.
        ctx = (series - loc) / scale  # (B, L)

        preds_norm = np.zeros((B, self.pred_len), dtype=np.float32)

        with torch.no_grad():
            ctx_t = torch.tensor(ctx, dtype=torch.float32, device=device)
            loc_t = torch.tensor(loc, dtype=torch.float32, device=device)
            scale_t = torch.tensor(scale, dtype=torch.float32, device=device)

            for step in range(self.pred_len):
                # Build lag features from current context.
                feats = self._build_lag_features(ctx_t, loc_t, scale_t)  # (B, T, input_dim)

                # Run backbone: only the LAST position's output is used.
                loc_out, _, _ = backbone(feats)          # (B, T, 1) each
                step_pred_norm = loc_out[:, -1, 0]       # (B,)

                preds_norm[:, step] = step_pred_norm.cpu().numpy()

                # Append step prediction to context for next step.
                ctx_t = torch.cat([ctx_t, step_pred_norm.unsqueeze(1)], dim=1)

        # Denormalise: pred_orig = pred_norm * scale + loc
        preds_orig = preds_norm * scale + loc  # (B, pred_len) via broadcasting
        return preds_orig.astype(np.float32)

    def _compute_loc_scale(
        self, series: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-series mean-absolute normalisation stats.

        Args:
            series: (B, L) float array.

        Returns:
            loc (B, 1), scale (B, 1) — both in float32.
        """
        if self._scaling == "mean":
            loc   = np.zeros((series.shape[0], 1), dtype=np.float32)
            scale = np.abs(series).mean(axis=1, keepdims=True).astype(np.float32)
        else:
            loc   = series.mean(axis=1, keepdims=True).astype(np.float32)
            scale = np.abs(series - loc).mean(axis=1, keepdims=True).astype(np.float32)

        scale = np.maximum(scale, 1e-5)
        return loc, scale

    def _build_lag_features(
        self,
        ctx: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """Build the (B, T, input_dim) feature tensor fed to the backbone.

        Each time step t receives:
          - 90 lagged values from the normalised series.
          - 2 static features: log(|loc|+1) and log(scale), repeated.

        Lags that reach beyond the beginning of the series are zero-padded.

        Args:
            ctx:   (B, T) normalised context (grows by 1 each autoregressive step).
            loc:   (B, 1) location normalisation factor.
            scale: (B, 1) scale normalisation factor.

        Returns:
            (B, T, input_dim) float tensor on the same device as ctx.
        """
        B, T = ctx.shape
        device = ctx.device

        # Lag features: for each lag l and each position t, value is ctx[:, t-l].
        lag_features = []
        for lag in self._lags_seq:
            if lag >= T:
                lag_feat = torch.zeros(B, T, device=device, dtype=ctx.dtype)
            else:
                padded = torch.cat(
                    [torch.zeros(B, lag, device=device, dtype=ctx.dtype), ctx[:, :T - lag]],
                    dim=1,
                )
                lag_feat = padded
            lag_features.append(lag_feat)

        lag_tensor = torch.stack(lag_features, dim=-1)  # (B, T, n_lags)

        # Static features: broadcast over time axis.
        log_loc   = torch.log(loc.abs() + 1.0).expand(B, T, 1)
        log_scale = torch.log(scale + 1e-8).expand(B, T, 1)

        return torch.cat([lag_tensor, log_loc, log_scale], dim=-1)  # (B, T, 92)

    def _ensure_backbone(self, device: str) -> None:
        """Load and cache the backbone on the first call (or on device change)."""
        if self._backbone is not None and self._backbone_device == device:
            return

        try:
            import safetensors.torch as sf  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "safetensors is required for LagLlamaPretrained. "
                "Install it with: pip install safetensors"
            ) from exc

        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        weights_path = hf_hub_download(
            self._hf_repo,
            self._hf_filename,
            cache_dir=None,
        )

        n_lags = len(self._lags_seq)
        n_static = 2
        input_dim = n_lags + n_static  # 92

        backbone = LagLlamaBackbone(
            input_dim=input_dim,
            d_model=self._d_model,
            n_layers=self._n_layers,
            n_heads=self._n_heads,
            d_ff=self._d_ff,
            n_dist=self._n_dist,
            dropout=0.0,
        )

        state_dict = sf.load_file(weights_path, device="cpu")
        missing, unexpected = backbone.load_state_dict(state_dict, strict=False)

        if missing:
            raise RuntimeError(
                f"LagLlamaPretrained: missing keys when loading checkpoint: {missing}"
            )
        if unexpected:
            # Non-fatal: the checkpoint may contain extra keys.
            import warnings  # noqa: PLC0415
            warnings.warn(
                f"LagLlamaPretrained: unexpected keys in checkpoint (ignored): {unexpected}",
                stacklevel=2,
            )

        backbone.eval()
        backbone.to(device)

        object.__setattr__(self, "_backbone", backbone)
        object.__setattr__(self, "_backbone_device", device)

    def pretrained_param_count(self) -> int:
        """Return the number of parameters in the loaded backbone."""
        if self._backbone is None:
            return 0
        return sum(p.numel() for p in self._backbone.parameters())
