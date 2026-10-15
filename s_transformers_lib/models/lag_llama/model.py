"""Zero-shot Lag-Llama pretrained model wrapper.

Loads the official weights from ``time-series-foundation-models/Lag-Llama``
(``model.safetensors``) and wraps them in the unified benchmark API.
No GluonTS or PyTorch Lightning required at inference time.

Inherits all zero-shot boilerplate (no-op ``fit``, scaler round-trip, etc.)
from ``PretrainedZeroShotModel``; only the autoregressive prediction loop
and weight loading are specific to this class.

Architecture (derived from safetensors key shapes)
---------------------------------------------------
- LLaMA decoder: d_model=144, 8 layers, 8 heads (head_dim=18), d_ff=512
  (SwiGLU), RMSNorm, RoPE.
- 90 fixed lags → input_dim = 90 + 2 = 92 (lags + static features).
- Student-t output head: 3 linear projections → loc / scale / df.
- Autoregressive decoding: ``pred_len`` sequential forward passes.
- Intrinsically univariate: multi-channel inputs are split per channel.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from ...interfaces.pretrained import PretrainedZeroShotModel
from .backbone import LagLlamaBackbone
from .config import LagLlamaConfig


class LagLlama(PretrainedZeroShotModel):
    """Zero-shot wrapper around the official Lag-Llama pretrained weights.

    This is NOT a re-implementation.  It re-creates the exact architecture
    described by the official ``model.safetensors`` (derived from weight
    key shapes) and loads those weights via ``safetensors.torch``.

    In benchmark results this model is tagged
    ``pretrained_weights=time-series-foundation-models/Lag-Llama`` so that
    leaderboard tables can distinguish it from from-scratch models.
    """

    def __init__(self, config: Dict[str, Any] | LagLlamaConfig) -> None:
        """Store the configuration; the backbone weights load on the first ``predict()``.

        Args:
            config: A :class:`LagLlamaConfig` or a dict of its fields (unknown keys are dropped).
        """
        if isinstance(config, dict):
            valid = {f.name for f in dataclasses.fields(LagLlamaConfig)}
            config = LagLlamaConfig(**{k: v for k, v in config.items() if k in valid})

        super().__init__(config.to_dict())
        self.config_obj   = config
        self.pred_len     = config.pred_len
        self.seq_len      = config.seq_len
        self.enc_in       = config.enc_in
        self.c_out        = config.c_out
        self._hf_repo     = config.hf_repo
        self._model_id    = config.hf_repo   # read by engine → RunResult.pretrained_weights
        self._hf_filename = config.hf_filename
        self._lags_seq    = list(config.lags_seq)
        self._max_lag     = max(self._lags_seq)
        self._scaling     = config.scaling
        self._d_model     = config.d_model
        self._n_layers    = config.n_layers
        self._n_heads     = config.n_heads
        self._d_ff        = config.d_ff
        self._n_dist      = config.n_dist

        # Backbone loaded lazily on first predict() call.
        object.__setattr__(self, "_backbone", None)
        object.__setattr__(self, "_backbone_device", None)

    # ------------------------------------------------------------------
    # repr helper
    # ------------------------------------------------------------------

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        return [
            ("hf_repo", self._hf_repo),
            ("d_model", self._d_model),
            ("n_layers", self._n_layers),
            ("n_heads", self._n_heads),
            ("lags", len(self._lags_seq)),
            ("pred_len", self.pred_len),
        ]

    # ------------------------------------------------------------------
    # Pretrained inference hook (called by PretrainedZeroShotModel.predict)
    # ------------------------------------------------------------------

    def _run_pretrained_predict(
        self,
        x_orig: np.ndarray,
        device: str,
    ) -> np.ndarray:
        """Run Lag-Llama autoregressive inference in original-value space.

        Multi-channel inputs are split into independent univariate series
        (the model is intrinsically univariate; each channel has its own
        loc/scale normalisation and autoregressive context).

        Args:
            x_orig: ``(B, L, C)`` float32 array in original value range.
            device: Target device string.

        Returns:
            ``(B, pred_len, C)`` float32 array in original value range.
        """
        B, L, C = x_orig.shape
        self._ensure_backbone(device)
        backbone: LagLlamaBackbone = self._backbone  # type: ignore[assignment]

        all_preds = np.zeros((B, self.pred_len, C), dtype=np.float32)
        for c in range(C):
            all_preds[:, :, c] = self._predict_channel(backbone, x_orig[:, :, c], device)

        return all_preds

    # ------------------------------------------------------------------
    # Per-channel autoregressive prediction
    # ------------------------------------------------------------------

    def _predict_channel(
        self,
        backbone: LagLlamaBackbone,
        series: np.ndarray,
        device: str,
    ) -> np.ndarray:
        """Predict ``pred_len`` steps autoregressively for one channel.

        Args:
            backbone: Loaded LagLlamaBackbone.
            series:   ``(B, L)`` float32 array of original-scale values.
            device:   Device string.

        Returns:
            ``(B, pred_len)`` float32 array in original scale.
        """
        B, _ = series.shape
        loc, scale = self._compute_loc_scale(series)   # (B, 1) each
        ctx = (series - loc) / scale                    # normalised context

        preds_norm = np.zeros((B, self.pred_len), dtype=np.float32)

        with torch.no_grad():
            ctx_t   = torch.tensor(ctx,   dtype=torch.float32, device=device)
            loc_t   = torch.tensor(loc,   dtype=torch.float32, device=device)
            scale_t = torch.tensor(scale, dtype=torch.float32, device=device)

            for step in range(self.pred_len):
                feats = self._build_lag_features(ctx_t, loc_t, scale_t)  # (B, T, 92)
                loc_out, _, _ = backbone(feats)              # (B, T, 1) each
                step_pred_norm = loc_out[:, -1, 0]           # (B,)
                preds_norm[:, step] = step_pred_norm.cpu().numpy()
                ctx_t = torch.cat([ctx_t, step_pred_norm.unsqueeze(1)], dim=1)

        return (preds_norm * scale + loc).astype(np.float32)

    # ------------------------------------------------------------------
    # Feature construction
    # ------------------------------------------------------------------

    def _compute_loc_scale(
        self, series: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-series mean-absolute normalisation statistics.

        Args:
            series: ``(B, L)`` float32 array.

        Returns:
            ``loc (B, 1)``, ``scale (B, 1)`` both float32.
        """
        if self._scaling == "mean":
            loc   = np.zeros((series.shape[0], 1), dtype=np.float32)
            scale = np.abs(series).mean(axis=1, keepdims=True).astype(np.float32)
        else:
            loc   = series.mean(axis=1, keepdims=True).astype(np.float32)
            scale = np.abs(series - loc).mean(axis=1, keepdims=True).astype(np.float32)
        return loc, np.maximum(scale, 1e-5)

    def _build_lag_features(
        self,
        ctx: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """Build ``(B, T, 92)`` input features for the backbone.

        Each time step receives 90 lagged normalised values plus two static
        log-scale features: ``log(|loc|+1)`` and ``log(scale)``.  Lags
        that extend before the start of the sequence are zero-padded.

        Args:
            ctx:   ``(B, T)`` normalised context tensor.
            loc:   ``(B, 1)`` location parameter.
            scale: ``(B, 1)`` scale parameter.

        Returns:
            ``(B, T, 92)`` float32 tensor on the same device as ctx.
        """
        B, T = ctx.shape
        dev = ctx.device

        lag_features = []
        for lag in self._lags_seq:
            if lag >= T:
                lag_features.append(torch.zeros(B, T, device=dev, dtype=ctx.dtype))
            else:
                padded = torch.cat(
                    [torch.zeros(B, lag, device=dev, dtype=ctx.dtype), ctx[:, :T - lag]],
                    dim=1,
                )
                lag_features.append(padded)

        lag_tensor = torch.stack(lag_features, dim=-1)          # (B, T, 90)
        # loc / scale are (B, 1): add the time axis first so expand(B, T, 1)
        # broadcasts them over T.  Without it PyTorch would left-pad the shape
        # to (1, B, 1) and raise unless B == T (and silently mis-broadcast then).
        log_loc    = torch.log(loc.abs() + 1.0).unsqueeze(1).expand(B, T, 1)
        log_scale  = torch.log(scale + 1e-8).unsqueeze(1).expand(B, T, 1)

        return torch.cat([lag_tensor, log_loc, log_scale], dim=-1)  # (B, T, 92)

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def _ensure_backbone(self, device: str) -> None:
        """Load and cache the backbone on the first call (or on device change)."""
        if self._backbone is not None and self._backbone_device == device:
            return

        try:
            import safetensors.torch as sf  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "safetensors is required for LagLlama. "
                "Install it with: pip install safetensors"
            ) from exc

        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        weights_path = hf_hub_download(self._hf_repo, self._hf_filename, cache_dir=None)

        input_dim = len(self._lags_seq) + 2  # 90 lags + 2 static features = 92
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
                f"LagLlama: missing keys when loading checkpoint: {missing}"
            )
        if unexpected:
            import warnings  # noqa: PLC0415
            warnings.warn(
                f"LagLlama: unexpected checkpoint keys (ignored): {unexpected}",
                stacklevel=2,
            )

        backbone.eval().to(device)
        object.__setattr__(self, "_backbone", backbone)
        object.__setattr__(self, "_backbone_device", device)

    def pretrained_param_count(self) -> int:
        """Number of parameters in the loaded backbone (for the efficiency table)."""
        if self._backbone is None:
            return 0
        return sum(p.numel() for p in self._backbone.parameters())
