"""Zero-shot Lag-Llama pretrained model wrapper.

Loads the official weights from ``time-series-foundation-models/Lag-Llama``
(``model.safetensors``) and reproduces the official inference
(github.com/time-series-foundation-models/lag-llama: ``LagLlamaModel`` and the
prediction loop of ``LagLlamaLightningModule``) without GluonTS or PyTorch
Lightning:

* the model reads the last ``context_length + max(lags_seq)`` (32 + 1092)
  values; shorter histories are left-padded with zeros marked as unobserved;
* every step, the history (including the values already forecast) is scaled
  with the robust scaler (median and interquartile range of the observed
  values), and each of the last ``context_length + step`` positions gets 84
  lagged values, ``log1p(|loc|)``, ``log(scale)`` and 6 calendar features;
* the transformer gives a Student-t distribution for the next value; with
  ``decoding="greedy"`` its mean is appended to the history (the official
  single-pass mode), with ``decoding="sample"`` one draw per sample path is
  (the official default).

Calendar features: pass ``x_mark`` (``(B, L, 6)``) and ``y_mark`` (whose last
``pred_len`` rows cover the forecast) built with :func:`lag_llama_time_features`
from the dates. Without them the features are zeros, which the model never saw
in training: forecasts are then less accurate and a warning is issued.

Inherits the zero-shot boilerplate (no-op ``fit``, scaler round-trip) from
``PretrainedZeroShotModel``.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch

from ...interfaces.forecasting import ForecastInput, ForecastOutput
from ...interfaces.pretrained import PretrainedZeroShotModel
from .backbone import LagLlamaBackbone
from .config import N_TIME_FEATURES, LagLlamaConfig


def lag_llama_time_features(timestamps: Any) -> np.ndarray:
    """The 6 calendar features Lag-Llama was trained with.

    Same values as GluonTS ``time_features_from_frequency_str("S")``, which the
    official estimator uses: second of minute, minute of hour, hour of day, day
    of week, day of month and day of year, each scaled to ``[-0.5, 0.5]``.

    Args:
        timestamps: Dates (anything ``pandas.DatetimeIndex`` accepts), length ``T``.

    Returns:
        Array ``(T, 6)`` float32.
    """
    import pandas as pd  # noqa: PLC0415

    idx = pd.DatetimeIndex(timestamps)
    return np.stack([
        idx.second / 59.0 - 0.5,
        idx.minute / 59.0 - 0.5,
        idx.hour / 23.0 - 0.5,
        idx.dayofweek / 6.0 - 0.5,
        (idx.day - 1) / 30.0 - 0.5,
        (idx.dayofyear - 1) / 365.0 - 0.5,
    ], axis=1).astype(np.float32)


class LagLlama(PretrainedZeroShotModel):
    """Zero-shot wrapper around the official Lag-Llama pretrained weights.

    Numerically equal to the official implementation (validated against it on
    the same inputs). Each channel is forecast as its own univariate series.
    ``predict(..., return_quantiles=True)`` also returns quantile forecasts.

    In benchmark results this model is tagged
    ``pretrained_weights=time-series-foundation-models/Lag-Llama`` so that
    leaderboard tables can distinguish it from from-scratch models.
    """

    supports_quantiles = True

    #: Builds the calendar inputs from dates; callers that know the dates (e.g.
    #: the agent tools) pass them as ``x_mark`` / ``y_mark``.
    calendar_features = staticmethod(lag_llama_time_features)

    def __init__(self, config: Dict[str, Any] | LagLlamaConfig) -> None:
        """Store the configuration; the backbone weights load on the first ``predict()``.

        Args:
            config: A :class:`LagLlamaConfig` or a dict of its fields (unknown keys are dropped).
        """
        if isinstance(config, dict):
            valid = {f.name for f in dataclasses.fields(LagLlamaConfig)}
            config = LagLlamaConfig(**{k: v for k, v in config.items() if k in valid})

        super().__init__(config.to_dict())
        self.config_obj = config
        self.pred_len = config.pred_len
        self.seq_len = config.seq_len
        self.enc_in = config.enc_in
        self.c_out = config.c_out
        self._hf_repo = config.hf_repo
        self._model_id = config.hf_repo  # read by the engine -> RunResult.pretrained_weights
        self._hf_filename = config.hf_filename

        # Loaded lazily on the first predict() call; calendar features of the current call.
        object.__setattr__(self, "_backbone", None)
        object.__setattr__(self, "_backbone_device", None)
        object.__setattr__(self, "_time_marks", None)
        object.__setattr__(self, "_warned_no_time_features", False)

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        cfg = self.config_obj
        return [
            ("hf_repo", self._hf_repo),
            ("d_model", cfg.d_model),
            ("n_layer", cfg.n_layer),
            ("n_head", cfg.n_head),
            ("lags", len(cfg.lags_seq)),
            ("context_length", cfg.context_length),
            ("decoding", cfg.decoding),
            ("pred_len", self.pred_len),
        ]

    # ------------------------------------------------------------------
    # predict(): keep the calendar features of the call for the hooks below
    # ------------------------------------------------------------------

    def predict(self, batch: ForecastInput | Mapping[str, Any], device: str | torch.device = "cpu") -> ForecastOutput:
        """Forecast; see :meth:`PretrainedZeroShotModel.predict`.

        ``x_mark`` / ``y_mark`` with 6 features (from
        :func:`lag_llama_time_features`) give the model its calendar inputs.

        Args:
            batch: ``ForecastInput`` or a mapping with at least ``x``.
            device: Computation device.

        Returns:
            ``ForecastOutput`` (with quantiles when ``return_quantiles=True``).
        """
        inputs = ForecastInput.from_value(batch)
        object.__setattr__(self, "_time_marks", self._calendar_inputs(inputs))
        try:
            return super().predict(inputs, device)
        finally:
            object.__setattr__(self, "_time_marks", None)

    def _calendar_inputs(self, inputs: ForecastInput) -> tuple[np.ndarray, np.ndarray] | None:
        """``(past (B, L, 6), future (B, pred_len, 6))`` from ``x_mark`` / ``y_mark``, or ``None``."""
        x_mark, y_mark = inputs.x_mark, inputs.y_mark
        usable = (x_mark is not None and y_mark is not None and x_mark.shape[-1] == N_TIME_FEATURES
                  and y_mark.shape[-1] == N_TIME_FEATURES and x_mark.shape[1] == inputs.x.shape[1]
                  and y_mark.shape[1] >= self.pred_len)
        if not usable:
            if not self._warned_no_time_features:
                warnings.warn(
                    "LagLlama: no 6-feature x_mark / y_mark given, so the calendar features are zeros; "
                    "Lag-Llama was trained with them. Build them with lag_llama_time_features(dates).",
                    stacklevel=3,
                )
                object.__setattr__(self, "_warned_no_time_features", True)
            return None
        past = x_mark.detach().cpu().numpy().astype(np.float32)
        future = y_mark[:, -self.pred_len:].detach().cpu().numpy().astype(np.float32)
        return past, future

    # ------------------------------------------------------------------
    # Pretrained inference hooks (called by PretrainedZeroShotModel.predict)
    # ------------------------------------------------------------------

    def _run_pretrained_predict(self, x_orig: np.ndarray, device: str) -> np.ndarray:
        """Point forecast in original-value space.

        Args:
            x_orig: ``(B, L, C)`` float32 array in original value range.
            device: Target device string.

        Returns:
            ``(B, pred_len, C)`` float32 array in original value range.
        """
        point, _ = self._forecast(x_orig, device, with_quantiles=False)
        return point

    def _run_pretrained_quantiles(self, x_orig: np.ndarray, device: str) -> Tuple[np.ndarray, list]:
        """Quantile forecasts in original-value space.

        Args:
            x_orig: ``(B, L, C)`` float32 array in original value range.
            device: Target device string.

        Returns:
            ``(quantiles (B, Q, pred_len, C), levels)``; the 0.5 level is the
            point forecast.
        """
        _, quantiles = self._forecast(x_orig, device, with_quantiles=True)
        return quantiles, list(self.config_obj.quantile_levels)

    def _forecast(self, x_orig: np.ndarray, device: str, with_quantiles: bool
                  ) -> tuple[np.ndarray, np.ndarray | None]:
        """Forecast every channel of every window as one batch of univariate series.

        Returns:
            ``(point (B, pred_len, C), quantiles (B, Q, pred_len, C) or None)``.
        """
        B, L, C = x_orig.shape
        self._ensure_backbone(device)
        series = x_orig.transpose(0, 2, 1).reshape(B * C, L)  # channel c of window b -> row b*C + c
        marks = self._time_marks
        past_tf = future_tf = None
        if marks is not None:
            past_tf = np.repeat(marks[0], C, axis=0)  # (B*C, L, 6)
            future_tf = np.repeat(marks[1], C, axis=0)
        point, quantiles = self._decode(series, past_tf, future_tf, device, with_quantiles)
        point = point.reshape(B, C, self.pred_len).transpose(0, 2, 1)
        if quantiles is not None:
            quantiles = quantiles.reshape(B, C, quantiles.shape[1], self.pred_len).transpose(0, 2, 3, 1)
        return point.astype(np.float32), None if quantiles is None else quantiles.astype(np.float32)

    # ------------------------------------------------------------------
    # The official inference
    # ------------------------------------------------------------------

    def _scale(self, target: torch.Tensor, observed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(loc, scale)`` ``(N, 1)`` of each row over its observed values (official scalers)."""
        cfg = self.config_obj
        if cfg.scaling == "robust":
            data = torch.where(observed == 1, target, torch.nan)
            med = torch.nanmedian(data, dim=1, keepdim=True).values
            iqr = (torch.nanquantile(data, 0.75, dim=1, keepdim=True)
                   - torch.nanquantile(data, 0.25, dim=1, keepdim=True))
            loc = torch.where(torch.isnan(med), torch.zeros_like(med), med)
            scale = torch.where(torch.isnan(iqr), torch.ones_like(iqr), iqr)
            return loc, torch.clamp_min(scale, 1e-10)
        n_obs = observed.sum(dim=1, keepdim=True).clamp_min(1.0)
        if cfg.scaling == "mean":
            scale = (target.abs() * observed).sum(dim=1, keepdim=True) / n_obs
            return torch.zeros_like(scale), torch.clamp_min(scale, 1e-10)
        loc = (target * observed).sum(dim=1, keepdim=True) / n_obs
        var = (((target - loc) * observed) ** 2).sum(dim=1, keepdim=True) / n_obs
        return loc, torch.sqrt(var + 1e-5)

    def _decode(self, series: np.ndarray, past_tf: np.ndarray | None, future_tf: np.ndarray | None,
                device: str, with_quantiles: bool) -> tuple[np.ndarray, np.ndarray | None]:
        """Autoregressive decoding of ``N`` univariate series.

        Args:
            series: ``(N, L)`` original-scale values (NaN = missing).
            past_tf: ``(N, L, 6)`` calendar features of the history, or ``None``.
            future_tf: ``(N, pred_len, 6)`` calendar features of the forecast, or ``None``.
            device: Device string.
            with_quantiles: Also compute :attr:`LagLlamaConfig.quantile_levels`.

        Returns:
            ``(point (N, pred_len), quantiles (N, Q, pred_len) or None)``.
        """
        cfg = self.config_obj
        backbone: LagLlamaBackbone = self._backbone  # type: ignore[assignment]
        lags, max_lag, ctx, horizon = list(cfg.lags_seq), max(cfg.lags_seq), cfg.context_length, self.pred_len
        n, length = series.shape
        past = cfg.past_length
        keep = min(length, past)

        # Left-pad to the model's past length; padding and NaNs are 0 and unobserved
        # (as GluonTS's InstanceSplitter and AddObservedValuesIndicator do).
        values = np.zeros((n, past), dtype=np.float32)
        values[:, past - keep:] = series[:, length - keep:]
        observed = np.isfinite(values).astype(np.float32)
        observed[:, :past - keep] = 0.0
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        time_past = np.zeros((n, past, N_TIME_FEATURES), dtype=np.float32)
        time_future = np.zeros((n, horizon, N_TIME_FEATURES), dtype=np.float32)
        if past_tf is not None and future_tf is not None:
            time_past[:, past - keep:] = past_tf[:, length - keep:]
            time_future[:] = future_tf

        sample = cfg.decoding == "sample"
        reps = cfg.num_samples if sample else 1
        as_t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        target = as_t(np.repeat(values, reps, axis=0))
        obs = as_t(np.repeat(observed, reps, axis=0))
        tf_past = as_t(np.repeat(time_past, reps, axis=0))[:, max_lag:]  # the context positions only
        tf_future = as_t(np.repeat(time_future, reps, axis=0))

        levels = np.asarray(cfg.quantile_levels, dtype=np.float64)
        step_quantiles = []
        cuda = str(device).startswith("cuda")
        with torch.no_grad(), torch.random.fork_rng(devices=[torch.device(device)] if cuda else []):
            torch.manual_seed(cfg.seed)
            for step in range(horizon):
                loc, scale = self._scale(target, obs)  # (M, 1), over the history so far
                scaled = (target - loc) / scale
                full, positions = scaled.shape[1], ctx + step
                lag_feats = torch.stack(
                    [scaled[:, full - lag - positions:full - lag] for lag in lags], dim=-1)  # (M, T, n_lags)
                static = torch.cat((loc.abs().log1p(), scale.log()), dim=-1)[:, None, :].expand(-1, positions, -1)
                calendar = torch.cat((tf_past, tf_future[:, :step]), dim=1)  # (M, T, 6)
                df, mu, sigma = backbone(torch.cat((lag_feats, static, calendar), dim=-1))
                df, mu, sigma = df[:, -1], mu[:, -1], sigma[:, -1]  # the next value's distribution
                if sample:
                    draw = torch.distributions.StudentT(df, mu, sigma).sample()
                    nxt = loc[:, 0] + scale[:, 0] * draw
                else:
                    nxt = loc[:, 0] + scale[:, 0] * mu  # the mean (df > 2, so it exists)
                    if with_quantiles:
                        step_quantiles.append(self._student_t_quantiles(levels, df, mu, sigma, loc, scale))
                target = torch.cat((target, nxt[:, None]), dim=1)
                obs = torch.cat((obs, torch.ones_like(nxt)[:, None]), dim=1)

        paths = target[:, past:].cpu().numpy().astype(np.float64)  # (N * reps, horizon)
        if not sample:
            quantiles = np.stack(step_quantiles, axis=-1) if with_quantiles else None  # (N, Q, horizon)
            return paths, quantiles
        paths = paths.reshape(n, reps, horizon)
        point = np.median(paths, axis=1)
        quantiles = np.quantile(paths, levels, axis=1).transpose(1, 0, 2) if with_quantiles else None
        return point, quantiles

    @staticmethod
    def _student_t_quantiles(levels: np.ndarray, df: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor,
                             loc: torch.Tensor, scale: torch.Tensor) -> np.ndarray:
        """Quantiles ``(N, Q)`` of the step's Student-t, mapped back to the original scale."""
        from scipy.stats import t as student_t  # noqa: PLC0415

        z = student_t.ppf(levels[None, :], df.cpu().numpy().astype(np.float64)[:, None])  # (N, Q)
        mu, sigma = mu.cpu().numpy()[:, None], sigma.cpu().numpy()[:, None]
        return loc.cpu().numpy() + scale.cpu().numpy() * (mu + sigma * z)

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def _ensure_backbone(self, device: str) -> None:
        """Load and cache the backbone on the first call (or on device change).

        Raises:
            ImportError: ``safetensors`` or ``huggingface_hub`` is not installed.
            RuntimeError: The checkpoint's tensors do not match the architecture.
        """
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

        cfg = self.config_obj
        weights_path = hf_hub_download(self._hf_repo, self._hf_filename, cache_dir=None)
        backbone = LagLlamaBackbone(
            input_dim=cfg.feature_size,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            n_embd_per_head=cfg.n_embd_per_head,
            rope_scaling_factor=cfg.rope_scaling_factor,
        )
        state_dict = sf.load_file(weights_path, device="cpu")
        try:
            backbone.load_state_dict(state_dict, strict=True)  # every tensor must match
        except RuntimeError as exc:
            raise RuntimeError(f"LagLlama: the checkpoint does not match the configuration: {exc}") from exc
        backbone.eval().to(device)
        object.__setattr__(self, "_backbone", backbone)
        object.__setattr__(self, "_backbone_device", device)

    def pretrained_param_count(self) -> int:
        """Number of parameters in the loaded backbone (for the efficiency table)."""
        if self._backbone is None:
            return 0
        return sum(p.numel() for p in self._backbone.parameters())
