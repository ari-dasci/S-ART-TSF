"""Training jobs for the agent tools: train a model on a CSV, then forecast with it.

Training takes minutes to hours, so it never blocks a tool call. ``start``
validates the request, queues a job and returns its id at once; a single
background worker trains one job at a time (models compete for the same GPU or
CPU); ``status`` reports progress and can wait a little for news; ``cancel``
stops a job between batches. A finished job leaves a *trained model* on disk,
which ``forecast_series`` accepts in place of a pretrained model name.

The data protocol is the benchmark's, so every model receives what its tested
training path expects:

* **temporal split before windowing**: the last ``validation_steps`` points are
  held out; the scaler (per-channel mean and standard deviation) is fitted on
  the training part only;
* windows of ``context_length`` inputs and ``horizon`` targets, stride 1;
* four calendar features (month, day, weekday, hour, scaled to [-0.5, 0.5]) as
  ``x_mark`` / ``y_mark`` (zeros when there is no date column), and
  ``label_len = context_length // 2`` decoder context for encoder-decoder models;
* the generic configuration below, filtered to the arguments each model's
  config accepts, plus per-model defaults from ``model_docs.yaml``
  (``agent_training.config``) and the caller's ``config`` overrides;
* Adam, MSE loss on scaled values, early stopping on the validation loss
  (patience 3), best weights kept.

After training, the model is scored on the held-out points exactly like
``backtest_forecast`` scores pretrained models (MAE in the original units and
relative to a seasonal-naive baseline), so the two numbers are comparable. The
errors of every validation window (stride 1) are summarised as quantiles per
step and series; they give the trained model's prediction intervals.

A trained model can be *updated*: training continues from its weights on newer
data, with its configuration and scaler, and the result is stored as a new
model (the previous one is kept). The validation errors before and after the
update are both reported.

Trained models are stored under ``<STLIB_MCP_DATA_DIR>/trained_models/<id>/``:
``weights.pt`` (a state dict, loaded with ``weights_only=True``),
``meta.json`` (model, config, columns, scaler, metrics, history) and
``validation_error_quantiles.npy`` (for prediction intervals). Jobs in flight
are lost if the server stops; trained models are not.
"""

from __future__ import annotations

import copy
import json
import math
import queue
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..interfaces.capabilities import capabilities
from ..model_cards import load_model_docs
from ..models.registry import resolve_model_name

#: Hard limits of one training request.
TRAINING_LIMITS: dict[str, int] = {
    "max_epochs": 100,
    "max_minutes": 120,
    "max_batch_size": 256,
    "max_queued_jobs": 8,
    "max_status_wait_seconds": 60,
}

#: Stored trained models beyond which train_model warns before training again.
STORAGE_WARNINGS: dict[str, float] = {
    "many_models": 20,
    "many_gigabytes": 2.0,
    "min_free_gigabytes": 1.0,
}

# Request fields that define "the same training" (max_minutes only bounds the run).
_IDENTITY_FIELDS = ("path", "columns", "horizon", "context_length", "validation_steps", "epochs",
                    "batch_size", "learning_rate", "config", "fill_missing", "seed", "base_model_id")

#: File (in a trained model's folder) with the quantiles of its validation errors.
RESIDUALS_FILE = "validation_error_quantiles.npy"

#: Sub-directory of the data directory where trained models are stored.
TRAINED_SUBDIR = "trained_models"

#: Generic configuration given to every model (filtered to the arguments its config
#: accepts). The same sizes the benchmark uses: small enough for CPU or an 8 GB GPU.
_BASE_CONFIG: dict[str, Any] = {
    "freq": "h",  # four calendar features (FREQ_MAP["h"] == 4)
    "d_model": 128,
    "d_ff": 256,
    "n_heads": 4,
    "e_layers": 2,
    "d_layers": 1,
    "dropout": 0.1,
}
_N_TIME_FEATURES = 4
_PATIENCE = 3
_MODEL_ID_RE = re.compile(r"^[a-z0-9_]+-\d{8}-\d{6}(-\d+)?$")


def _error(problem: str, cause: str, fix: str) -> Exception:
    """Build an :class:`~s_transformers_lib.agent.tools.AgentToolError` (imported lazily)."""
    from .tools import AgentToolError  # noqa: PLC0415

    return AgentToolError(problem, cause, fix)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def calendar_features(timestamps) -> np.ndarray:
    """Encode dates as four calendar features scaled to ``[-0.5, 0.5]``.

    Args:
        timestamps: A pandas ``DatetimeIndex``.

    Returns:
        Array ``(len(timestamps), 4)``: month, day of month, weekday, hour.
    """
    month = (timestamps.month - 1) / 11.0 - 0.5
    day = (timestamps.day - 1) / 30.0 - 0.5
    weekday = timestamps.dayofweek / 6.0 - 0.5
    hour = timestamps.hour / 23.0 - 0.5
    return np.stack([month, day, weekday, hour], axis=1).astype(np.float32)


def _marks(timestamps, frequency: str | None, n_rows: int, n_future: int) -> np.ndarray:
    """Calendar features of the history plus ``n_future`` future steps (zeros without dates)."""
    import pandas as pd  # noqa: PLC0415

    if timestamps is None or not frequency:
        return np.zeros((n_rows + n_future, _N_TIME_FEATURES), dtype=np.float32)
    future = pd.date_range(timestamps[-1], periods=n_future + 1, freq=frequency)[1:]
    return calendar_features(timestamps.append(future))


def _windows(values: np.ndarray, marks: np.ndarray, starts: list[int], context: int, horizon: int,
             label_len: int) -> dict[str, Any]:
    """Stack the training windows that start at ``starts`` into a batch dict of tensors."""
    import torch  # noqa: PLC0415

    x = np.stack([values[s:s + context] for s in starts])
    y = np.stack([values[s + context:s + context + horizon] for s in starts])
    y_full = np.stack([values[s + context - label_len:s + context + horizon] for s in starts])
    x_mark = np.stack([marks[s:s + context] for s in starts])
    y_mark = np.stack([marks[s + context - label_len:s + context + horizon] for s in starts])
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    return {"x": as_t(x), "y": as_t(y), "y_full": as_t(y_full), "x_mark": as_t(x_mark), "y_mark": as_t(y_mark)}


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------


def training_support(key: str) -> tuple[bool, str]:
    """Return ``(supported, reason)`` for training ``key`` through the agent tools.

    Pretrained wrappers have nothing to train; models marked
    ``agent_training.supported: false`` in ``model_docs.yaml`` are refused with
    the documented reason.
    """
    if capabilities(key).is_pretrained_zeroshot:
        return False, f"{key} is a pretrained model: it forecasts without training (use it directly)"
    spec = load_model_docs().get(key, {}).get("agent_training", {})
    if spec.get("supported") is False:
        return False, spec.get("reason", "not supported by the agent training tool")
    return True, ""


def build_config(key: str, n_channels: int, context: int, horizon: int,
                 overrides: dict[str, Any] | None) -> tuple[Any, dict[str, Any], int]:
    """Build the config object of ``key`` for this task.

    Args:
        key: Canonical model key.
        n_channels: Number of series.
        context: Input length.
        horizon: Forecast horizon.
        overrides: Caller's config values (each must be an argument of the config).

    Returns:
        ``(config_object, config_kwargs, label_len)``; ``config_kwargs`` is what
        is stored to rebuild the model.

    Raises:
        AgentToolError: Unknown override keys, or a config the model rejects.
    """
    from ..models import get_config_class  # noqa: PLC0415
    from ..schemas import config_class_schema  # noqa: PLC0415

    cls = get_config_class(key)
    accepted = set(config_class_schema(cls)["properties"])
    seq2seq = capabilities(key).family == "seq2seq"
    label_len = context // 2 if seq2seq else 0

    wanted: dict[str, Any] = dict(_BASE_CONFIG)
    wanted.update({
        "seq_len": context, "pred_len": horizon, "label_len": label_len,
        "enc_in": n_channels, "dec_in": n_channels, "c_out": n_channels,
        "num_features": n_channels, "input_size": n_channels,
        "n_time_features": _N_TIME_FEATURES, "d_mark": _N_TIME_FEATURES, "d_x": _N_TIME_FEATURES,
    })
    wanted.update(load_model_docs().get(key, {}).get("agent_training", {}).get("config", {}))
    if "max_seq_len" in accepted:  # position tables must cover the decoder input
        wanted["max_seq_len"] = max(1024, 2 * (context + horizon))

    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - accepted)
    if unknown:
        raise _error(
            f"Invalid config for {key}",
            f"{unknown} are not arguments of {cls.__name__}",
            "use describe_model(name, include_config_schema=True) to see the accepted fields",
        )
    wanted.update(overrides)
    kwargs = {k: v for k, v in wanted.items() if k in accepted}
    try:
        config = cls(**kwargs)
    except Exception as exc:  # the model's own validation: report it verbatim
        raise _error(
            f"Cannot configure {key} for this task",
            f"{cls.__name__} rejected the configuration: {exc}",
            "change context_length or horizon (96 works for every model), or pass config overrides",
        ) from exc
    # The decoder context actually used by the model (0 for models without one).
    return config, kwargs, int(kwargs.get("label_len", 0))


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


@dataclass
class TrainingJob:
    """State of one training request.

    Attributes:
        job_id: Id of the job, also the id of the trained model it produces.
        model: Canonical model key.
        request: The validated request (for the record).
        state: ``queued``, ``running``, ``succeeded``, ``failed`` or ``cancelled``.
        epoch: Epochs completed.
        history: Per-epoch ``{epoch, train_loss, val_loss, seconds}``.
        message: Human-readable progress or outcome.
        error: ``{problem, cause, fix}`` when the job failed.
        result: Summary of the trained model when the job succeeded.
        created: UTC creation time (ISO 8601).
        started: Epoch seconds when training started.
        finished: Epoch seconds when the job ended.
    """

    job_id: str
    model: str
    request: dict[str, Any]
    state: str = "queued"
    epoch: int = 0
    history: list[dict[str, float]] = field(default_factory=list)
    message: str = "waiting for the worker"
    error: dict[str, str] | None = None
    result: dict[str, Any] | None = None
    created: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    started: float | None = None
    finished: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the public view of the job."""
        out = asdict(self)
        out.pop("request")
        out["elapsed_seconds"] = round((self.finished or time.time()) - self.started, 1) if self.started else 0.0
        out["max_epochs"] = self.request["epochs"]
        return out


class TrainingManager:
    """Queue and run training jobs, one at a time, in a background thread."""

    def __init__(self) -> None:
        """Create the empty job table and the queue (the worker starts on the first job)."""
        self.jobs: dict[str, TrainingJob] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._worker: threading.Thread | None = None

    # -- public API -----------------------------------------------------------------

    def submit(self, job: TrainingJob) -> TrainingJob:
        """Queue ``job`` and make sure the worker runs.

        Raises:
            AgentToolError: If too many jobs are already waiting.
        """
        with self._lock:
            waiting = sum(j.state in ("queued", "running") for j in self.jobs.values())
            if waiting >= TRAINING_LIMITS["max_queued_jobs"]:
                raise _error(
                    "Cannot start another training",
                    f"{waiting} jobs are already queued or running (limit {TRAINING_LIMITS['max_queued_jobs']})",
                    "wait for them to finish or cancel_training one",
                )
            self.jobs[job.job_id] = job
            self._cancel[job.job_id] = threading.Event()
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run_forever, name="stlib-training", daemon=True)
                self._worker.start()
        self._queue.put(job.job_id)
        return job

    def wait(self, job_id: str, seconds: float) -> None:
        """Block up to ``seconds`` until the job changes (epoch done or job ended)."""
        deadline = time.time() + seconds
        with self._changed:
            job = self.jobs[job_id]
            snapshot = (job.state, job.epoch)
            while time.time() < deadline and (job.state, job.epoch) == snapshot and job.state in ("queued", "running"):
                self._changed.wait(timeout=max(0.0, deadline - time.time()))

    def cancel(self, job_id: str) -> None:
        """Ask the job to stop (between batches); queued jobs are cancelled at once."""
        with self._changed:
            job = self.jobs[job_id]
            self._cancel[job_id].set()
            if job.state == "queued":
                job.state, job.message, job.finished = "cancelled", "cancelled before it started", time.time()
                self._changed.notify_all()

    # -- worker ---------------------------------------------------------------------

    def _update(self, job: TrainingJob, **changes: Any) -> None:
        """Apply ``changes`` to ``job`` and wake up waiters."""
        with self._changed:
            for name, value in changes.items():
                setattr(job, name, value)
            self._changed.notify_all()

    def _run_forever(self) -> None:
        """Take jobs from the queue and train them, one at a time."""
        while True:
            job = self.jobs[self._queue.get()]
            if job.state != "queued":
                continue
            self._update(job, state="running", started=time.time(), message="preparing data")
            try:
                result = _train(job, self._cancel[job.job_id], self._update)
            except _Cancelled:
                self._update(job, state="cancelled", finished=time.time(), message="cancelled; nothing was saved")
            except Exception as exc:  # report every failure to the agent as problem / cause / fix
                err = exc.to_dict() if hasattr(exc, "to_dict") else {
                    "problem": f"Training {job.model} failed",
                    "cause": f"{type(exc).__name__}: {exc}",
                    "fix": "check the error; a smaller batch_size, context_length or model size often helps",
                }
                self._update(job, state="failed", finished=time.time(), error=err, message=err["problem"])
            else:
                self._update(job, state="succeeded", finished=time.time(), result=result,
                             message=f"trained; forecast with model='{job.job_id}'")


class _Cancelled(Exception):
    """Raised inside the training loop when the job is cancelled."""


_MANAGER: TrainingManager | None = None
_MANAGER_LOCK = threading.Lock()


def manager() -> TrainingManager:
    """Return the process-wide :class:`TrainingManager`."""
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = TrainingManager()
        return _MANAGER


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _relative_errors(truth: np.ndarray, pred: np.ndarray, base: np.ndarray, columns: list[str]) -> dict[str, Any]:
    """MAE / RMSE of the model and of the baseline, per column and averaged (as in backtest_forecast)."""
    from .tools import _errors  # noqa: PLC0415

    return _errors(truth, pred, base, columns)


def residual_levels() -> list[float]:
    """Quantile levels of the validation errors stored with a trained model (every interval's bounds)."""
    from .tools import INTERVAL_LEVELS, interval_quantiles  # noqa: PLC0415

    return sorted({q for level in INTERVAL_LEVELS for q in interval_quantiles(level)})


def _identity(request: dict[str, Any]) -> dict[str, Any]:
    """The fields of a request that define "the same training" (missing ones as ``None``)."""
    return {k: request.get(k) for k in _IDENTITY_FIELDS}


def _train(job: TrainingJob, cancel: threading.Event, update) -> dict[str, Any]:
    """Run one training (or update) job; return the summary stored as ``job.result``."""
    import torch  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    from ..interfaces.forecasting import ForecastInput, TrainingConfig  # noqa: PLC0415
    from ..models import create_model, get_config_class  # noqa: PLC0415
    from .tools import _device, _load_series, _season_length, data_dir  # noqa: PLC0415

    req = job.request
    base = load_meta(req["base_model_id"]) if req.get("base_model_id") else None
    data = _load_series(req["path"], None, req["columns"], req["timestamp_column"], req["fill_missing"])
    values, cols = data["values"].astype(np.float32), data["columns"]
    horizon, context, n_val = req["horizon"], req["context_length"], req["validation_steps"]
    n_train = len(values) - n_val
    n_windows_train = n_train - context - horizon + 1
    if n_windows_train < 1:
        raise _error(
            f"Cannot train {job.model}",
            f"{len(values)} observations leave {n_train} for training after holding out {n_val}, fewer than "
            f"context_length + horizon = {context + horizon}",
            "use a shorter context_length or horizon, or a longer history",
        )

    if base is None:
        # Scaler fitted on the training part only (no look-ahead).
        mean = values[:n_train].mean(axis=0)
        std = values[:n_train].std(axis=0) + 1e-8
        config, config_kwargs, label_len = build_config(job.model, len(cols), context, horizon, req["config"])
    else:
        # An update keeps the scaler and the configuration the weights were trained with.
        mean = np.asarray(base["scaler"]["mean"], dtype=np.float32)
        std = np.asarray(base["scaler"]["std"], dtype=np.float32)
        config_kwargs, label_len = base["config"], base["label_len"]
        config = get_config_class(job.model)(**config_kwargs)
    scaled = (values - mean) / std
    marks = _marks(data["timestamps"], data["frequency"], len(values), horizon)

    device = _device()
    torch.manual_seed(req["seed"])
    np.random.seed(req["seed"])
    model = create_model(job.model, config=config)
    if base is not None:
        model.load_state_dict(torch.load(trained_dir() / base["model_id"] / "weights.pt", map_location="cpu",
                                         weights_only=True))
    model = model.to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    optimizer = model._build_default_optimizer(TrainingConfig(lr=req["learning_rate"], device=device))
    loss_fn = nn.MSELoss()

    train_starts = list(range(0, n_windows_train))
    # Validation windows: targets inside the held-out part, contexts may reach back into training.
    val_starts = list(range(n_train - context, len(values) - context - horizon + 1))
    rng = np.random.default_rng(req["seed"])
    batch = req["batch_size"]
    season = _season_length(data["frequency"])

    def validation_loss() -> float:
        """Mean loss over the validation windows (scaled values)."""
        with torch.no_grad():
            return float(np.mean([
                float(model.eval_step(_windows(scaled, marks, val_starts[i:i + batch], context, horizon, label_len),
                                      loss_fn, device=device)[0])
                for i in range(0, len(val_starts), batch)
            ]))

    def holdout_errors() -> dict[str, Any]:
        """Score the held-out part like backtest_forecast: non-overlapping blocks of ``horizon``."""
        model.eval()
        truth, pred, base_pred = [], [], []
        with torch.no_grad():
            for k in range(max(1, n_val // horizon), 0, -1):
                cut = len(values) - k * horizon
                fi = ForecastInput(
                    x=torch.as_tensor(scaled[None, cut - context:cut], dtype=torch.float32),
                    x_mark=torch.as_tensor(marks[None, cut - context:cut]),
                    y_mark=torch.as_tensor(marks[None, cut - label_len:cut + horizon]),
                )
                pred.append(model.predict(fi, device=device).prediction[0].cpu().numpy() * std + mean)
                truth.append(values[cut:cut + horizon])
                last_season = values[:cut][-season:]
                base_pred.append(np.vstack([last_season] * math.ceil(horizon / season))[:horizon])
        return _relative_errors(np.vstack(truth), np.vstack(pred), np.vstack(base_pred), cols)

    deadline = time.time() + 60 * req["max_minutes"]
    best = (math.inf, None, 0)
    errors_before = None
    if base is not None:
        # The previous model is the starting point: an update is kept only if it improves on it.
        errors_before = holdout_errors()
        best = (validation_loss(), copy.deepcopy(model.state_dict()), 0)
    stop_reason = "reached max epochs"

    for epoch in range(1, req["epochs"] + 1):
        t0 = time.time()
        update(job, message=f"epoch {epoch}/{req['epochs']}")
        model.train()
        rng.shuffle(train_starts)
        losses = []
        for i in range(0, len(train_starts), batch):
            if cancel.is_set():
                raise _Cancelled()
            b = _windows(scaled, marks, train_starts[i:i + batch], context, horizon, label_len)
            losses.append(float(model.train_step(b, optimizer, loss_fn, device=device)))
        train_loss, val_loss = float(np.mean(losses)), validation_loss()
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            raise _error(
                f"Training {job.model} diverged",
                f"the loss became non-finite at epoch {epoch} (train {train_loss}, validation {val_loss})",
                "lower learning_rate (e.g. 1e-4) or try another model",
            )
        entry = {"epoch": epoch, "train_loss": round(train_loss, 6), "val_loss": round(val_loss, 6),
                 "seconds": round(time.time() - t0, 2)}
        update(job, epoch=epoch, history=job.history + [entry])
        if val_loss < best[0]:
            best = (val_loss, copy.deepcopy(model.state_dict()), epoch)
        elif epoch - best[2] >= _PATIENCE:
            stop_reason = f"early stopping: no validation improvement for {_PATIENCE} epochs"
            break
        if time.time() > deadline:
            stop_reason = f"time limit of {req['max_minutes']} minutes"
            break
    if base is not None and best[2] == 0:
        stop_reason += "; no epoch improved on the previous model, so the new model keeps its weights"

    model.load_state_dict(best[1])
    model.eval()
    errors = holdout_errors()

    # Prediction intervals: errors of every validation window (stride 1), as
    # quantiles per step and series, in the original units.
    window_errors = []
    with torch.no_grad():
        for i in range(0, len(val_starts), batch):
            starts = val_starts[i:i + batch]
            b = _windows(scaled, marks, starts, context, horizon, label_len)
            p = model.predict(ForecastInput(x=b["x"], x_mark=b["x_mark"], y_mark=b["y_mark"]),
                              device=device).prediction.cpu().numpy() * std + mean
            truth = np.stack([values[s + context:s + context + horizon] for s in starts])
            window_errors.append(truth - p)
    levels = residual_levels()
    error_quantiles = np.quantile(np.concatenate(window_errors), levels, axis=0)  # (Q, horizon, C)

    out_dir = data_dir() / TRAINED_SUBDIR / job.job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "weights.pt")
    np.save(out_dir / RESIDUALS_FILE, error_quantiles.astype(np.float32), allow_pickle=False)
    trained_until = str(data["timestamps"][-1].isoformat()) if data["timestamps"] is not None else None
    meta = {
        "model_id": job.job_id,
        "model": job.model,
        "config": config_kwargs,
        "columns": cols,
        "horizon": horizon,
        "context_length": context,
        "label_len": label_len,
        "frequency": data["frequency"],
        "scaler": {"mean": mean.tolist(), "std": std.tolist()},
        "trained_on": {"path": req["path"], "rows": len(values), "validation_steps": n_val,
                       "data_until": trained_until},
        "request": _identity(req) | {"timestamp_column": req["timestamp_column"]},
        "validation": {"errors": errors, "baseline": f"seasonal naive with season {season}",
                       "blocks": max(1, n_val // horizon)},
        "intervals": {"levels": levels, "n_windows": len(val_starts), "file": RESIDUALS_FILE},
        "updated_from": base["model_id"] if base is not None else None,
        "validation_before_update": errors_before,
        "best_epoch": best[2],
        "stopped": stop_reason,
        "history": job.history,
        "parameters": n_params,
        "device": device,
        "library_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    result = {
        "model_id": job.job_id,
        "validation_errors": errors,
        "best_epoch": best[2],
        "stopped": stop_reason,
        "parameters": n_params,
        "saved_to": f"{TRAINED_SUBDIR}/{job.job_id}",
    }
    if base is not None:
        before, after = errors_before.get("mean_relative_mae"), errors.get("mean_relative_mae")
        result["updated_from"] = base["model_id"]
        result["validation_errors_before_update"] = errors_before
        result["update_verdict"] = (
            f"validation mean_relative_mae {before} before the update, {after} after"
            + ("" if before is None or after is None else
               ": the update improved the model" if after < before else
               ": the update did not improve the model; the previous model stays available")
        )
    return result


# ---------------------------------------------------------------------------
# Trained models
# ---------------------------------------------------------------------------


def trained_dir() -> Path:
    """Directory where trained models are stored (inside the data directory)."""
    from .tools import data_dir  # noqa: PLC0415

    return data_dir() / TRAINED_SUBDIR


def is_trained_model_id(name: str) -> bool:
    """Return ``True`` if ``name`` looks like a trained-model id (``<model>-YYYYmmdd-HHMMSS``)."""
    return bool(_MODEL_ID_RE.match(name or ""))


def load_meta(model_id: str) -> dict[str, Any]:
    """Return the metadata of a trained model.

    Raises:
        AgentToolError: If no trained model has that id.
    """
    path = trained_dir() / model_id / "meta.json"
    if not is_trained_model_id(model_id) or not path.is_file():
        available = sorted(p.name for p in trained_dir().glob("*") if (p / "meta.json").is_file()) \
            if trained_dir().is_dir() else []
        raise _error(
            f"Unknown trained model {model_id!r}",
            "no trained model with that id is stored in the data directory",
            f"use one of {available}" if available else "train one with train_model first",
        )
    return json.loads(path.read_text(encoding="utf-8"))


_LOADED: dict[str, Any] = {}


def load_trained(model_id: str, device: str):
    """Rebuild a trained model and load its weights (cached per id).

    Returns:
        ``(model, meta)`` with the model in eval mode on ``device``.
    """
    import torch  # noqa: PLC0415

    from ..models import create_model, get_config_class  # noqa: PLC0415

    meta = load_meta(model_id)
    if model_id not in _LOADED:
        model = create_model(meta["model"], config=get_config_class(meta["model"])(**meta["config"]))
        state = torch.load(trained_dir() / model_id / "weights.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        _LOADED[model_id] = model.eval()
    return _LOADED[model_id].to(device), meta


def trained_interval(model_id: str, meta: dict[str, Any], forecast: np.ndarray, level: int
                     ) -> tuple[np.ndarray, np.ndarray, str]:
    """Prediction interval of a trained model's forecast, from its validation errors.

    The bounds are the forecast plus the quantiles of the errors the model made
    on its validation windows at the same step and series.

    Args:
        model_id: Trained model id.
        meta: Its metadata.
        forecast: Its forecast ``(horizon, C)``.
        level: Interval level in percent.

    Returns:
        ``(lower, upper, method)``.

    Raises:
        AgentToolError: The model has no stored errors (trained before this
            feature), or too few validation windows for that level.
    """
    from .tools import INTERVAL_LEVELS, interval_quantiles  # noqa: PLC0415

    info = meta.get("intervals")
    if not info:
        raise _error(
            f"{model_id} gives no prediction intervals",
            "it was trained before trained models stored their validation errors",
            f"update it with update_trained_model(model_id='{model_id}', ...) or train it again",
        )
    n = info["n_windows"]
    lo, hi = interval_quantiles(level)
    if n * lo < 1:
        possible = [lv for lv in INTERVAL_LEVELS if n * interval_quantiles(lv)[0] >= 1]
        raise _error(
            f"Cannot give a {level}% interval with {model_id}",
            f"it is estimated from {n} validation windows; each {lo:.1%} tail needs at least "
            f"{math.ceil(1 / lo)} of them",
            (f"use interval_level in {possible}, or " if possible else "")
            + f"train with validation_steps >= horizon + {math.ceil(1 / lo) - 1}",
        )
    quantiles = np.load(trained_dir() / model_id / info["file"], allow_pickle=False)  # (Q, horizon, C)
    levels = [round(float(v), 6) for v in info["levels"]]
    method = (f"from the errors of {n} validation windows (approximate: those windows also chose when to stop "
              "training)")
    return forecast + quantiles[levels.index(lo)], forecast + quantiles[levels.index(hi)], method


def new_job_id(key: str) -> str:
    """Return a fresh job / trained-model id for ``key``."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    base = f"{key}-{stamp}"
    job_id, n = base, 1
    while job_id in manager().jobs or (trained_dir() / job_id).exists():
        n += 1
        job_id = f"{base}-{n}"
    return job_id


def validate_request(model: str, horizon: int, epochs: int, max_minutes: float, batch_size: int,
                     learning_rate: float, context_length: int | None, validation_steps: int | None) -> str:
    """Check a training request; return the canonical model key.

    Raises:
        AgentToolError: Unknown or untrainable model, or a value out of range.
    """
    from .tools import _check_horizon, _unknown_model  # noqa: PLC0415

    try:
        key = resolve_model_name(model)
    except KeyError as exc:
        raise _unknown_model(model) from exc
    supported, reason = training_support(key)
    if not supported:
        raise _error(f"Cannot train {key}", reason,
                     "pick a model whose recommend_models entry has needs_training=true and can_train_here=true")
    _check_horizon(horizon, 1)
    for name, value, lo, hi in (("epochs", epochs, 1, TRAINING_LIMITS["max_epochs"]),
                                ("max_minutes", max_minutes, 0.1, TRAINING_LIMITS["max_minutes"]),
                                ("batch_size", batch_size, 1, TRAINING_LIMITS["max_batch_size"])):
        if not lo <= value <= hi:
            raise _error(f"Invalid {name} {value}", f"it must be between {lo} and {hi}", f"pass a {name} in that range")
    if not 0 < learning_rate <= 0.1:
        raise _error(f"Invalid learning_rate {learning_rate}", "it must be in (0, 0.1]", "use 1e-3 or 1e-4")
    if context_length is not None and context_length < 8:
        raise _error(f"Invalid context_length {context_length}", "it must be at least 8",
                     "omit it to use 96 steps (valid for every model)")
    if validation_steps is not None and validation_steps < horizon:
        raise _error(f"Invalid validation_steps {validation_steps}", f"it must be at least the horizon ({horizon})",
                     "omit it to hold out 2 x horizon points")
    return key


# ---------------------------------------------------------------------------
# Storage and warnings (nothing is ever deleted automatically)
# ---------------------------------------------------------------------------


def _dir_bytes(path: Path) -> int:
    """Total size of the files under ``path``."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def stored_models() -> list[dict[str, Any]]:
    """Metadata of every stored trained model, each with its ``size_bytes``."""
    root = trained_dir()
    out = []
    for meta_file in sorted(root.glob("*/meta.json")) if root.is_dir() else []:
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue  # a model being written, or a damaged one: not counted
        meta["size_bytes"] = _dir_bytes(meta_file.parent)
        out.append(meta)
    return out


def storage_summary() -> dict[str, Any]:
    """Count and size of the stored trained models, and the free disk space."""
    import shutil  # noqa: PLC0415

    from .tools import data_dir  # noqa: PLC0415

    models = stored_models()
    return {
        "trained_models": len(models),
        "trained_models_mb": round(sum(m["size_bytes"] for m in models) / 1e6, 1),
        "disk_free_gb": round(shutil.disk_usage(data_dir()).free / 1e9, 2),
    }


def training_warnings(key: str, request: dict[str, Any], data: dict[str, Any], n_params: int) -> list[str]:
    """Reasons to check with the user before training (empty when there are none).

    * an identical training (same model, data and hyperparameters) already
      exists or is queued: it would give the same result;
    * trained models for the same columns and horizon already exist: one may do;
    * many models are stored, or the disk is short of space for the new weights.

    Nothing is deleted: the warnings only inform the decision.
    """
    from .tools import safe_label  # noqa: PLC0415

    warnings: list[str] = []
    wanted = _identity(request)
    rows = len(data["values"])
    until = str(data["timestamps"][-1].isoformat()) if data["timestamps"] is not None else None
    models = stored_models()

    same = [m for m in models if m.get("model") == key and _identity(m.get("request", {})) == wanted
            and m["trained_on"]["rows"] == rows and m["trained_on"]["data_until"] == until]
    if same:
        warnings.append(
            f"an identical training already exists: {[m['model_id'] for m in same]} (same model, data and "
            "hyperparameters); training again would give the same model. Forecast with it instead, or change "
            "a hyperparameter or the seed"
        )
    running = [j.job_id for j in manager().jobs.values()
               if j.model == key and j.state in ("queued", "running")
               and _identity(j.request) == wanted]
    if running:
        warnings.append(f"an identical training is already queued or running: {running}")

    base_id = request.get("base_model_id")
    if base_id:
        # An update needs data the model has not seen.
        base = load_meta(base_id)
        old_until, old_rows = base["trained_on"]["data_until"], base["trained_on"]["rows"]
        if (until is not None and old_until is not None and until <= old_until) or (until is None and rows <= old_rows):
            warnings.append(
                f"the data ends where {base_id}'s training data ended ({old_until or f'{old_rows} rows'}): the update "
                "would see nothing new. Add the newer observations to the file first"
            )
    similar = [m for m in models if m["columns"] == request["columns"] and m["horizon"] == request["horizon"]
               and m not in same]
    if similar and not base_id:
        best = min(similar, key=lambda m: m["validation"]["errors"].get("mean_relative_mae") or math.inf)
        warnings.append(
            f"{len(similar)} trained model(s) already forecast these columns "
            f"({[safe_label(c) for c in request['columns']][:5]}) {request['horizon']} steps ahead; the best is "
            f"{best['model_id']} (validation mean_relative_mae "
            f"{best['validation']['errors'].get('mean_relative_mae')}). A new model may not be needed: forecast "
            "with it, or update it with update_trained_model if the data has grown"
        )

    summary = storage_summary()
    if (summary["trained_models"] >= STORAGE_WARNINGS["many_models"]
            or summary["trained_models_mb"] / 1e3 >= STORAGE_WARNINGS["many_gigabytes"]):
        warnings.append(
            f"{summary['trained_models']} trained models are stored ({summary['trained_models_mb']} MB) in "
            f"{TRAINED_SUBDIR}/; consider reusing one (list_trained_models) or asking the user to remove old ones"
        )
    need_gb = max(STORAGE_WARNINGS["min_free_gigabytes"], 10 * n_params * 4 / 1e9)
    if summary["disk_free_gb"] < need_gb:
        warnings.append(
            f"only {summary['disk_free_gb']} GB free on the disk of the data directory; the new weights need "
            f"about {n_params * 4 / 1e6:.1f} MB and saving them may fail"
        )
    return warnings
