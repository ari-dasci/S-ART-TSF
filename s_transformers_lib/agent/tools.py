"""Agent tools: the functions behind the MCP server, usable from plain Python too.

Each tool takes and returns JSON-friendly values (numbers, strings, lists,
dicts), never tensors, so a language model can call it through function
calling. The MCP server (:mod:`s_transformers_lib.agent.mcp_server`) is a thin
layer over these functions; they have no dependency on ``mcp`` and can be
tested, or called by another agent framework, directly.

Design rules, kept on purpose:

* **Pretrained models only.** ``forecast_series`` and ``backtest_forecast`` run
  zero-shot foundation models. A model that must be trained first is refused
  with an explanation: an untrained network returns meaningless numbers, and an
  agent ignores warnings more easily than errors. Training goes through the
  Python API (``create_model(...).fit(...)``).
* **Data stays local.** CSV files are read from one directory
  (``STLIB_MCP_DATA_DIR``, default: the current working directory); paths that
  leave it are rejected. Tools return metadata, errors and forecasts, never the
  input data.
* **Bounded inputs and outputs.** Horizon, number of columns, history length and
  output size have hard limits (:data:`LIMITS`).
* **Actionable errors.** Every refusal raises :class:`AgentToolError` with a
  message that says what to do instead.
"""

from __future__ import annotations

import itertools
import math
import os
import re
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..availability import check_availability
from ..interfaces.capabilities import capabilities, load_capabilities
from ..model_cards import describe_model as _describe_model
from ..model_cards import load_model_docs
from ..models.registry import resolve_model_name
from ..selection import TaskDescriptor
from ..selection import recommend_models as _recommend_models

#: Hard limits on what one tool call may ask for.
LIMITS: dict[str, int] = {
    "max_horizon": 1024,
    "max_columns": 64,
    "min_history": 16,
    "max_output_values": 20_000,  # horizon x columns
    "max_csv_megabytes": 200,
    "max_backtest_windows": 5,
}

#: The tools exposed by the MCP server, in workflow order.
TOOL_NAMES: tuple[str, ...] = (
    "list_models",
    "describe_model",
    "recommend_models",
    "inspect_csv",
    "backtest_forecast",
    "forecast_series",
)

#: Environment variable naming the only directory the tools may read.
DATA_DIR_ENV = "STLIB_MCP_DATA_DIR"
#: Sub-directory of the data directory where ``forecast_series`` saves files.
FORECASTS_SUBDIR = "forecasts"

# Pandas frequency prefix -> seasonal period used by the seasonal-naive baseline.
_SEASON_BY_FREQ = {"min": 60, "T": 60, "h": 24, "H": 24, "D": 7, "B": 5, "W": 52, "M": 12, "MS": 12, "ME": 12,
                   "Q": 4, "QS": 4, "QE": 4}


class AgentToolError(ValueError):
    """A tool call that cannot be served. The message says what to do instead."""


# ---------------------------------------------------------------------------
# Paths and data loading
# ---------------------------------------------------------------------------


def data_dir() -> Path:
    """Return the directory the tools may read (``STLIB_MCP_DATA_DIR`` or the CWD)."""
    return Path(os.environ.get(DATA_DIR_ENV) or os.getcwd()).expanduser().resolve()


def _resolve_csv(path: str) -> Path:
    """Resolve ``path`` inside :func:`data_dir` and check it is a readable CSV.

    Raises:
        AgentToolError: If the path leaves the data directory, does not exist,
            is not a ``.csv`` file or is too large.
    """
    root = data_dir()
    candidate = (root / path).resolve()
    if candidate != root and root not in candidate.parents:
        raise AgentToolError(
            f"{path!r} is outside the data directory {root}. Pass a path relative to it "
            f"(the server only reads files under {DATA_DIR_ENV})."
        )
    if not candidate.is_file():
        found = itertools.islice(root.rglob("*.csv"), 200)  # bounded walk of the data directory
        available = sorted(p.relative_to(root).as_posix() for p in found)[:20]
        raise AgentToolError(f"File {path!r} not found in {root}. CSV files available: {available}")
    if candidate.suffix.lower() != ".csv":
        raise AgentToolError(f"{path!r} is not a .csv file; only CSV files are supported.")
    size_mb = candidate.stat().st_size / 1e6
    if size_mb > LIMITS["max_csv_megabytes"]:
        raise AgentToolError(f"{path!r} is {size_mb:.0f} MB; the limit is {LIMITS['max_csv_megabytes']} MB.")
    return candidate


def _read_csv(path: str):
    """Read a CSV from the data directory into a pandas DataFrame."""
    import pandas as pd  # noqa: PLC0415

    file = _resolve_csv(path)
    try:
        return pd.read_csv(file)
    except Exception as exc:  # malformed file: tell the agent, do not crash the server
        raise AgentToolError(f"Could not parse {path!r} as CSV: {exc}") from exc


def _detect_timestamp_column(df) -> str | None:
    """Return the first non-numeric column that parses as dates (>= 90% of rows), if any."""
    import pandas as pd  # noqa: PLC0415

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        parsed = pd.to_datetime(df[col], errors="coerce")
        if len(df) and parsed.notna().mean() >= 0.9:
            return str(col)
    return None


def _infer_frequency(timestamps) -> str | None:
    """Infer the pandas frequency of a datetime series (``None`` if irregular)."""
    import pandas as pd  # noqa: PLC0415

    ts = pd.DatetimeIndex(timestamps.dropna())
    if len(ts) < 3:
        return None
    try:
        return pd.infer_freq(ts[-min(len(ts), 500):])
    except (TypeError, ValueError):
        return None


def _season_length(freq: str | None) -> int:
    """Seasonal period for a pandas frequency string (1 = plain naive)."""
    if not freq:
        return 1
    base = re.sub(r"^[0-9]+", "", freq).split("-")[0]
    return _SEASON_BY_FREQ.get(base, _SEASON_BY_FREQ.get(base[:1], 1))


def _select_columns(df, columns: list[str] | None, timestamp_column: str | None) -> list[str]:
    """Validate the requested columns (default: every numeric column but the timestamp)."""
    import pandas as pd  # noqa: PLC0415

    numeric = [str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and str(c) != timestamp_column]
    if not columns:
        if not numeric:
            raise AgentToolError(f"No numeric columns to forecast. Columns: {list(map(str, df.columns))}")
        columns = numeric
    unknown = [c for c in columns if c not in df.columns]
    if unknown:
        raise AgentToolError(f"Column(s) {unknown} not found. Numeric columns available: {numeric}")
    not_numeric = [c for c in columns if c not in numeric]
    if not_numeric:
        raise AgentToolError(f"Column(s) {not_numeric} are not numeric. Numeric columns available: {numeric}")
    if len(columns) > LIMITS["max_columns"]:
        raise AgentToolError(f"{len(columns)} columns requested; the limit is {LIMITS['max_columns']}.")
    return list(columns)


def _fill_missing(values: np.ndarray, columns: list[str], fill_missing: str) -> tuple[np.ndarray, list[str]]:
    """Fill NaNs per column (``linear``/``ffill``) or refuse them (``error``)."""
    import pandas as pd  # noqa: PLC0415

    notes: list[str] = []
    n_missing = np.isnan(values).sum(axis=0)
    if not n_missing.any():
        return values, notes
    missing = {c: int(n) for c, n in zip(columns, n_missing) if n}
    if fill_missing == "error":
        raise AgentToolError(f"Missing values {missing}. Call again with fill_missing='linear' or 'ffill'.")
    if fill_missing not in ("linear", "ffill"):
        raise AgentToolError("fill_missing must be 'linear', 'ffill' or 'error'.")
    frame = pd.DataFrame(values, columns=columns)
    frame = frame.interpolate(limit_direction="both") if fill_missing == "linear" else frame.ffill().bfill()
    if frame.isna().any().any():
        raise AgentToolError(f"Column(s) {[c for c in columns if frame[c].isna().all()]} contain no values at all.")
    notes.append(f"filled {sum(missing.values())} missing value(s) with {fill_missing}: {missing}")
    return frame.to_numpy(dtype=np.float64), notes


def _load_series(
    path: str | None,
    series: dict[str, list[float]] | None,
    columns: list[str] | None,
    timestamp_column: str | None,
    fill_missing: str,
) -> dict[str, Any]:
    """Load the history to forecast from a CSV in the data directory or from inline lists.

    Returns:
        ``values`` (``(T, C)`` float64), ``columns``, ``timestamps`` (pandas
        DatetimeIndex or ``None``), ``frequency`` and ``notes``.
    """
    import pandas as pd  # noqa: PLC0415

    if (path is None) == (series is None):
        raise AgentToolError("Pass exactly one of `path` (a CSV in the data directory) or `series` (inline lists).")

    timestamps = None
    if series is not None:
        if not isinstance(series, dict) or not series:
            raise AgentToolError("`series` must be a non-empty object {column_name: [numbers, ...]}.")
        lengths = {len(v) for v in series.values()}
        if len(lengths) != 1:
            raise AgentToolError("All lists in `series` must have the same length.")
        try:
            df = pd.DataFrame({str(k): pd.to_numeric(pd.Series(v), errors="raise") for k, v in series.items()})
        except (TypeError, ValueError) as exc:
            raise AgentToolError(f"`series` must contain numbers only: {exc}") from exc
        cols = _select_columns(df, columns, None)
    else:
        df = _read_csv(path)
        if timestamp_column is None:
            timestamp_column = _detect_timestamp_column(df)
        elif timestamp_column not in df.columns:
            raise AgentToolError(f"timestamp_column {timestamp_column!r} not found. Columns: {list(map(str, df.columns))}")
        cols = _select_columns(df, columns, timestamp_column)
        if timestamp_column is not None:
            timestamps = pd.DatetimeIndex(pd.to_datetime(df[timestamp_column], errors="coerce"))
            if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
                raise AgentToolError(
                    f"timestamp_column {timestamp_column!r} has unparseable or unsorted dates; sort the file by date first."
                )

    values = df[cols].to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise AgentToolError("The series contain infinite values; remove them first.")
    values, notes = _fill_missing(values, cols, fill_missing)
    if len(values) < LIMITS["min_history"]:
        raise AgentToolError(f"Only {len(values)} observations; at least {LIMITS['min_history']} are needed.")
    return {
        "values": values,
        "columns": cols,
        "timestamps": timestamps,
        "frequency": _infer_frequency(timestamps) if timestamps is not None else None,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Pretrained inference
# ---------------------------------------------------------------------------

# Loaded wrappers, reused between calls (loading a pipeline costs seconds).
_MODEL_CACHE: "OrderedDict[tuple[str, int, int, int], Any]" = OrderedDict()
_MODEL_CACHE_SIZE = 4
# Agents may call tools in parallel; loading and running models is serialised.
_INFERENCE_LOCK = threading.Lock()


def _device() -> str:
    """Device for inference: ``STLIB_MCP_DEVICE`` if set, else CUDA when available, else CPU."""
    forced = os.environ.get("STLIB_MCP_DEVICE")
    if forced:
        return forced
    import torch  # noqa: PLC0415

    return "cuda" if torch.cuda.is_available() else "cpu"


def _require_pretrained(model: str) -> str:
    """Resolve ``model`` and check it can forecast zero-shot here.

    Raises:
        AgentToolError: Unknown name, a model that needs training, or a
            pretrained model whose packages, Python or weights are missing.
    """
    try:
        key = resolve_model_name(model)
    except KeyError as exc:
        raise AgentToolError(str(exc.args[0])) from exc
    if not capabilities(key).is_pretrained_zeroshot:
        ready = [n for n, c in sorted(load_capabilities().items())
                 if c.is_pretrained_zeroshot and check_availability(n).can_forecast_zero_shot]
        raise AgentToolError(
            f"{key} must be trained on your data before it can forecast (an untrained model returns "
            f"meaningless numbers), and this server does not train models. Use a pretrained model "
            f"available here: {ready}. To train {key}, use the Python API: create_model('{key}', ...).fit(...)."
        )
    availability = check_availability(key)
    if not availability.can_forecast_zero_shot:
        raise AgentToolError(f"{key} cannot run here: {'; '.join(availability.reasons)}")
    return key


def _context_length(key: str, n_obs: int, requested: int | None) -> int:
    """Number of most recent observations given to the model.

    The default is as much history as the checkpoint accepts
    (``max_context_length`` in its requirements) or, when that is not
    documented, the context length of the model's default config.
    """
    from ..models import get_config_class  # noqa: PLC0415

    limit = load_model_docs().get(key, {}).get("requirements", {}).get("max_context_length")
    if not limit:
        limit = int(getattr(get_config_class(key)(), "seq_len", 512))
    if requested is not None:
        if requested < LIMITS["min_history"]:
            raise AgentToolError(f"context_length must be at least {LIMITS['min_history']}.")
        return min(requested, n_obs, limit)
    return min(n_obs, limit)


def _get_model(key: str, horizon: int, n_channels: int, context: int):
    """Return a (cached) pretrained wrapper configured for this call."""
    from ..models import create_model, get_config_class  # noqa: PLC0415

    cache_key = (key, horizon, n_channels, context)
    if cache_key in _MODEL_CACHE:
        _MODEL_CACHE.move_to_end(cache_key)
        return _MODEL_CACHE[cache_key]
    fields = set(getattr(get_config_class(key), "__dataclass_fields__", {}))
    wanted = {"seq_len": context, "pred_len": horizon, "enc_in": n_channels, "c_out": n_channels}
    model = create_model(key, config={k: v for k, v in wanted.items() if k in fields})
    model.eval()
    _MODEL_CACHE[cache_key] = model
    while len(_MODEL_CACHE) > _MODEL_CACHE_SIZE:
        _MODEL_CACHE.popitem(last=False)
    return model


def _predict(key: str, history: np.ndarray, horizon: int, context: int) -> tuple[np.ndarray, str]:
    """Forecast ``horizon`` steps from the last ``context`` rows of ``history`` ``(T, C)``.

    Returns:
        ``(forecast (horizon, C), device)`` in the original units (no scaling:
        the pretrained wrappers normalise internally).
    """
    import torch  # noqa: PLC0415

    from ..interfaces.forecasting import ForecastInput  # noqa: PLC0415

    device = _device()
    x = torch.tensor(history[-context:][None], dtype=torch.float32)  # (1, context, C)
    with _INFERENCE_LOCK, torch.no_grad():
        model = _get_model(key, horizon, history.shape[1], context)
        try:
            pred = model.predict(ForecastInput(x=x), device=device).prediction[0].cpu().numpy()
        except ImportError as exc:
            # The package was found but does not load (e.g. incompatible versions).
            raise AgentToolError(
                f"{key} could not load its runtime packages ({exc}). Reinstall them with "
                "pip install 's-transformers-lib[pretrained]', or use another pretrained model."
            ) from exc
    if pred.shape != (horizon, history.shape[1]) or not np.isfinite(pred).all():
        raise AgentToolError(f"{key} returned an invalid forecast (shape {pred.shape}); try another model.")
    return pred.astype(np.float64), device


def _check_horizon(horizon: int, n_columns: int) -> None:
    """Validate the horizon against :data:`LIMITS`."""
    if not isinstance(horizon, int) or horizon < 1 or horizon > LIMITS["max_horizon"]:
        raise AgentToolError(f"horizon must be an integer between 1 and {LIMITS['max_horizon']}.")
    if horizon * n_columns > LIMITS["max_output_values"]:
        raise AgentToolError(
            f"horizon x columns = {horizon * n_columns} exceeds {LIMITS['max_output_values']}; "
            "forecast fewer columns or a shorter horizon."
        )


def _round(values: np.ndarray) -> list[float]:
    """Round to 6 significant digits so results stay compact."""
    return [float(f"{v:.6g}") for v in values]


def _provenance(key: str, device: str, context: int) -> dict[str, Any]:
    """Where a forecast came from: library version, checkpoint, device, context, time."""
    weights = load_model_docs().get(key, {}).get("requirements", {}).get("weights", [])
    return {
        "library": "s-transformers-lib",
        "library_version": __version__,
        "model": key,
        "weights": weights,
        "device": device,
        "context_length": context,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# The tools
# ---------------------------------------------------------------------------


def list_models(pretrained_only: bool = False) -> dict[str, Any]:
    """List the library's models with what each one is and whether it can forecast here.

    Args:
        pretrained_only: Only list pretrained models (the ones the forecasting
            tools can run).

    Returns:
        ``{"count", "models": [{name, family, summary, is_pretrained_zeroshot,
        needs_training, can_forecast_here}], "note"}``. ``can_forecast_here`` is
        only ``True`` for pretrained models whose packages and weights are present.
    """
    docs = load_model_docs()
    models = []
    for name, caps in sorted(load_capabilities().items()):
        if pretrained_only and not caps.is_pretrained_zeroshot:
            continue
        models.append({
            "name": name,
            "family": caps.family,
            "summary": docs.get(name, {}).get("summary", ""),
            "is_pretrained_zeroshot": caps.is_pretrained_zeroshot,
            "needs_training": not caps.is_pretrained_zeroshot,
            "can_forecast_here": caps.is_pretrained_zeroshot and check_availability(name).can_forecast_zero_shot,
        })
    return {
        "count": len(models),
        "models": models,
        "note": "forecast_series and backtest_forecast run pretrained models only; the others must be trained with the Python API.",
    }


def describe_model(name: str, include_config_schema: bool = False) -> dict[str, Any]:
    """Return the model card of one model, plus whether it can run here.

    Args:
        name: Model name or alias (``"Chronos-Bolt"`` works; typos get suggestions).
        include_config_schema: Also return the JSON Schema of the model's config
            (long; only useful to configure training through Python).

    Returns:
        The card: capabilities, summary, paper, selection hints, requirements,
        ``availability`` and, if requested, ``config_schema``.

    Raises:
        AgentToolError: If the name is unknown.
    """
    try:
        card = _describe_model(name, with_config_schema=include_config_schema).to_dict()
    except KeyError as exc:
        raise AgentToolError(str(exc.args[0])) from exc
    if not include_config_schema:
        card.pop("config_schema", None)
    card["availability"] = check_availability(card["name"]).to_dict()
    return card


def recommend_models(
    horizon: int,
    n_channels: int | None = None,
    univariate: bool = False,
    exogenous: bool = False,
    irregular: bool = False,
    zero_shot_only: bool = True,
    top_k: int = 5,
) -> dict[str, Any]:
    """Recommend models for a forecasting task, each with the reason.

    Args:
        horizon: Steps to forecast.
        n_channels: Number of series forecast together (1 = univariate).
        univariate: A single series is forecast.
        exogenous: External covariates must be used.
        irregular: Observations are irregularly spaced.
        zero_shot_only: Only pretrained models that can run here (default),
            the ones the forecasting tools accept.
        top_k: Maximum number of candidates (1-32).

    Returns:
        ``{"task", "candidates": [...], "how_to_choose"}``.
    """
    try:
        task = TaskDescriptor(horizon=horizon, n_channels=n_channels, univariate=univariate,
                              exogenous=exogenous, irregular=irregular, zero_shot_only=zero_shot_only)
    except ValueError as exc:
        raise AgentToolError(str(exc)) from exc
    candidates = _recommend_models(task, top_k=max(1, min(int(top_k), 32)), check_availability=zero_shot_only)
    return {
        "task": {"horizon": horizon, "n_channels": n_channels, "univariate": task.is_univariate,
                 "exogenous": exogenous, "irregular": irregular, "zero_shot_only": zero_shot_only},
        "candidates": candidates,
        "how_to_choose": "The order is not an accuracy ranking. Measure on the user's data with "
                         "backtest_forecast and pick the candidate with the lowest error.",
    }


def inspect_csv(path: str, timestamp_column: str | None = None) -> dict[str, Any]:
    """Describe a CSV file without returning its values.

    Args:
        path: CSV path relative to the data directory.
        timestamp_column: Date column; detected automatically when omitted.

    Returns:
        ``{"path", "n_rows", "columns": [{name, dtype, numeric, missing}],
        "numeric_columns", "timestamp_column", "start", "end", "frequency",
        "regular", "season_length"}``.
    """
    import pandas as pd  # noqa: PLC0415

    df = _read_csv(path)
    if timestamp_column is None:
        timestamp_column = _detect_timestamp_column(df)
    elif timestamp_column not in df.columns:
        raise AgentToolError(f"timestamp_column {timestamp_column!r} not found. Columns: {list(map(str, df.columns))}")
    columns = [
        {"name": str(c), "dtype": str(df[c].dtype), "numeric": bool(pd.api.types.is_numeric_dtype(df[c])),
         "missing": int(df[c].isna().sum())}
        for c in df.columns
    ]
    info: dict[str, Any] = {
        "path": path,
        "n_rows": int(len(df)),
        "columns": columns,
        "numeric_columns": [c["name"] for c in columns if c["numeric"] and c["name"] != timestamp_column],
        "timestamp_column": timestamp_column,
        "start": None, "end": None, "frequency": None, "regular": None, "season_length": None,
    }
    if timestamp_column is not None:
        ts = pd.to_datetime(df[timestamp_column], errors="coerce")
        freq = _infer_frequency(ts)
        info.update({
            "start": ts.min().isoformat() if ts.notna().any() else None,
            "end": ts.max().isoformat() if ts.notna().any() else None,
            "frequency": freq,
            "regular": freq is not None,
            "season_length": _season_length(freq),
        })
    return info


def _errors(actual: np.ndarray, forecast: np.ndarray, baseline: np.ndarray, columns: list[str]) -> dict[str, Any]:
    """MAE / RMSE of the model and of the baseline, per column and averaged."""
    out: dict[str, Any] = {"per_column": {}}
    for i, col in enumerate(columns):
        mae = float(np.mean(np.abs(actual[:, i] - forecast[:, i])))
        base = float(np.mean(np.abs(actual[:, i] - baseline[:, i])))
        out["per_column"][col] = {
            "mae": float(f"{mae:.6g}"),
            "rmse": float(f"{math.sqrt(np.mean((actual[:, i] - forecast[:, i]) ** 2)):.6g}"),
            "baseline_mae": float(f"{base:.6g}"),
            "relative_mae": float(f"{mae / base:.4g}") if base > 0 else None,
        }
    rel = [v["relative_mae"] for v in out["per_column"].values() if v["relative_mae"] is not None]
    out["mean_relative_mae"] = float(f"{np.mean(rel):.4g}") if rel else None
    return out


def backtest_forecast(
    model: str,
    path: str,
    horizon: int,
    columns: list[str] | None = None,
    timestamp_column: str | None = None,
    n_windows: int = 1,
    context_length: int | None = None,
    fill_missing: str = "linear",
) -> dict[str, Any]:
    """Measure how well a pretrained model forecasts the end of the user's own series.

    The last ``horizon`` points (or the last ``n_windows`` blocks of ``horizon``
    points) are hidden, forecast from the history before them, and compared with
    the truth and with a seasonal-naive baseline (the value one season earlier;
    the season comes from the detected frequency, e.g. 7 for daily data).
    ``relative_mae`` below 1 means the model beats the baseline.

    Args:
        model: Pretrained model name.
        path: CSV path relative to the data directory.
        horizon: Steps per hidden block (use the horizon you will forecast).
        columns: Numeric columns to evaluate (default: all numeric).
        timestamp_column: Date column; detected automatically when omitted.
        n_windows: Number of consecutive hidden blocks (1-5).
        context_length: History given to the model (default: as much as it accepts).
        fill_missing: ``"linear"`` (default), ``"ffill"`` or ``"error"``.

    Returns:
        ``{"model", "horizon", "n_windows", "errors", "baseline", "notes",
        "provenance"}``. No series values are returned.
    """
    key = _require_pretrained(model)
    if not 1 <= n_windows <= LIMITS["max_backtest_windows"]:
        raise AgentToolError(f"n_windows must be between 1 and {LIMITS['max_backtest_windows']}.")
    data = _load_series(path, None, columns, timestamp_column, fill_missing)
    values, cols = data["values"], data["columns"]
    _check_horizon(horizon, len(cols))
    season = _season_length(data["frequency"])
    needed = LIMITS["min_history"] + n_windows * horizon
    if len(values) < max(needed, season + n_windows * horizon):
        raise AgentToolError(
            f"{len(values)} observations are too few to hide {n_windows} x {horizon} points; "
            "use a shorter horizon or fewer windows."
        )
    actual, forecast, baseline = [], [], []
    device = "cpu"
    # One context length for every window (fixed by the shortest history), so
    # the same loaded model serves all of them.
    context = _context_length(key, len(values) - n_windows * horizon, context_length)
    for w in range(n_windows, 0, -1):
        cut = len(values) - w * horizon
        history = values[:cut]
        pred, device = _predict(key, history, horizon, context)
        forecast.append(pred)
        actual.append(values[cut:cut + horizon])
        # Seasonal naive: repeat the last observed season.
        last_season = history[-season:]
        baseline.append(np.vstack([last_season] * math.ceil(horizon / season))[:horizon])
    errors = _errors(np.vstack(actual), np.vstack(forecast), np.vstack(baseline), cols)
    return {
        "model": key,
        "horizon": horizon,
        "n_windows": n_windows,
        "columns": cols,
        "errors": errors,
        "baseline": f"seasonal naive with season {season}" + (" (plain naive: no frequency detected)" if season == 1 else ""),
        "notes": data["notes"],
        "provenance": _provenance(key, device, context),
    }


def forecast_series(
    model: str,
    horizon: int,
    path: str | None = None,
    series: dict[str, list[float]] | None = None,
    columns: list[str] | None = None,
    timestamp_column: str | None = None,
    context_length: int | None = None,
    fill_missing: str = "linear",
    save_as: str | None = None,
) -> dict[str, Any]:
    """Forecast the next ``horizon`` steps of one or more series with a pretrained model.

    Args:
        model: Pretrained model name (models that need training are refused).
        horizon: Steps to forecast (1-1024).
        path: CSV path relative to the data directory. Give this or ``series``.
        series: Inline data ``{column: [numbers]}`` (small inputs only).
        columns: Numeric columns to forecast (default: all numeric).
        timestamp_column: Date column; detected automatically when omitted.
        context_length: History given to the model (default: as much as it accepts).
        fill_missing: ``"linear"`` (default), ``"ffill"`` or ``"error"``.
        save_as: File name to save the forecast as CSV under ``forecasts/`` in
            the data directory (letters, digits, ``-``, ``_``, ``.``; ends in ``.csv``).

    Returns:
        ``{"model", "horizon", "columns", "timestamps", "forecast": {column:
        [values]}, "saved_to", "notes", "provenance"}``, values in the units of
        the input. ``timestamps`` are the future dates when a regular date
        column was found, else ``None``.
    """
    import pandas as pd  # noqa: PLC0415

    key = _require_pretrained(model)
    if save_as is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}\.csv", save_as):
        raise AgentToolError("save_as must be a plain file name ending in .csv (no folders), e.g. 'sales_forecast.csv'.")
    data = _load_series(path, series, columns, timestamp_column, fill_missing)
    values, cols = data["values"], data["columns"]
    _check_horizon(horizon, len(cols))
    context = _context_length(key, len(values), context_length)
    pred, device = _predict(key, values, horizon, context)

    notes = list(data["notes"])
    native = load_model_docs().get(key, {}).get("requirements", {}).get("native_prediction_length")
    if native and horizon > native:
        notes.append(f"horizon {horizon} exceeds {key}'s native {native} steps: the tail is extrapolated autoregressively.")
    future = None
    if data["timestamps"] is not None:
        if data["frequency"]:
            future = pd.date_range(data["timestamps"][-1], periods=horizon + 1, freq=data["frequency"])[1:]
        else:
            notes.append("the dates are irregular, so no future timestamps were generated.")

    saved_to = None
    if save_as is not None:
        out_dir = data_dir() / FORECASTS_SUBDIR
        out_dir.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(pred, columns=cols)
        frame.insert(0, "timestamp" if future is not None else "step",
                     [t.isoformat() for t in future] if future is not None else range(1, horizon + 1))
        frame.to_csv(out_dir / save_as, index=False)
        saved_to = f"{FORECASTS_SUBDIR}/{save_as}"

    return {
        "model": key,
        "horizon": horizon,
        "columns": cols,
        "timestamps": [t.isoformat() for t in future] if future is not None else None,
        "forecast": {c: _round(pred[:, i]) for i, c in enumerate(cols)},
        "saved_to": saved_to,
        "notes": notes,
        "provenance": _provenance(key, device, context),
    }
