"""Forecast charts for the agent tools.

One panel per series: the end of the history, the forecast and, when given,
the prediction interval as a shaded band. The chart is drawn by the library
(never by the language model) and saved as a PNG file. Needs ``matplotlib``
(part of the ``agent`` extra).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def history_points_to_plot(n_history: int, horizon: int, season: int) -> int:
    """How much history to draw: enough to see the pattern, not so much that the forecast is a sliver.

    Args:
        n_history: Observations available.
        horizon: Forecast steps.
        season: Season length (1 when unknown).

    Returns:
        ``min(n_history, max(3 * horizon, 4 * season, 48))``, at most 2000.
    """
    return min(n_history, max(3 * horizon, 4 * season, 48), 2000)


def plot_forecast(
    path: Path,
    history: np.ndarray,
    forecast: np.ndarray,
    labels: list[str],
    *,
    history_index: Any = None,
    future_index: Any = None,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    interval_level: int | None = None,
    title: str = "",
) -> Path:
    """Draw the end of the history and the forecast of each series and save a PNG.

    Args:
        path: Output file (``.png``).
        history: Recent observations ``(T, C)``.
        forecast: Forecast ``(H, C)``.
        labels: Series names (``C``), as shown to the user.
        history_index: Dates of the history (``T``), or ``None`` for step numbers.
        future_index: Dates of the forecast (``H``), or ``None`` for step numbers.
        lower: Lower bound of the prediction interval ``(H, C)``.
        upper: Upper bound ``(H, C)``.
        interval_level: Level of the interval in percent (for the legend).
        title: Figure title.

    Returns:
        ``path``.

    Raises:
        ImportError: ``matplotlib`` is not installed.
    """
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")  # files only: no display needed
    import matplotlib.pyplot as plt  # noqa: PLC0415

    n_series = forecast.shape[1]
    if history_index is None or future_index is None:
        # Step numbers: the history ends at 0 and the forecast covers 1..H.
        history_index = np.arange(-len(history) + 1, 1)
        future_index = np.arange(1, len(forecast) + 1)
    fig, axes = plt.subplots(n_series, 1, figsize=(10, 2.6 * n_series + 0.6), squeeze=False, sharex=True)
    for i, ax in enumerate(axes[:, 0]):
        ax.plot(history_index, history[:, i], color="#4d4d4d", linewidth=1.2, label="history")
        # Join the forecast to the last observation so the line is continuous.
        ax.plot([history_index[-1], future_index[0]], [history[-1, i], forecast[0, i]], color="#1f77b4",
                linewidth=1.4, linestyle=":")
        ax.plot(future_index, forecast[:, i], color="#1f77b4", linewidth=1.6, label="forecast")
        if lower is not None and upper is not None:
            ax.fill_between(future_index, lower[:, i], upper[:, i], color="#1f77b4", alpha=0.2, linewidth=0,
                            label=f"{interval_level}% interval" if interval_level else "interval")
        ax.axvline(history_index[-1], color="#999999", linewidth=0.8, linestyle="--")
        ax.set_title(labels[i] if len(labels[i]) <= 80 else labels[i][:79] + "…", fontsize=10, loc="left")
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(loc="upper left", fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
