"""Forecasting features of the agent tools: error measures, model comparison,
prediction intervals, charts and updating a trained model.

Pretrained models are replaced by a stand-in with known quantiles (no weights):
``chronos2`` repeats the last week (good on weekly data) and ``chronos_bolt``
forecasts the mean (worse). Trained models are real, trained for one epoch on
the CPU.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from s_transformers_lib.agent import tools
from s_transformers_lib.agent.tools import AgentToolError, compare_models, forecast_series
from s_transformers_lib.interfaces.forecasting import ForecastOutput

BOLT_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CHRONOS2_LEVELS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def _frame(n_days: int, n_columns: int = 2, seed: int = 0) -> pd.DataFrame:
    """Daily series with a weekly pattern and a little noise."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=n_days, freq="D")
    weekly = np.array([100, 110, 115, 112, 130, 170, 150], dtype=float)
    frame = pd.DataFrame({"date": days.strftime("%Y-%m-%d")})
    for i in range(n_columns):
        frame[f"store_{i}"] = np.tile(weekly, n_days // 7 + 1)[:n_days] * (1 + i / 2) + rng.normal(0, 2, n_days)
    return frame


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A data directory with daily CSVs: sales.csv (2 series), part/full.csv (growing data), wide.csv (8 series)."""
    full = _frame(200)
    full.to_csv(tmp_path / "sales.csv", index=False)
    full.to_csv(tmp_path / "full.csv", index=False)
    full.iloc[:170].to_csv(tmp_path / "part.csv", index=False)
    _frame(120, n_columns=8).to_csv(tmp_path / "wide.csv", index=False)
    monkeypatch.setenv(tools.DATA_DIR_ENV, str(tmp_path))
    monkeypatch.setenv("STLIB_MCP_DEVICE", "cpu")
    return tmp_path


class _FakeModel:
    """Stand-in for a pretrained wrapper: point forecast plus symmetric quantiles."""

    def __init__(self, key: str, horizon: int):
        """``chronos2`` repeats the last week; anything else forecasts the mean."""
        self.key, self.horizon = key, horizon
        self.levels = CHRONOS2_LEVELS if key == "chronos2" else BOLT_LEVELS

    def predict(self, batch, device="cpu"):
        """Return the point forecast, and the quantiles when asked for."""
        x = batch.x[0].numpy().astype(np.float64)  # (L, C)
        if self.key == "chronos2":
            point = np.vstack([x[-7:]] * math.ceil(self.horizon / 7))[: self.horizon]
        else:
            point = np.repeat(x.mean(axis=0, keepdims=True), self.horizon, axis=0)
        if not batch.return_quantiles:
            return ForecastOutput(prediction=torch.tensor(point[None], dtype=torch.float32))
        offsets = (np.array(self.levels) - 0.5) * 40  # wider for the outer quantiles
        q = point[None] + offsets[:, None, None]  # (Q, H, C)
        return ForecastOutput(prediction=torch.tensor(point[None], dtype=torch.float32),
                              quantiles=torch.tensor(q[None], dtype=torch.float32),
                              metadata={"quantile_levels": list(self.levels)})


@pytest.fixture
def fake_pretrained(monkeypatch):
    """chronos2 and chronos_bolt available here and answered by :class:`_FakeModel`."""
    from s_transformers_lib.availability import Availability

    def fake_availability(name, **kwargs):
        pretrained = name in {"chronos_bolt", "chronos2", "lag_llama", "timesfm", "toto2"}
        return Availability(model=name, is_pretrained_zeroshot=pretrained, needs_training=not pretrained,
                            can_forecast_zero_shot=name in {"chronos_bolt", "chronos2"})

    monkeypatch.setattr(tools, "check_availability", fake_availability)
    monkeypatch.setattr(tools, "_get_model", lambda key, horizon, n, context: _FakeModel(key, horizon))
    monkeypatch.setattr(tools, "_context_length", lambda key, n, req: min(n, req or 512))


def _wait(job_id: str) -> dict:
    """Wait for a training job to end."""
    while True:
        status = tools.training_status(job_id, wait_seconds=30, response_format="detailed")
        if status["state"] not in ("queued", "running"):
            return status


def _train(path="sales.csv", **kw) -> str:
    """Train a small iTransformer for one epoch; return its id."""
    args = dict(model="itransformer", path=path, horizon=7, epochs=1, context_length=28, max_minutes=5,
                validation_steps=30, acknowledge_warnings=True)
    args.update(kw)
    job = tools.train_model(**args)
    status = _wait(job["job_id"])
    assert status["state"] == "succeeded", status
    return job["job_id"]


class TestErrorMeasures:
    """Percent error and bias next to the relative error."""

    def test_percent_error_and_bias(self):
        """Values on a hand-computed example: errors +10 and +20 on actual values 100 and 200."""
        out = tools._errors(np.array([[100.0], [200.0]]), np.array([[110.0], [220.0]]),
                            np.array([[100.0], [100.0]]), ["y"])
        col = out["per_column"]["y"]
        assert col["percent_error"] == 10.0 and col["bias_percent"] == 10.0  # 30 / 300
        assert col["relative_mae"] == 0.3  # MAE 15 vs baseline MAE 50
        assert out["mean_percent_error"] == 10.0 and out["mean_bias_percent"] == 10.0

    def test_bias_sign_and_zero_series(self):
        """Forecasts too low give a negative bias; an all-zero series has no percentage."""
        out = tools._errors(np.array([[100.0, 0.0], [100.0, 0.0]]), np.array([[90.0, 1.0], [90.0, 1.0]]),
                            np.zeros((2, 2)), ["a", "b"])
        assert out["per_column"]["a"]["bias_percent"] == -10.0
        assert out["per_column"]["b"]["percent_error"] is None and out["per_column"]["b"]["bias_percent"] is None
        assert out["mean_bias_percent"] == -10.0  # columns without a value are left out of the mean

    def test_backtest_reports_them_with_a_legend(self, data_dir, fake_pretrained):
        """backtest_forecast returns the new averages and explains how to read them."""
        out = tools.backtest_forecast("chronos2", "sales.csv", 7)
        assert {"mean_relative_mae", "mean_percent_error", "mean_bias_percent"} <= set(out["errors"])
        assert "bias_percent" in out["legend"]


class TestCompareModels:
    """Several models ranked in one call."""

    def test_ranks_measures_and_skips(self, data_dir, fake_pretrained):
        """The weekly-repeat model ranks first; untrained and unknown models are skipped with the reason."""
        out = compare_models(["chronos_bolt", "chronos2", "patchtst", "no_such_model"], "sales.csv", 7)
        assert [r["model"] for r in out["ranking"]] == ["chronos2", "chronos_bolt"]
        assert [r["rank"] for r in out["ranking"]] == [1, 2] and out["best"] == "chronos2"
        assert out["ranking"][0]["mean_relative_mae"] < out["ranking"][1]["mean_relative_mae"]
        assert {"mean_percent_error", "mean_bias_percent", "measured_on"} <= set(out["ranking"][0])
        assert "per_column" not in out["ranking"][0]
        skipped = {s["model"]: s for s in out["skipped"]}
        assert "train_model" in skipped["patchtst"]["fix"] and "no_such_model" in skipped
        detailed = compare_models(["chronos2"], "sales.csv", 7, response_format="detailed")
        assert "per_column" in detailed["ranking"][0]

    def test_interval_coverage_and_models_without_that_interval(self, data_dir, fake_pretrained):
        """With interval_level, coverage is reported; a model without those quantiles is still ranked."""
        out = compare_models(["chronos2", "chronos_bolt"], "sales.csv", 7, n_windows=3, interval_level=90)
        rows = {r["model"]: r for r in out["ranking"]}
        assert 0 <= rows["chronos2"]["interval_coverage"] <= 1
        assert rows["chronos_bolt"]["interval_coverage"] is None
        assert "no 90% interval" in rows["chronos_bolt"]["measured_on"]

    def test_limits(self, data_dir, fake_pretrained):
        """Between 1 and 8 models."""
        with pytest.raises(AgentToolError, match="between 1 and 8"):
            compare_models(["chronos2"] * 2 + [f"m{i}" for i in range(8)], "sales.csv", 7)
        with pytest.raises(AgentToolError, match="between 1 and 8"):
            compare_models([], "sales.csv", 7)


class TestIntervals:
    """Prediction intervals from the pretrained models' quantiles."""

    def test_forecast_with_interval(self, data_dir, fake_pretrained):
        """The forecast is the median and lies inside the interval; the method is stated."""
        out = forecast_series("chronos2", 7, path="sales.csv", interval_level=80)
        lower, upper = out["interval"]["lower"]["store_0"], out["interval"]["upper"]["store_0"]
        point = out["forecast"]["store_0"]
        assert all(lo <= p <= hi for lo, p, hi in zip(lower, point, upper))
        assert upper[0] - lower[0] == pytest.approx(0.8 * 40, rel=1e-3)
        assert out["interval"]["level"] == 80 and "quantile" in out["interval"]["method"]

    def test_levels_offered_by_the_model(self, data_dir, fake_pretrained):
        """chronos_bolt (quantiles 0.1-0.9) cannot give 90%; the error lists the levels it can give."""
        with pytest.raises(AgentToolError, match=r"use interval_level in \[60, 80\]"):
            forecast_series("chronos_bolt", 7, path="sales.csv", interval_level=90)
        assert forecast_series("chronos2", 7, path="sales.csv", interval_level=98)["interval"]["level"] == 98
        with pytest.raises(AgentToolError, match="Invalid interval_level"):
            forecast_series("chronos2", 7, path="sales.csv", interval_level=85)

    def test_model_without_quantiles(self, data_dir, fake_pretrained, monkeypatch):
        """A pretrained model with point forecasts only says so and names the alternatives."""
        monkeypatch.setattr(tools, "_gives_quantiles", lambda key: False)
        with pytest.raises(AgentToolError, match="gives no prediction intervals"):
            forecast_series("chronos2", 7, path="sales.csv", interval_level=80)

    def test_backtest_coverage(self, data_dir, fake_pretrained):
        """backtest_forecast reports how often the actual values fell inside the interval."""
        errors = tools.backtest_forecast("chronos2", "sales.csv", 7, n_windows=3, interval_level=80)["errors"]
        assert errors["interval_level"] == 80 and 0 <= errors["interval_coverage"] <= 1
        assert "interval_coverage" in errors["per_column"]["store_0"]

    def test_summarised_forecast_keeps_the_bounds_in_the_csv(self, data_dir, fake_pretrained):
        """A long forecast returns the mean interval width; the bounds are in the saved CSV."""
        out = forecast_series("chronos2", 300, path="sales.csv", interval_level=80)
        assert out["values_returned"] == "summary" and "lower" not in out["interval"]
        assert out["interval"]["mean_width"]["store_0"] == pytest.approx(32.0, rel=1e-3)
        saved = pd.read_csv(data_dir / out["saved_to"])
        assert {"store_0_lower_80", "store_0_upper_80"} <= set(saved.columns)


class TestChart:
    """Charts drawn by the library."""

    def test_png_with_interval(self, data_dir, fake_pretrained):
        """plot_as saves a PNG under forecasts/."""
        pytest.importorskip("matplotlib")
        out = forecast_series("chronos2", 14, path="sales.csv", interval_level=80, plot_as="sales.png")
        assert out["plot_saved_to"] == "forecasts/sales.png"
        assert (data_dir / "forecasts" / "sales.png").read_bytes()[:4] == b"\x89PNG"

    def test_many_columns_and_no_dates(self, data_dir, fake_pretrained):
        """At most 6 panels (with a note); inline series without dates are drawn against step numbers."""
        pytest.importorskip("matplotlib")
        out = forecast_series("chronos2", 7, path="wide.csv", plot_as="wide.png")
        assert any("first 6 of 8" in n for n in out["notes"])
        inline = forecast_series("chronos2", 7, series={"y": list(np.tile([1.0, 2, 3, 4, 5, 6, 7], 5))},
                                 plot_as="inline.png")
        assert (data_dir / inline["plot_saved_to"]).exists()

    def test_bad_name(self, data_dir, fake_pretrained):
        """Only plain .png file names."""
        with pytest.raises(AgentToolError, match="plain file name ending in .png"):
            forecast_series("chronos2", 7, path="sales.csv", plot_as="../chart.png")


class TestTrainedModels:
    """Intervals, comparison and updates with real (small) trained models."""

    def test_intervals_from_validation_errors(self, data_dir):
        """30 validation points at horizon 7 give 24 windows: enough for 90%, not for 95%."""
        model_id = _train()
        meta = json.loads((data_dir / "trained_models" / model_id / "meta.json").read_text())
        assert meta["intervals"]["n_windows"] == 24
        out = forecast_series(model_id, 7, path="sales.csv", interval_level=80)
        lower, upper = np.array(out["interval"]["lower"]["store_0"]), np.array(out["interval"]["upper"]["store_0"])
        assert (lower <= upper).all() and "validation windows" in out["interval"]["method"]
        with pytest.raises(AgentToolError, match=r"use interval_level in \[50, 60, 70, 80, 90\]"):
            forecast_series(model_id, 7, path="sales.csv", interval_level=95)

    def test_model_trained_before_intervals(self, data_dir):
        """A model without stored validation errors points to update_trained_model."""
        model_id = _train()
        meta_path = data_dir / "trained_models" / model_id / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta.pop("intervals")
        meta_path.write_text(json.dumps(meta))
        with pytest.raises(AgentToolError, match="update_trained_model"):
            forecast_series(model_id, 7, path="sales.csv", interval_level=80)

    def test_compare_trained_and_pretrained(self, data_dir, fake_pretrained):
        """A trained id is ranked from its validation; pretrained models use the same windows by default."""
        model_id = _train()
        out = compare_models([model_id, "chronos2"], "sales.csv", 7)
        assert out["n_windows"] == 4  # 30 validation points // horizon 7
        rows = {r["trained_model_id"] or r["model"]: r for r in out["ranking"]}
        assert rows[model_id]["kind"] == "trained" and "validation during training" in rows[model_id]["measured_on"]
        assert "NOT the same points" not in rows[model_id]["measured_on"]
        other = compare_models([model_id], "part.csv", 7)  # different data: said explicitly
        assert "NOT the same points" in other["ranking"][0]["measured_on"]
        wrong = compare_models([model_id], "sales.csv", 14)
        assert wrong["ranking"] == [] and "forecasts 7 steps" in wrong["skipped"][0]["reason"]

    def test_update_with_new_data(self, data_dir):
        """The update continues from the old weights and scaler, reports before/after, and keeps the old model."""
        base_id = _train(path="part.csv")
        job = tools.update_trained_model(base_id, "full.csv", epochs=1)
        assert job["updating"] == base_id
        status = _wait(job["job_id"])
        assert status["state"] == "succeeded", status
        result = status["result"]
        assert result["updated_from"] == base_id and "before the update" in result["update_verdict"]
        assert "mean_relative_mae" in result["validation_errors_before_update"]
        new_meta = json.loads((data_dir / "trained_models" / job["job_id"] / "meta.json").read_text())
        base_meta = json.loads((data_dir / "trained_models" / base_id / "meta.json").read_text())
        assert new_meta["scaler"] == base_meta["scaler"] and new_meta["config"] == base_meta["config"]
        assert new_meta["trained_on"]["rows"] == 200
        listing = {m["model_id"]: m for m in tools.list_trained_models()["trained_models"]}
        assert set(listing) == {base_id, job["job_id"]} and listing[job["job_id"]]["updated_from"] == base_id

    def test_update_without_new_data_warns(self, data_dir):
        """Updating on the data the model already saw is held back with a warning."""
        base_id = _train(path="part.csv")
        out = tools.update_trained_model(base_id, "part.csv", epochs=1)
        assert out["state"] == "not_started"
        assert any("would see nothing new" in w for w in out["warnings"])
        assert "update_trained_model" in out["next_step"]

    def test_update_needs_the_model_columns(self, data_dir):
        """The new data must have the columns the model was trained on."""
        base_id = _train(path="part.csv")
        _frame(200).rename(columns={"store_1": "other"}).to_csv(data_dir / "renamed.csv", index=False)
        with pytest.raises(AgentToolError, match="not found"):
            tools.update_trained_model(base_id, "renamed.csv")
