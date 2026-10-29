"""Tests for the agent tools (s_transformers_lib.agent.tools), without MCP or an LLM.

The pretrained inference is replaced by a deterministic stub (seasonal
persistence), so the tests check the tools' own logic: data loading, the
sandbox, validation, refusals, timestamps, saving and the backtest arithmetic.
Real inference is covered by tests/test_mcp_server_contract.py.
"""

import json

import numpy as np
import pandas as pd
import pytest

from s_transformers_lib.agent import tools
from s_transformers_lib.agent.tools import AgentToolError
from s_transformers_lib.availability import Availability


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A data directory with a daily two-store sales CSV (weekly seasonality)."""
    days = pd.date_range("2025-01-01", periods=120, freq="D")
    weekly = np.array([10, 12, 13, 12, 15, 20, 18], dtype=float)
    frame = pd.DataFrame({
        "date": days.strftime("%Y-%m-%d"),
        "store_a": np.tile(weekly, 18)[:120] + np.arange(120) * 0.1,
        "store_b": np.tile(weekly * 2, 18)[:120],
        "region": ["north"] * 120,
    })
    frame.to_csv(tmp_path / "sales.csv", index=False)
    monkeypatch.setenv(tools.DATA_DIR_ENV, str(tmp_path))
    return tmp_path


@pytest.fixture
def stub_inference(monkeypatch):
    """Pretend chronos_bolt is available and forecast by repeating the last week."""
    calls = []

    def fake_availability(name, **kwargs):
        pretrained = name in {"chronos_bolt", "chronos2", "lag_llama", "timesfm", "toto2"}
        return Availability(model=name, is_pretrained_zeroshot=pretrained, needs_training=not pretrained,
                            can_forecast_zero_shot=name == "chronos_bolt",
                            reasons=[] if name == "chronos_bolt" else ["not installed in the test"])

    def fake_predict(key, history, horizon, context, **calendar):
        calls.append({"key": key, "n_history": len(history), "horizon": horizon, "context": context})
        week = history[-7:]
        return np.vstack([week] * (horizon // 7 + 1))[:horizon], "cpu"

    import s_transformers_lib.availability as availability_module

    monkeypatch.setattr(tools, "check_availability", fake_availability)
    monkeypatch.setattr(availability_module, "check_availability", fake_availability)  # used by selection
    monkeypatch.setattr(tools, "_predict", fake_predict)
    monkeypatch.setattr(tools, "_context_length", lambda key, n, req: min(n, req or 512))
    return calls


class TestDiscoveryTools:
    """list_models / describe_model / recommend_models."""

    def test_list_models_marks_pretrained_and_availability(self, stub_inference):
        """Every model; can_forecast_here only for available pretrained ones."""
        out = tools.list_models()
        assert out["count"] == 31
        here = [m["name"] for m in out["models"] if m["can_forecast_here"]]
        assert here == ["chronos_bolt"]
        assert {m["name"] for m in tools.list_models(pretrained_only=True)["models"]} == {
            "chronos2", "chronos_bolt", "lag_llama", "timesfm", "toto2"}
        json.dumps(out)

    def test_describe_model_resolves_alias_and_omits_schema(self, stub_inference):
        """Aliases resolve; the config schema is opt-in."""
        card = tools.describe_model("Chronos-Bolt")
        assert card["name"] == "chronos_bolt" and "config_schema" not in card
        assert card["availability"]["can_forecast_zero_shot"] is True
        assert "properties" in tools.describe_model("chronos_bolt", include_config_schema=True)["config_schema"]

    def test_describe_unknown_model_suggests(self):
        """Typos raise an AgentToolError with suggestions."""
        with pytest.raises(AgentToolError, match="did you mean chronos_bolt"):
            tools.describe_model("chronos_bollt")

    def test_recommend_lists_pretrained_and_trainable(self, stub_inference):
        """Every pretrained model is listed with ready_here; models that need training follow."""
        out = tools.recommend_models(horizon=14, n_channels=2, response_format="detailed")
        ready = {c["name"]: c["ready_here"] for c in out["pretrained"]}
        assert ready == {"chronos2": False, "chronos_bolt": True, "lag_llama": False, "timesfm": False,
                         "toto2": False}
        assert out["needs_training"] and all(c["needs_training"] for c in out["needs_training"])
        assert "backtest_forecast" in out["how_to_choose"] and "train_model" in out["how_to_choose"]
        assert out["ordered_by"].startswith("the library's short-horizon benchmark ranking")
        assert all("short_horizon" in c["benchmark"] for c in out["pretrained"])

    def test_recommend_concise_benchmark_line(self):
        """The concise format condenses each model's benchmark record to one line."""
        out = tools.recommend_models(horizon=96, scenario="long_horizon")
        lines = [c["benchmark"] for c in out["pretrained"] + out["needs_training"]]
        assert all("long-horizon " in line and "parameters" in line for line in lines)
        assert tools.recommend_models(horizon=96, scenario="none")["ordered_by"].startswith("name")
        with pytest.raises(AgentToolError):
            tools.recommend_models(horizon=96, scenario="medium")

    def test_recommend_invalid_horizon_is_an_error(self):
        """Invalid task descriptors become AgentToolError."""
        with pytest.raises(AgentToolError):
            tools.recommend_models(horizon=0)


class TestInspectCsv:
    """inspect_csv returns metadata only."""

    def test_metadata_without_values(self, data_dir):
        """Columns, dates and frequency are detected; no values are returned."""
        info = tools.inspect_csv("sales.csv")
        assert info["n_rows"] == 120 and info["timestamp_column"] == "date"
        assert info["numeric_columns"] == ["store_a", "store_b"]
        assert info["frequency"] == "D" and info["season_length"] == 7
        assert "12.0" not in json.dumps(info)  # no data values leak

    def test_path_traversal_is_rejected(self, data_dir):
        """Paths outside the data directory are refused."""
        with pytest.raises(AgentToolError, match="outside the data directory"):
            tools.inspect_csv("../../etc/passwd")

    def test_missing_file_lists_available(self, data_dir):
        """A missing file names the CSVs that do exist."""
        with pytest.raises(AgentToolError, match="sales.csv"):
            tools.inspect_csv("nope.csv")


class TestForecastSeries:
    """forecast_series validation, output and saving."""

    def test_forecast_shape_timestamps_and_units(self, data_dir, stub_inference):
        """One list per column, horizon long, with the next calendar days."""
        out = tools.forecast_series("chronos_bolt", 14, path="sales.csv")
        assert out["columns"] == ["store_a", "store_b"]
        assert all(len(v) == 14 for v in out["forecast"].values())
        assert out["timestamps"][0].startswith("2025-05-01") and len(out["timestamps"]) == 14
        assert out["provenance"]["model"] == "chronos_bolt"
        json.dumps(out)

    def test_save_as_writes_inside_forecasts_dir(self, data_dir, stub_inference):
        """save_as writes forecasts/<name>; folders in the name are refused."""
        out = tools.forecast_series("chronos_bolt", 7, path="sales.csv", columns=["store_a"], save_as="f.csv")
        saved = pd.read_csv(data_dir / out["saved_to"])
        assert list(saved.columns) == ["timestamp", "store_a"] and len(saved) == 7
        with pytest.raises(AgentToolError, match="plain file name"):
            tools.forecast_series("chronos_bolt", 7, path="sales.csv", save_as="../x.csv")

    def test_untrained_model_is_refused_with_alternatives(self, data_dir, stub_inference):
        """A model that needs training is refused, naming the pretrained alternatives."""
        with pytest.raises(AgentToolError, match=r"cannot forecast before it is trained.*no pretrained weights.*train_model.*chronos_bolt"):
            tools.forecast_series("patchtst", 7, path="sales.csv")

    def test_unavailable_pretrained_model_explains_why(self, data_dir, stub_inference):
        """A pretrained model that cannot run here says why."""
        with pytest.raises(AgentToolError, match="cannot run on this server"):
            tools.forecast_series("toto2", 7, path="sales.csv")

    def test_inline_series(self, stub_inference):
        """Inline lists work and give no timestamps."""
        out = tools.forecast_series("chronos_bolt", 3, series={"y": [float(i % 7) for i in range(30)]})
        assert out["timestamps"] is None and len(out["forecast"]["y"]) == 3

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"horizon": 0}, "between 1 and"),
            ({"horizon": 5000}, "between 1 and"),
            ({"horizon": 7, "columns": ["region"]}, "not numeric"),
            ({"horizon": 7, "columns": ["missing"]}, "not found"),
        ],
    )
    def test_invalid_arguments_raise(self, data_dir, stub_inference, kwargs, message):
        """Out-of-range horizons and bad columns are refused with a clear message."""
        with pytest.raises(AgentToolError, match=message):
            tools.forecast_series("chronos_bolt", path="sales.csv", **kwargs)

    def test_both_or_neither_input_is_an_error(self, data_dir, stub_inference):
        """Exactly one of path / series."""
        with pytest.raises(AgentToolError, match="exactly one"):
            tools.forecast_series("chronos_bolt", 3)

    def test_nan_handling(self, data_dir, stub_inference):
        """Missing values are interpolated by default and refused with fill_missing='error'."""
        frame = pd.read_csv(data_dir / "sales.csv")
        frame.loc[10, "store_a"] = np.nan
        frame.to_csv(data_dir / "gaps.csv", index=False)
        out = tools.forecast_series("chronos_bolt", 7, path="gaps.csv")
        assert any("filled 1 missing" in n for n in out["notes"])
        with pytest.raises(AgentToolError, match="Missing values"):
            tools.forecast_series("chronos_bolt", 7, path="gaps.csv", fill_missing="error")

    def test_too_short_history_is_an_error(self, stub_inference):
        """Fewer than LIMITS['min_history'] points are refused."""
        with pytest.raises(AgentToolError, match="at least"):
            tools.forecast_series("chronos_bolt", 3, series={"y": [1.0] * 5})


class TestBacktest:
    """backtest_forecast hides the end of the series and scores it."""

    def test_seasonal_series_scores_against_baseline(self, data_dir, stub_inference):
        """On a weekly-periodic column the stub equals the seasonal-naive baseline (relative MAE 1)."""
        out = tools.backtest_forecast("chronos_bolt", "sales.csv", 14, columns=["store_b"], n_windows=2)
        col = out["errors"]["per_column"]["store_b"]
        assert col["mae"] == pytest.approx(0.0) and out["baseline"].startswith("seasonal naive with season 7")
        assert [c["n_history"] for c in stub_inference] == [92, 106]
        assert len({c["context"] for c in stub_inference}) == 1  # one context for all windows

    def test_backtest_returns_no_values(self, data_dir, stub_inference):
        """Only errors come back, never the hidden truth or the forecasts."""
        out = tools.backtest_forecast("chronos_bolt", "sales.csv", 7)
        assert "forecast" not in out and set(out["errors"]["per_column"]) == {"store_a", "store_b"}

    def test_backtest_too_many_windows_is_an_error(self, data_dir, stub_inference):
        """Windows beyond the limit, or more than the data allows, are refused."""
        with pytest.raises(AgentToolError):
            tools.backtest_forecast("chronos_bolt", "sales.csv", 7, n_windows=9)
        with pytest.raises(AgentToolError, match="too few"):
            tools.backtest_forecast("chronos_bolt", "sales.csv", 60, n_windows=2)


class TestErrorStructure:
    """Every error says what failed, why, and what to do."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda: tools.inspect_csv("../../etc/passwd"),
            lambda: tools.inspect_csv("nope.csv"),
            lambda: tools.describe_model("chronos_bollt"),
            lambda: tools.forecast_series("patchtst", 7, path="sales.csv"),
            lambda: tools.forecast_series("chronos_bolt", 0, path="sales.csv"),
            lambda: tools.forecast_series("chronos_bolt", 7, path="sales.csv", columns=["missing"]),
            lambda: tools.forecast_series("chronos_bolt", 3, series={"y": [1.0] * 5}),
            lambda: tools.backtest_forecast("chronos_bolt", "sales.csv", 60, n_windows=2),
        ],
    )
    def test_problem_cause_and_fix(self, data_dir, stub_inference, call):
        """The message has the three parts, and they are available as attributes."""
        with pytest.raises(AgentToolError) as info:
            call()
        err = info.value
        assert err.problem and err.cause and err.fix
        assert str(err) == f"{err.problem}. Cause: {err.cause}. What to do: {err.fix}."
        assert set(err.to_dict()) == {"problem", "cause", "fix"}
