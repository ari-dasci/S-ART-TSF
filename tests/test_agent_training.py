"""Tests for training through the agent tools (s_transformers_lib.agent.training).

Real models are trained on a tiny CSV on the CPU: the round trip (train, wait,
forecast with the trained id), the refusals, cancellation, and a smoke test that
every model ``train_model`` accepts can be configured, trained for one epoch and
used to forecast with the generic configuration.
"""

import json
import time

import numpy as np
import pandas as pd
import pytest

from s_transformers_lib import capabilities
from s_transformers_lib.agent import tools
from s_transformers_lib.agent import training as training_module
from s_transformers_lib.agent.tools import AgentToolError
from s_transformers_lib.agent.training import training_support


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A data directory with 150 days of two weekly-periodic series; inference on CPU."""
    days = pd.date_range("2025-01-01", periods=150, freq="D")
    rng = np.random.default_rng(0)
    weekly = np.array([10, 12, 13, 12, 15, 20, 18], dtype=float)
    frame = pd.DataFrame({
        "date": days.strftime("%Y-%m-%d"),
        "a": np.tile(weekly, 22)[:150] + rng.normal(0, 0.3, 150),
        "b": np.tile(weekly[::-1], 22)[:150] * 2 + rng.normal(0, 0.3, 150),
    })
    frame.to_csv(tmp_path / "sales.csv", index=False)
    monkeypatch.setenv(tools.DATA_DIR_ENV, str(tmp_path))
    monkeypatch.setenv("STLIB_MCP_DEVICE", "cpu")
    return tmp_path


def _wait(job_id, timeout=600):
    """Poll training_status until the job ends; return the final status."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = tools.training_status(job_id, wait_seconds=30)
        if status["state"] in ("succeeded", "failed", "cancelled"):
            return status
    raise AssertionError(f"job {job_id} did not finish in {timeout} s: {status}")


TRAINABLE = [name for name in tools.load_capabilities() if training_support(name)[0]]


class TestRecommendAll:
    """recommend_models lists pretrained and trainable models, marked."""

    def test_both_lists(self):
        """Pretrained models say if they are ready; the others if train_model accepts them."""
        out = tools.recommend_models(horizon=14, n_channels=2, top_k=32, response_format="detailed")
        assert {c["name"] for c in out["pretrained"]} == {"chronos2", "chronos_bolt", "lag_llama", "timesfm", "toto2"}
        assert all("ready_here" in c and not c["needs_training"] for c in out["pretrained"])
        trainable = {c["name"]: c for c in out["needs_training"]}
        assert trainable["patchtst"]["can_train_here"] is True
        assert trainable["contiformer_fast"]["can_train_here"] is True
        assert "contiformer" not in trainable  # the published ContiFormer is not offered
        assert out["needs_training_total"] == len(out["needs_training"])

    def test_zero_shot_only(self):
        """zero_shot_only leaves the trainable list empty."""
        out = tools.recommend_models(horizon=14, zero_shot_only=True)
        assert out["needs_training"] == [] and out["pretrained"]

    def test_list_models_flags(self):
        """list_models says which models train_model accepts."""
        models = {m["name"]: m for m in tools.list_models()["models"]}
        assert models["patchtst"]["can_train_here"] and not models["chronos_bolt"]["can_train_here"]
        assert all(m["can_train_here"] for m in models.values() if not capabilities(m["name"]).is_pretrained_zeroshot)


class TestTrainingRoundTrip:
    """Train, wait, forecast with the trained id."""

    def test_train_then_forecast(self, data_dir):
        """A trained model is stored, listed and used by forecast_series."""
        job = tools.train_model("itransformer", "sales.csv", 7, epochs=3, context_length=28, seed=1)
        assert job["state"] in ("queued", "running") and "training_status" in job["next_step"]
        status = _wait(job["job_id"])
        assert status["state"] == "succeeded", status
        assert status["epoch"] >= 1 and status["history"][0]["train_loss"] > 0
        assert status["result"]["validation_errors"]["mean_relative_mae"] > 0

        meta = json.loads((data_dir / "trained_models" / job["job_id"] / "meta.json").read_text())
        assert meta["model"] == "itransformer" and meta["columns"] == ["a", "b"] and meta["horizon"] == 7
        listed = tools.list_trained_models()["trained_models"]
        assert job["job_id"] in {m["model_id"] for m in listed}

        out = tools.forecast_series(job["job_id"], 7, path="sales.csv", save_as="trained.csv")
        values = np.array([out["forecast"]["a"], out["forecast"]["b"]])
        assert values.shape == (2, 7) and np.isfinite(values).all()
        assert out["model"] == "itransformer" and out["trained_model_id"] == job["job_id"]
        assert out["timestamps"][0].startswith("2025-05-31")
        # Weekly pattern around 10-20: a trained model stays in that range.
        assert 5 < values[0].mean() < 25

    def test_trained_model_constraints(self, data_dir):
        """Horizon and columns must match the training; backtesting a trained model is refused."""
        job = tools.train_model("itransformer", "sales.csv", 7, epochs=1, context_length=28)
        assert _wait(job["job_id"])["state"] == "succeeded"
        with pytest.raises(AgentToolError, match="trained for a horizon of 7"):
            tools.forecast_series(job["job_id"], 14, path="sales.csv")
        with pytest.raises(AgentToolError, match="trained on"):
            tools.forecast_series(job["job_id"], 7, path="sales.csv", columns=["a"])
        with pytest.raises(AgentToolError, match="optimistic"):
            tools.backtest_forecast(job["job_id"], "sales.csv", 7)


class TestRefusalsAndControl:
    """What train_model refuses, and cancellation."""

    @pytest.mark.parametrize("model, cause", [
        ("chronos_bolt", "pretrained model"),
        ("patchtsst", "no registered model"),
    ])
    def test_refused_models(self, data_dir, model, cause):
        """Untrainable or unknown models are refused at once, saying why."""
        with pytest.raises(AgentToolError, match=cause):
            tools.train_model(model, "sales.csv", 7)

    def test_model_documented_as_untrainable_is_refused(self, data_dir, monkeypatch):
        """A model marked agent_training.supported: false is refused with its documented reason."""
        docs = {"patchtst": {"agent_training": {"supported": False, "reason": "documented reason"}}}
        monkeypatch.setattr(training_module, "load_model_docs", lambda: docs)
        assert training_support("patchtst") == (False, "documented reason")
        with pytest.raises(AgentToolError, match="documented reason"):
            tools.train_model("patchtst", "sales.csv", 7)

    def test_unknown_config_key_and_short_history(self, data_dir):
        """Invalid overrides and too little data fail before queueing."""
        with pytest.raises(AgentToolError, match="not arguments of"):
            tools.train_model("itransformer", "sales.csv", 7, config={"no_such_field": 1})
        with pytest.raises(AgentToolError, match="fewer than context_length"):
            tools.train_model("itransformer", "sales.csv", 30, context_length=96, validation_steps=60)

    def test_untrained_model_forecast_points_to_training(self, data_dir):
        """forecast_series with an untrained model explains how to train it."""
        with pytest.raises(AgentToolError, match="train_model"):
            tools.forecast_series("patchtst", 7, path="sales.csv")

    def test_cancel(self, data_dir):
        """A running job stops when cancelled; nothing is saved."""
        job = tools.train_model("patchtst", "sales.csv", 7, epochs=100, max_minutes=10, context_length=96)
        tools.cancel_training(job["job_id"])
        status = _wait(job["job_id"])
        assert status["state"] == "cancelled"
        assert not (data_dir / "trained_models" / job["job_id"]).exists()
        with pytest.raises(AgentToolError, match="already ended"):
            tools.cancel_training(job["job_id"])

    def test_unknown_job(self, data_dir):
        """Unknown ids get the three-part error."""
        with pytest.raises(AgentToolError, match="Unknown trained model"):
            tools.training_status("patchtst-20000101-000000")


@pytest.mark.parametrize("name", TRAINABLE)
def test_every_trainable_model_trains_and_forecasts(data_dir, name):
    """Each model train_model accepts trains one epoch with the generic config and forecasts."""
    job = tools.train_model(name, "sales.csv", 8, epochs=1, context_length=96, validation_steps=16,
                            batch_size=64, max_minutes=10)
    status = _wait(job["job_id"], timeout=900)
    assert status["state"] == "succeeded", status.get("error")
    out = tools.forecast_series(job["job_id"], 8, path="sales.csv")
    assert all(len(v) == 8 and np.isfinite(v).all() for v in out["forecast"].values())
