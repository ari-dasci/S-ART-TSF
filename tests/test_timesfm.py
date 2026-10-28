"""Unit tests for TimesFM (official pretrained weights, zero-shot wrapper).

These tests exercise the wrapper's logic (config, capabilities, registration,
tensor layouts for TimesFM 3.0 and 2.5, quantile handling and the median as
point forecast) WITHOUT downloading the pretrained weights: the official
forecasters are replaced by light stubs that record what they receive.
Real-weight inference is covered by ``tests/test_predict_api.py`` when the
weights are cached.
"""

import sys
import types

import numpy as np
import pytest
import torch

from s_transformers_lib import ForecastInput
from s_transformers_lib.models import create_model, get_config_class, list_models
from s_transformers_lib.models.timesfm import (
    TIMESFM3_MODEL_ID,
    TIMESFM25_MODEL_ID,
    TimesFM,
    TimesFMConfig,
)

LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class TestTimesFMConfig:
    """Configuration defaults and validation."""

    def test_default_values(self):
        """Defaults point at the TimesFM 3.0 checkpoint in multivariate mode."""
        c = TimesFMConfig()
        assert c.model_id == TIMESFM3_MODEL_ID == "google/timesfm-3.0-pytorch"
        assert c.multivariate is True
        assert c.is_timesfm25 is False

    def test_custom_values(self):
        """Custom values are stored; a 2.5 checkpoint is recognised."""
        c = TimesFMConfig(seq_len=64, pred_len=12, enc_in=3, c_out=3, model_id=TIMESFM25_MODEL_ID)
        assert (c.seq_len, c.pred_len, c.enc_in) == (64, 12, 3)
        assert c.is_timesfm25 is True

    def test_invalid_values_raise(self):
        """Invalid sizes and batch sizes are rejected."""
        with pytest.raises(ValueError):
            TimesFMConfig(pred_len=0)
        with pytest.raises(ValueError):
            TimesFMConfig(enc_in=0)
        with pytest.raises(ValueError):
            TimesFMConfig(predict_batch_size=0)


class TestTimesFMRegistration:
    """Registry, aliases, lazy construction and capability declaration."""

    def test_registered_with_aliases(self):
        """``timesfm`` is registered; ``TimesFM3`` and ``times-fm`` resolve to it."""
        assert "timesfm" in list_models()
        assert get_config_class("timesfm") is TimesFMConfig
        assert isinstance(create_model("TimesFM3", config={"pred_len": 4}), TimesFM)
        assert isinstance(create_model("times-fm", config={"pred_len": 4}), TimesFM)

    def test_create_model_without_download(self):
        """Construction is lazy: no forecaster and no weights are loaded."""
        model = create_model("timesfm", config={"seq_len": 32, "pred_len": 8, "enc_in": 2, "c_out": 2,
                                                "unknown": 1})
        assert model._forecaster is None
        assert model.pretrained_param_count() == 0
        assert "loaded on the first predict()" in repr(model)

    def test_declares_zeroshot_capabilities(self):
        """Declared as a zero-shot pretrained model."""
        from s_transformers_lib.models.timesfm.config import CAPABILITIES
        assert CAPABILITIES.is_pretrained_zeroshot is True
        assert CAPABILITIES.family == "pretrained_zeroshot"

    def test_timesfm25_is_never_multivariate(self):
        """TimesFM 2.5 is univariate, whatever ``multivariate`` says."""
        model = TimesFM(TimesFMConfig(model_id=TIMESFM25_MODEL_ID, multivariate=True))
        assert model._multivariate is False


# ---------------------------------------------------------------------------
# TimesFM 3.0
# ---------------------------------------------------------------------------


class _Out:
    """Stand-in for ``timesfm3.torch.ForecastOutput``."""

    def __init__(self, forecast, quantiles):
        """Hold a point forecast and its quantiles."""
        self.forecast = forecast
        self.quantiles = quantiles


class _StubTimesFM3:
    """Stand-in for ``TimesFM3Evaluator``: records calls, returns known quantiles.

    The quantile ``q`` of channel ``c`` at step ``h`` is ``100 * c + h + q``, so
    the layout and the median can be checked exactly.
    """

    def __init__(self):
        """Record calls; expose the official quantile levels."""
        self.calls = []
        self.config = types.SimpleNamespace(quantiles=LEVELS)
        self.model = torch.nn.Linear(3, 2)  # 8 parameters

    def predict_batch(self, contexts, horizon, return_quantiles, univariate):
        """Yield one output per context ``(C, L)`` with quantiles ``(C, horizon, Q)``."""
        self.calls.append({"shapes": [c.shape for c in contexts], "horizon": horizon,
                           "univariate": univariate, "return_quantiles": return_quantiles})
        for ctx in contexts:
            n_var = ctx.shape[0]
            q = (100.0 * np.arange(n_var)[:, None, None] + np.arange(horizon)[None, :, None]
                 + np.asarray(LEVELS)[None, None, :])
            yield _Out(q[..., 4], q)


def _timesfm3(pred_len=5, enc_in=3, multivariate=True, batch_size=32):
    """A TimesFM 3.0 wrapper whose forecaster is the stub (no download)."""
    model = TimesFM(TimesFMConfig(seq_len=16, pred_len=pred_len, enc_in=enc_in, c_out=enc_in,
                                  multivariate=multivariate, predict_batch_size=batch_size))
    stub = _StubTimesFM3()
    object.__setattr__(model, "_forecaster", stub)
    object.__setattr__(model, "_forecaster_device", "cpu")
    return model, stub


class TestTimesFM3:
    """Tensor layout of TimesFM 3.0 through the stub."""

    @pytest.mark.parametrize("batch", [1, 5])
    def test_forecast_output_shape_and_channel_order(self, batch):
        """``(B, pred_len, C)`` with each channel's median in place, for two batch sizes."""
        model, _ = _timesfm3()
        out = model.predict(ForecastInput(x=torch.randn(batch, 16, 3)))
        assert out.prediction.shape == (batch, 5, 3)
        expected = 100.0 * np.arange(3)[None, :] + np.arange(5)[:, None] + 0.5
        np.testing.assert_allclose(out.prediction[0].numpy(), expected, rtol=1e-6)

    def test_windows_are_passed_as_variate_by_time_contexts(self):
        """One ``(C, L)`` context per window; multivariate mode is not univariate."""
        model, stub = _timesfm3()
        x = torch.arange(2 * 16 * 3, dtype=torch.float32).reshape(2, 16, 3)
        model.predict(ForecastInput(x=x))
        call = stub.calls[-1]
        assert call["shapes"] == [(3, 16), (3, 16)]
        assert call["univariate"] is False and call["horizon"] == 5

    def test_univariate_mode_flag(self):
        """``multivariate=False`` asks the evaluator to split the channels."""
        model, stub = _timesfm3(multivariate=False)
        model.predict(ForecastInput(x=torch.randn(2, 16, 3)))
        assert stub.calls[-1]["univariate"] is True

    def test_quantiles_on_request(self):
        """``return_quantiles=True`` returns ``(B, Q, pred_len, C)`` with the 0.1-0.9 levels."""
        model, _ = _timesfm3()
        out = model.predict(ForecastInput(x=torch.randn(2, 16, 3), return_quantiles=True))
        assert out.quantiles.shape == (2, 9, 5, 3)
        assert out.metadata["quantile_levels"] == LEVELS
        torch.testing.assert_close(out.prediction, out.quantiles[:, 4])

    def test_forecast_with_one_channel(self):
        """A univariate input (M4) keeps its single channel."""
        model, stub = _timesfm3(enc_in=1)
        out = model.predict(ForecastInput(x=torch.randn(4, 16, 1)))
        assert out.prediction.shape == (4, 5, 1)
        assert stub.calls[-1]["shapes"] == [(1, 16)] * 4

    def test_param_count_of_loaded_model(self):
        """The parameter count is that of the loaded checkpoint."""
        model, _ = _timesfm3()
        assert model.pretrained_param_count() == 8

    def test_missing_package_raises_clear_error(self, monkeypatch):
        """Without timesfm3 the error says how to install it."""
        monkeypatch.setitem(sys.modules, "timesfm3.torch", None)
        model = TimesFM(TimesFMConfig(pred_len=4, enc_in=1, c_out=1))
        with pytest.raises(ImportError, match="git\\+https://github.com/google-research/timesfm"):
            model.predict(ForecastInput(x=torch.randn(1, 32, 1)))


# ---------------------------------------------------------------------------
# TimesFM 2.5
# ---------------------------------------------------------------------------


class _StubTimesFM25:
    """Stand-in for ``timesfm.TimesFM_2p5_200M_torch`` after loading."""

    def __init__(self):
        """Record compilations and forecasts."""
        self.compiled = []
        self.calls = []
        self.model = torch.nn.Linear(2, 2)  # 6 parameters

    def compile(self, forecast_config):
        """Record the forecast configuration."""
        self.compiled.append(forecast_config)

    def forecast(self, horizon, inputs):
        """Return ``(point, q)`` with ``q`` = mean then the 0.1-0.9 quantiles, per series."""
        self.calls.append({"n": len(inputs), "lengths": {len(s) for s in inputs}, "horizon": horizon})
        n = len(inputs)
        compiled_h = self.compiled[-1].max_horizon
        q = np.zeros((n, compiled_h, 10), dtype=np.float32)
        q[..., 0] = -1.0  # the mean column, which must be dropped
        q[..., 1:] = (100.0 * np.arange(n)[:, None, None] + np.arange(compiled_h)[None, :, None]
                      + np.asarray(LEVELS)[None, None, :])
        return q[..., 5], q


def _timesfm25(monkeypatch, pred_len=5, enc_in=3):
    """A TimesFM 2.5 wrapper whose checkpoint loading returns the stub."""
    stub = _StubTimesFM25()
    fake = types.SimpleNamespace(
        TimesFM_2p5_200M_torch=types.SimpleNamespace(from_pretrained=lambda *a, **k: stub),
        ForecastConfig=lambda **kwargs: types.SimpleNamespace(**kwargs),
    )
    monkeypatch.setitem(sys.modules, "timesfm", fake)
    model = TimesFM(TimesFMConfig(seq_len=40, pred_len=pred_len, enc_in=enc_in, c_out=enc_in,
                                  model_id=TIMESFM25_MODEL_ID))
    return model, stub


class TestTimesFM25:
    """Tensor layout and compilation of TimesFM 2.5 through the stub."""

    def test_channels_become_univariate_series(self, monkeypatch):
        """``(B, L, C)`` becomes ``B*C`` series of length ``L``; output ``(B, pred_len, C)``."""
        model, stub = _timesfm25(monkeypatch)
        out = model.predict(ForecastInput(x=torch.randn(2, 40, 3)))
        assert out.prediction.shape == (2, 5, 3)
        assert stub.calls[-1] == {"n": 6, "lengths": {40}, "horizon": 5}
        # Series index = window * C + channel; the median is quantile 0.5.
        np.testing.assert_allclose(out.prediction[1, 0, 2].item(), 100.0 * 5 + 0.5, rtol=1e-6)

    def test_mean_column_is_dropped_from_quantiles(self, monkeypatch):
        """Only the nine quantiles are returned, never the mean column."""
        model, _ = _timesfm25(monkeypatch)
        out = model.predict(ForecastInput(x=torch.randn(1, 40, 3), return_quantiles=True))
        assert out.quantiles.shape == (1, 9, 5, 3)
        assert out.metadata["quantile_levels"] == LEVELS
        assert float(out.quantiles.min()) >= 0.0

    def test_compile_settings_and_reuse(self, monkeypatch):
        """Context and horizon round up to the patch sizes; same shapes compile once."""
        model, stub = _timesfm25(monkeypatch)
        model.predict(ForecastInput(x=torch.randn(1, 40, 3)))
        model.predict(ForecastInput(x=torch.randn(1, 40, 3)))
        assert len(stub.compiled) == 1
        fc = stub.compiled[0]
        assert (fc.max_context, fc.max_horizon) == (64, 128)
        assert fc.use_continuous_quantile_head and fc.normalize_inputs and fc.fix_quantile_crossing

    def test_quantile_head_off_beyond_its_horizon(self, monkeypatch):
        """Horizons above 1024 steps disable the continuous quantile head."""
        model, stub = _timesfm25(monkeypatch, pred_len=1100, enc_in=1)
        model.predict(ForecastInput(x=torch.randn(1, 40, 1)))
        assert stub.compiled[-1].use_continuous_quantile_head is False


class TestTimesFMTraining:
    """The zero-shot model has nothing to train."""

    def test_train_and_eval_steps_are_noops(self):
        """``fit`` records NaN; the steps return NaN without touching anything."""
        model, _ = _timesfm3()
        batch = {"x": torch.randn(2, 16, 3), "y": torch.randn(2, 5, 3)}
        assert np.isnan(model.train_step(batch, None, torch.nn.MSELoss()))
        loss, metrics = model.eval_step(batch, torch.nn.MSELoss())
        assert np.isnan(loss) and metrics == {}
        assert model.fit(train_data=[batch]) is model and np.isnan(model.history_["train_loss"][-1])

    def test_nan_free_output_for_constant_input(self):
        """A constant context (zero variance) still gives finite forecasts."""
        model, _ = _timesfm3()
        out = model.predict(ForecastInput(x=torch.ones(1, 16, 3)))
        assert torch.isfinite(out.prediction).all()
