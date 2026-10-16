"""Unit tests for the zero-shot Lag-Llama wrapper (official pretrained weights).

The wrapper reproduces the official inference (validated against the official
implementation on the same inputs; see the PR). These tests check its logic
WITHOUT the weights, with a stub backbone that records its inputs: the
checkpoint's configuration, the 92 input features (lag 0 is the latest value,
robust scaling over observed values only, calendar features), greedy and
sample-path decoding, quantiles and the scaling round trip. A last test runs
the real weights when they are in the HuggingFace cache.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from s_transformers_lib.interfaces.forecasting import ForecastInput
from s_transformers_lib.models import create_model, get_config_class, list_models
from s_transformers_lib.models.lag_llama import (
    LagLlama,
    LagLlamaConfig,
    LagLlamaPretrained,
    LagLlamaPretrainedConfig,
    lag_llama_time_features,
)


class TestLagLlamaConfig:
    """Configuration defaults and validation."""

    def test_defaults_are_the_checkpoint_hyperparameters(self):
        """Defaults are those stored in the official lag-llama.ckpt."""
        c = LagLlamaConfig()
        assert c.hf_repo == "time-series-foundation-models/Lag-Llama"
        assert (c.n_layer, c.n_head, c.n_embd_per_head, c.d_model) == (8, 9, 16, 144)
        assert (c.context_length, c.scaling, c.decoding) == (32, "robust", "greedy")
        assert len(c.lags_seq) == 84 and c.lags_seq[0] == 0 and max(c.lags_seq) == 1092
        assert c.feature_size == 92 and c.past_length == 1124

    def test_invalid_values_raise(self):
        """Invalid sizes and options are rejected."""
        for bad in ({"pred_len": 0}, {"scaling": "minmax"}, {"decoding": "beam"}, {"num_samples": 0},
                    {"lags_seq": [-1, 3]}, {"quantile_levels": (0.1, 0.9)}, {"rope_scaling_factor": 0.5}):
            with pytest.raises(ValueError):
                LagLlamaConfig(**bad)


class TestLagLlamaRegistration:
    """Registry, aliases and backward-compatible names."""

    def test_registered_as_lag_llama(self):
        """``lag_llama`` is the pretrained wrapper."""
        assert "lag_llama" in list_models()
        assert "lag_llama_pretrained" not in list_models()
        assert get_config_class("lag_llama") is LagLlamaConfig

    def test_former_name_is_an_alias(self):
        """``lag_llama_pretrained`` and the old class names still work."""
        model = create_model("lag_llama_pretrained", config={"pred_len": 4})
        assert isinstance(model, LagLlama)
        assert LagLlamaPretrained is LagLlama
        assert LagLlamaPretrainedConfig is LagLlamaConfig

    def test_old_config_keys_are_ignored(self):
        """Configs written for the former wrapper (n_heads, d_model, ...) still build."""
        model = create_model("lag_llama", config={"pred_len": 4, "n_heads": 8, "d_model": 144, "d_ff": 512})
        assert model.config_obj.n_head == 9

    def test_create_model_without_download(self):
        """Construction is lazy: no backbone / weights are loaded."""
        model = create_model("lag_llama", config={"pred_len": 4})
        assert model._backbone is None and model.supports_quantiles


class _StubBackbone:
    """Stand-in for the backbone: records its inputs, predicts df=5, loc=1, scale=0.5 (scaled space)."""

    def __init__(self):
        self.inputs = []

    def __call__(self, feats):
        self.inputs.append(feats.clone())
        n, t, _ = feats.shape
        return torch.full((n, t), 5.0), torch.ones(n, t), torch.full((n, t), 0.5)


def _model_with_stub(pred_len: int = 3, **config):
    """Wrapper with the stub backbone injected."""
    model = create_model("lag_llama", config={"pred_len": pred_len, "seq_len": 64, **config})
    stub = _StubBackbone()
    object.__setattr__(model, "_backbone", stub)
    model._ensure_backbone = lambda device: None  # type: ignore[method-assign]
    return model, stub


# Robust scaling of 1..64 (padding ignored): median 32 (the lower median, as
# torch.nanmedian), IQR 48.25 - 16.75 = 31.5.
LOC, SCALE = 32.0, 31.5


def _ramp() -> np.ndarray:
    """The series 1..64 as a ``(1, 64, 1)`` window."""
    return np.arange(1, 65, dtype="float32").reshape(1, 64, 1)


class TestLagLlamaInputs:
    """The 92 features of each position, as in the official prepare_input."""

    def test_feature_layout_and_lag_zero_is_the_latest_value(self):
        """84 lags + log1p|loc|, log(scale) + 6 calendar features; lag 0 is the current value."""
        model, stub = _model_with_stub(pred_len=2)
        model._run_pretrained_predict(_ramp(), "cpu")
        first = stub.inputs[0]
        assert first.shape == (1, 32, 92)  # context_length positions
        assert first[0, -1, 0].item() == pytest.approx((64.0 - LOC) / SCALE)  # lag 0 = last value
        assert first[0, -1, 1].item() == pytest.approx((57.0 - LOC) / SCALE)  # lag 7
        assert first[0, 0, 84].item() == pytest.approx(np.log1p(LOC), rel=1e-6)
        assert first[0, 0, 85].item() == pytest.approx(np.log(SCALE), rel=1e-6)
        # Lags reaching before the series read the zero padding, scaled like the rest.
        assert first[0, -1, 83].item() == pytest.approx((0.0 - LOC) / SCALE)
        # The second step attends over one more position.
        assert stub.inputs[1].shape == (1, 33, 92)

    def test_greedy_forecast_is_the_student_t_mean_rescaled(self):
        """Greedy decoding appends loc + scale * mu."""
        model, _ = _model_with_stub(pred_len=2)
        out = model._run_pretrained_predict(_ramp(), "cpu")
        assert out.shape == (1, 2, 1) and out.dtype == np.float32
        assert out[0, 0, 0] == pytest.approx(LOC + SCALE * 1.0)

    def test_channels_and_windows_are_independent_series(self):
        """(B, L, C) is decoded as B*C univariate series in one batch; one backbone call per step."""
        model, stub = _model_with_stub(pred_len=3)
        x = np.random.default_rng(0).normal(10, 2, (2, 64, 4)).astype("float32")
        out = model._run_pretrained_predict(x, "cpu")
        assert out.shape == (2, 3, 4) and len(stub.inputs) == 3
        assert stub.inputs[0].shape[0] == 8
        single = model._run_pretrained_predict(x[1:2, :, 2:3], "cpu")
        assert np.allclose(single[0, :, 0], out[1, :, 2])

    def test_calendar_features_from_marks(self):
        """x_mark / y_mark with 6 features fill the last 6 inputs: past positions, then future ones."""
        model, stub = _model_with_stub(pred_len=2)
        marks = lag_llama_time_features(pd.date_range("2024-01-01", periods=66, freq="h"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # marks given: no warning
            model.predict(ForecastInput(x=torch.tensor(_ramp()), x_mark=torch.tensor(marks[None, :64]),
                                        y_mark=torch.tensor(marks[None, 64:])))
        assert torch.allclose(stub.inputs[0][0, -1, 86:], torch.tensor(marks[63]))
        assert torch.allclose(stub.inputs[1][0, -1, 86:], torch.tensor(marks[64]))

    def test_without_marks_the_features_are_zero_with_a_warning(self):
        """No marks (or marks of another encoding): zeros and a warning."""
        model, stub = _model_with_stub(pred_len=1)
        with pytest.warns(UserWarning, match="lag_llama_time_features"):
            model.predict(ForecastInput(x=torch.tensor(_ramp()), x_mark=torch.zeros(1, 64, 4)))
        assert torch.count_nonzero(stub.inputs[0][..., 86:]) == 0

    def test_time_features_match_gluonts(self):
        """Second, minute, hour, weekday, day of month and day of year, scaled to [-0.5, 0.5]."""
        f = lag_llama_time_features(["2024-03-05 13:30:15"])[0]
        expected = [15 / 59 - 0.5, 30 / 59 - 0.5, 13 / 23 - 0.5, 1 / 6 - 0.5, 4 / 30 - 0.5, 64 / 365 - 0.5]
        assert np.allclose(f, expected)


class TestLagLlamaDecoding:
    """Quantiles, sample paths, missing values and the scaler round trip."""

    def test_quantiles_greedy(self):
        """Greedy quantiles are the step's Student-t quantiles; the median is the point forecast."""
        from scipy.stats import t as student_t

        model, _ = _model_with_stub(pred_len=3)
        out = model.predict(ForecastInput(x=torch.tensor(_ramp()), return_quantiles=True))
        levels = out.metadata["quantile_levels"]
        assert out.quantiles.shape == (1, len(levels), 3, 1)
        assert torch.allclose(out.prediction, out.quantiles[:, levels.index(0.5)])
        assert (out.quantiles.diff(dim=1) > 0).all()  # increasing with the level
        q90 = LOC + SCALE * (1.0 + 0.5 * student_t.ppf(0.9, 5.0))
        assert out.quantiles[0, levels.index(0.9), 0, 0].item() == pytest.approx(q90, rel=1e-5)

    def test_sample_paths_are_seeded(self):
        """decoding='sample' is repeatable with the same seed and differs with another one."""
        x = np.random.default_rng(1).normal(10, 2, (1, 64, 2)).astype("float32")

        def run(**kw):
            """Sample-path forecast with the stub."""
            return _model_with_stub(pred_len=4, decoding="sample", num_samples=50, **kw)[0]._run_pretrained_predict(x, "cpu")

        assert np.array_equal(run(), run()) and not np.array_equal(run(), run(seed=7))
        model, stub = _model_with_stub(pred_len=1, decoding="sample", num_samples=50)
        model._run_pretrained_predict(x, "cpu")
        assert stub.inputs[0].shape[0] == 2 * 50  # one row per series and sample path

    def test_missing_values_are_unobserved(self):
        """NaNs in the history are ignored by the scaler, like the padding."""
        model, _ = _model_with_stub(pred_len=1)
        x = _ramp()
        x[0, 10, 0] = np.nan
        assert np.isfinite(model._run_pretrained_predict(x, "cpu")).all()

    def test_benchmark_scaler_round_trip(self):
        """With an injected scaler the prediction comes back in the engine's scaled space."""

        class Scaler:
            """Affine per-channel scaler with the StandardScaler interface."""

            def transform(self, a):
                return (a - 10.0) / 2.0

            def inverse_transform(self, a):
                return a * 2.0 + 10.0

        model, _ = _model_with_stub(pred_len=1)
        model._benchmark_scaler = Scaler()
        out = model.predict({"x": torch.tensor((_ramp() - 10.0) / 2.0)})
        assert out.prediction.item() == pytest.approx((LOC + SCALE - 10.0) / 2.0, rel=1e-5)

    def test_train_and_eval_steps_are_noops(self):
        """Zero-shot: train_step / eval_step do nothing and return NaN."""
        model, _ = _model_with_stub()
        assert np.isnan(model.train_step({}, None, None))
        assert np.isnan(model.eval_step({}, None)[0])


def _weights_cached() -> bool:
    """True when the Lag-Llama safetensors are in the HuggingFace cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache("time-series-foundation-models/Lag-Llama", "model.safetensors"), str)


@pytest.mark.pretrained_weights
@pytest.mark.skipif(not _weights_cached(), reason="Lag-Llama weights not in the HuggingFace cache")
def test_real_weights_forecast_an_hourly_series():
    """The real checkpoint loads strictly and forecasts a long hourly series about as well as seasonal naive.

    On this series the official implementation's error relative to seasonal
    naive is 0.94 (and the wrapper's forecasts equal the official ones to
    ~1e-6; see the PR). Zero-shot Lag-Llama is a weak forecaster on short or
    very regular series, so the bound is loose: it guards against a broken
    wrapper (the former one was 8-15x worse than other models), not against
    the model's own accuracy.
    """
    rng = np.random.default_rng(0)
    t = np.arange(1500)
    values = 50 + 20 * np.sin(2 * np.pi * t / 24) + 8 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 2, t.size)
    hist, truth = values[:-24], values[-24:]
    marks = lag_llama_time_features(pd.date_range("2021-01-04", periods=t.size, freq="h"))
    model = create_model("lag_llama", config={"pred_len": 24, "seq_len": hist.size})
    out = model.predict(ForecastInput(x=torch.tensor(hist[None, :, None], dtype=torch.float32),
                                      x_mark=torch.tensor(marks[None, :-24]), y_mark=torch.tensor(marks[None, -24:])))
    pred = out.prediction[0, :, 0].numpy()
    naive = hist[-24:]
    assert np.isfinite(pred).all()
    assert np.mean(np.abs(pred - truth)) < 1.5 * np.mean(np.abs(naive - truth))
