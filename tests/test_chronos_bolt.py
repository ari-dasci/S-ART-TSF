"""Unit tests for Chronos-Bolt (official pretrained weights, zero-shot wrapper).

The wrapper's logic (config, registration, channel layout and median selection)
is tested WITHOUT loading the pretrained weights: the pipeline is replaced by a
light stub that records what it receives. Real-weight inference is covered by
``tests/test_predict_api.py`` and the MCP contract tests when the weights are in
the HuggingFace cache.
"""

import numpy as np
import pytest
import torch

from s_transformers_lib import capabilities
from s_transformers_lib.models import create_model, get_config_class, list_models
from s_transformers_lib.models.chronos_bolt import ChronoBoltConfig, ChronoBoltPretrained


class TestChronosBoltConfig:
    """Configuration defaults and validation."""

    def test_default_values(self):
        """Defaults point at the small official checkpoint in float32."""
        c = ChronoBoltConfig()
        assert c.model_id == "amazon/chronos-bolt-small"
        assert c.torch_dtype == "float32"
        assert (c.seq_len, c.pred_len) == (512, 96)

    def test_custom_values(self):
        """Custom values are stored."""
        c = ChronoBoltConfig(seq_len=64, pred_len=12, enc_in=3, c_out=3, model_id="amazon/chronos-bolt-tiny")
        assert (c.seq_len, c.pred_len, c.enc_in, c.model_id) == (64, 12, 3, "amazon/chronos-bolt-tiny")

    def test_invalid_values_raise(self):
        """Invalid sizes and dtypes are rejected."""
        with pytest.raises(ValueError):
            ChronoBoltConfig(pred_len=0)
        with pytest.raises(ValueError):
            ChronoBoltConfig(enc_in=0)
        with pytest.raises(ValueError):
            ChronoBoltConfig(torch_dtype="int8")

    def test_to_dict_round_trip(self):
        """to_dict() gives the fields back."""
        c = ChronoBoltConfig(pred_len=7)
        assert ChronoBoltConfig(**c.to_dict()) == c


class TestChronosBoltRegistration:
    """Registry, aliases and capability declaration."""

    def test_registered_with_aliases(self):
        """``chronos_bolt`` is registered and its spelling variants resolve to it."""
        assert "chronos_bolt" in list_models()
        assert get_config_class("chronos_bolt") is ChronoBoltConfig
        for alias in ("chronos-bolt", "Chronos-Bolt", "chronosbolt"):
            assert get_config_class(alias) is ChronoBoltConfig

    def test_creation_is_lazy(self):
        """Construction loads no pipeline; dict configs drop unknown keys."""
        model = create_model("chronos_bolt", config={"pred_len": 8, "enc_in": 2, "c_out": 2, "unknown": 1})
        assert isinstance(model, ChronoBoltPretrained)
        assert model._pipeline is None

    def test_declares_zeroshot_capabilities(self):
        """Declared as a zero-shot pretrained model, univariate and multivariate."""
        caps = capabilities("chronos_bolt")
        assert caps.is_pretrained_zeroshot and caps.family == "pretrained_zeroshot"
        assert caps.supports_univariate and caps.supports_regular_mts
        assert not caps.requires_time_marks


class _StubBoltPipeline:
    """Stand-in for ChronosBoltPipeline: records inputs, returns known quantiles."""

    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(self):
        self.calls = []

    def predict(self, x, prediction_length, limit_prediction_length=True):
        """Return (N, 9, pred_len) with the series' last value as the median."""
        self.calls.append({"shape": tuple(x.shape), "limit": limit_prediction_length})
        q = torch.arange(len(self.quantiles), dtype=torch.float32).view(1, -1, 1)
        q = q.expand(x.shape[0], -1, prediction_length).clone()
        q[:, 4, :] = x[:, -1:].float()
        return q


def _model_with_stub(enc_in: int = 3, pred_len: int = 5):
    """Wrapper with the stub pipeline injected (no weights)."""
    model = create_model("chronos_bolt", config=ChronoBoltConfig(seq_len=16, pred_len=pred_len, enc_in=enc_in, c_out=enc_in))
    stub = _StubBoltPipeline()
    object.__setattr__(model, "_pipeline", stub)
    model._ensure_pipeline = lambda device: None  # type: ignore[method-assign]
    return model, stub


class TestChronosBoltPredict:
    """Layout conversion and median selection."""

    def test_output_shape_and_channel_order(self):
        """Output is (B, pred_len, C) and channel c gets channel c's forecast."""
        model, _ = _model_with_stub()
        x = np.random.randn(4, 16, 3).astype("float32")
        out = model._run_pretrained_predict(x, "cpu")
        assert out.shape == (4, 5, 3) and out.dtype == np.float32
        assert np.allclose(out, np.repeat(x[:, -1:, :], 5, axis=1))

    def test_channels_are_forecast_as_independent_series(self):
        """(B, L, C) reaches the pipeline as B*C univariate series of length L."""
        model, stub = _model_with_stub(enc_in=3)
        model._run_pretrained_predict(np.random.randn(4, 16, 3).astype("float32"), "cpu")
        assert stub.calls[0]["shape"] == (12, 16)
        assert stub.calls[0]["limit"] is False  # long horizons are allowed (extrapolated)

    def test_predict_api_returns_forecast_output(self):
        """The public predict() works end to end with the stub (no scaler)."""
        model, _ = _model_with_stub()
        out = model.predict({"x": torch.randn(2, 16, 3)})
        assert out.prediction.shape == (2, 5, 3)
        assert torch.isfinite(out.prediction).all()

    def test_quantiles_on_request(self):
        """return_quantiles=True gives (B, Q, pred_len, C) quantiles, their levels, and the median as prediction."""
        model, _ = _model_with_stub()
        x = torch.randn(2, 16, 3)
        out = model.predict({"x": x, "return_quantiles": True})
        assert out.quantiles.shape == (2, 9, 5, 3)
        assert out.metadata["quantile_levels"] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        assert torch.equal(out.prediction, out.quantiles[:, 4])
        assert torch.allclose(out.prediction, x[:, -1:, :].expand(-1, 5, -1))  # channel order kept
        assert torch.equal(out.quantiles[0, 8], torch.full((5, 3), 8.0))
        assert model.predict({"x": x}).quantiles is None  # not asked for: point forecast only

    def test_quantiles_follow_the_benchmark_scaler(self):
        """With an injected scaler, quantiles are returned in the scaled space like the prediction."""
        class Scaler:
            """Per-channel affine scaler with the StandardScaler interface."""

            mean, std = np.array([5.0, -2.0, 1.0]), np.array([10.0, 3.0, 0.5])

            def transform(self, a):
                return (a - self.mean) / self.std

            def inverse_transform(self, a):
                return a * self.std + self.mean

        model, _ = _model_with_stub()
        scaler = Scaler()
        model._benchmark_scaler = scaler
        out = model.predict({"x": torch.randn(2, 16, 3), "return_quantiles": True})
        q_orig = scaler.inverse_transform(out.quantiles[0, 8].numpy())
        assert np.allclose(q_orig, 8.0, atol=1e-4)

    def test_forward_is_not_used(self):
        """Inference goes through predict(); calling forward() raises an error."""
        model, _ = _model_with_stub()
        with pytest.raises(NotImplementedError):
            model.forward(torch.randn(1, 16, 3))

    def test_train_and_eval_steps_are_noops(self):
        """Zero-shot: fit() / train_step / eval_step do nothing."""
        model, _ = _model_with_stub()
        assert np.isnan(model.train_step({}, None, None))
        assert np.isnan(model.eval_step({}, None)[0])
        assert model.fit(None) is model

    def test_constant_and_large_series_stay_finite(self):
        """Constant and large-magnitude inputs give finite outputs (stub median = last value)."""
        model, _ = _model_with_stub(enc_in=1)
        for x in (np.zeros((1, 16, 1), "float32"), np.full((1, 16, 1), 1e6, "float32")):
            assert np.isfinite(model._run_pretrained_predict(x, "cpu")).all()
