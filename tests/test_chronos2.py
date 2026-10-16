"""Unit tests for Chronos-2 (official pretrained weights, zero-shot wrapper).

These tests exercise the wrapper's logic (config, capabilities, registration,
multivariate / univariate tensor layout and median selection) WITHOUT
downloading the pretrained weights: the pipeline is replaced by a light stub
that records what it receives.
"""

import numpy as np
import pytest
import torch

from s_transformers_lib.models import create_model, get_config_class, list_models
from s_transformers_lib.models.chronos2 import (
    Chronos2,
    Chronos2Config,
)


class TestChronos2Config:
    """Configuration defaults and validation."""

    def test_default_values(self):
        """Defaults point at the official checkpoint in multivariate mode."""
        c = Chronos2Config()
        assert c.model_id == "amazon/chronos-2"
        assert c.multivariate is True
        assert c.torch_dtype == "float32"

    def test_custom_values(self):
        """Custom values are stored."""
        c = Chronos2Config(seq_len=64, pred_len=12, enc_in=3, c_out=3, multivariate=False)
        assert (c.seq_len, c.pred_len, c.enc_in, c.multivariate) == (64, 12, 3, False)

    def test_invalid_values_raise(self):
        """Invalid sizes and dtypes are rejected."""
        with pytest.raises(ValueError):
            Chronos2Config(pred_len=0)
        with pytest.raises(ValueError):
            Chronos2Config(enc_in=0)
        with pytest.raises(ValueError):
            Chronos2Config(torch_dtype="int8")
        with pytest.raises(ValueError):
            Chronos2Config(predict_batch_size=0)


class TestChronos2Registration:
    """Registry and capability declaration."""

    def test_registered(self):
        """``chronos2`` is the pretrained wrapper; the former name is an alias."""
        assert "chronos2" in list_models()
        assert "chronos2_pretrained" not in list_models()
        assert get_config_class("chronos2") is Chronos2Config
        assert isinstance(create_model("chronos2_pretrained", config={"pred_len": 4}), Chronos2)

    def test_create_model_without_download(self):
        """Construction is lazy: no pipeline / weights are loaded."""
        model = create_model("chronos2", config={"seq_len": 32, "pred_len": 8,
                                                              "enc_in": 2, "c_out": 2, "unknown": 1})
        assert isinstance(model, Chronos2)
        assert model._pipeline is None

    def test_declares_zeroshot_capabilities(self):
        """Declared as a zero-shot pretrained model."""
        from s_transformers_lib.models.chronos2.config import CAPABILITIES
        assert CAPABILITIES.is_pretrained_zeroshot is True
        assert CAPABILITIES.family == "pretrained_zeroshot"


class _StubPipeline:
    """Stand-in for Chronos2Pipeline: records inputs, returns known quantiles."""

    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(self):
        self.calls = []

    def predict(self, inputs, prediction_length, batch_size, **kwargs):
        self.calls.append({"shape": tuple(inputs.shape), "batch_size": batch_size})
        out = []
        for task in inputs:  # task: (n_variates, L)
            n_var = task.shape[0]
            q = torch.zeros(n_var, len(self.quantiles), prediction_length)
            for i in range(len(self.quantiles)):
                q[:, i, :] = float(i)
            # Encode the variate's last observed value in the median so the
            # test can check that channels are not mixed up.
            q[:, 4, :] = task[:, -1:].float()
            out.append(q)
        return out


def _model_with_stub(multivariate: bool, enc_in: int = 3):
    """Wrapper with the stub pipeline injected."""
    model = create_model("chronos2", config=Chronos2Config(
        seq_len=16, pred_len=5, enc_in=enc_in, c_out=enc_in, multivariate=multivariate,
        predict_batch_size=2))
    stub = _StubPipeline()
    object.__setattr__(model, "_pipeline", stub)
    model._ensure_pipeline = lambda device: None  # type: ignore[method-assign]
    return model, stub


class TestChronos2Predict:
    """Layout conversion and median selection."""

    @pytest.mark.parametrize("multivariate", [True, False])
    def test_output_shape_and_channel_order(self, multivariate):
        """Output is (B, pred_len, C) and channel c gets channel c's forecast."""
        model, _ = _model_with_stub(multivariate)
        x = np.random.randn(4, 16, 3).astype("float32")
        out = model._run_pretrained_predict(x, "cpu")
        assert out.shape == (4, 5, 3) and out.dtype == np.float32
        expected = np.repeat(x[:, -1:, :], 5, axis=1)   # median = last value per channel
        assert np.allclose(out, expected)

    def test_multivariate_mode_passes_windows_as_multivariate_tasks(self):
        """Multivariate mode sends (B, C, L); univariate mode sends (B*C, 1, L)."""
        mv, mv_stub = _model_with_stub(True)
        uv, uv_stub = _model_with_stub(False)
        x = np.random.randn(4, 16, 3).astype("float32")
        mv._run_pretrained_predict(x, "cpu")
        uv._run_pretrained_predict(x, "cpu")
        assert mv_stub.calls[0]["shape"] == (4, 3, 16)
        assert uv_stub.calls[0]["shape"] == (12, 1, 16)

    def test_batch_size_holds_one_multivariate_task(self):
        """The pipeline batch is raised to the number of channels."""
        model, stub = _model_with_stub(True, enc_in=7)
        model._run_pretrained_predict(np.random.randn(2, 16, 7).astype("float32"), "cpu")
        assert stub.calls[0]["batch_size"] == 7

    def test_predict_api_returns_forecast_output(self):
        """The public predict() works end to end with the stub (no scaler)."""
        model, _ = _model_with_stub(True)
        out = model.predict({"x": torch.randn(2, 16, 3)})
        assert out.prediction.shape == (2, 5, 3)
        assert torch.isfinite(out.prediction).all()

    @pytest.mark.parametrize("multivariate", [True, False])
    def test_quantiles_on_request(self, multivariate):
        """return_quantiles=True gives (B, Q, pred_len, C) quantiles, their levels, and the median as prediction."""
        model, _ = _model_with_stub(multivariate)
        x = torch.randn(2, 16, 3)
        out = model.predict({"x": x, "return_quantiles": True})
        assert out.quantiles.shape == (2, 9, 5, 3)
        assert out.metadata["quantile_levels"] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        assert torch.equal(out.prediction, out.quantiles[:, 4])
        assert torch.allclose(out.prediction, x[:, -1:, :].expand(-1, 5, -1))  # channel order kept
        assert torch.equal(out.quantiles[1, 2], torch.full((5, 3), 2.0))

    def test_train_and_eval_steps_are_noops(self):
        """Zero-shot: train_step / eval_step do nothing and return NaN."""
        model, _ = _model_with_stub(True)
        assert np.isnan(model.train_step({}, None, None))
        assert np.isnan(model.eval_step({}, None)[0])
