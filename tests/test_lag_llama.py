"""Unit tests for the zero-shot Lag-Llama wrapper (official pretrained weights).

These tests exercise the wrapper's logic (config, registration and aliases,
per-channel autoregressive decoding, scaling round trip) WITHOUT downloading
the pretrained weights: the backbone is replaced by a light stub.
"""

import numpy as np
import pytest
import torch

from s_transformers_lib.models import create_model, get_config_class, list_models
from s_transformers_lib.models.lag_llama import (
    LagLlama,
    LagLlamaConfig,
    LagLlamaPretrained,
    LagLlamaPretrainedConfig,
)


class TestLagLlamaConfig:
    """Configuration defaults and validation."""

    def test_default_values_match_the_checkpoint(self):
        """Defaults match the official checkpoint shapes."""
        c = LagLlamaConfig()
        assert c.hf_repo == "time-series-foundation-models/Lag-Llama"
        assert (c.d_model, c.n_layers, c.n_heads, c.d_ff) == (144, 8, 8, 512)
        assert len(c.lags_seq) == 90

    def test_invalid_values_raise(self):
        """Invalid sizes are rejected."""
        with pytest.raises(ValueError):
            LagLlamaConfig(pred_len=0)
        with pytest.raises(ValueError):
            LagLlamaConfig(d_model=145, n_heads=8)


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

    def test_create_model_without_download(self):
        """Construction is lazy: no backbone / weights are loaded."""
        model = create_model("lag_llama", config={"pred_len": 4})
        assert model._backbone is None

    def test_declares_zeroshot_capabilities(self):
        """Declared as a zero-shot pretrained model."""
        from s_transformers_lib.models.lag_llama.config import CAPABILITIES
        assert CAPABILITIES.is_pretrained_zeroshot is True


class _StubBackbone:
    """Stand-in for the LLaMA backbone: predicts 1.0 (normalised) at every step."""

    def __init__(self):
        self.calls = 0

    def __call__(self, feats):
        self.calls += 1
        B, T, _ = feats.shape
        loc = torch.ones(B, T, 1)
        return loc, torch.ones(B, T, 1), torch.ones(B, T, 1)


def _model_with_stub(pred_len: int = 3):
    """Wrapper with the stub backbone injected."""
    model = create_model("lag_llama", config={"pred_len": pred_len, "seq_len": 64})
    stub = _StubBackbone()
    object.__setattr__(model, "_backbone", stub)
    model._ensure_backbone = lambda device: None  # type: ignore[method-assign]
    return model, stub


class TestLagLlamaPredict:
    """Autoregressive decoding and scaling."""

    def test_output_shape_and_autoregressive_steps(self):
        """Output is (B, pred_len, C); one backbone call per step and channel."""
        model, stub = _model_with_stub(pred_len=3)
        x = np.abs(np.random.randn(2, 64, 4)).astype("float32") + 1.0
        out = model._run_pretrained_predict(x, "cpu")
        assert out.shape == (2, 3, 4) and out.dtype == np.float32
        assert stub.calls == 3 * 4   # pred_len steps x channels

    def test_prediction_is_rescaled_to_the_original_range(self):
        """A normalised prediction of 1.0 maps back to the series' mean-abs scale."""
        model, _ = _model_with_stub(pred_len=2)
        x = np.full((1, 64, 1), 5.0, dtype="float32")   # mean-abs scale = 5
        out = model._run_pretrained_predict(x, "cpu")
        assert np.allclose(out, 5.0)

    def test_train_and_eval_steps_are_noops(self):
        """Zero-shot: train_step / eval_step do nothing and return NaN."""
        model, _ = _model_with_stub()
        assert np.isnan(model.train_step({}, None, None))
        assert np.isnan(model.eval_step({}, None)[0])
