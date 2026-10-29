"""Unit tests for the zero-shot Toto 2.0 pretrained wrapper.

These tests exercise the wrapper's logic (config, capabilities, tensor layout
conversion and quantile selection) WITHOUT the optional ``toto-2`` package
(Python 3.12+) or any weight download: the pretrained model is replaced by a
light stub.
"""

import dataclasses

import types

import numpy as np
import pytest
import torch

from s_transformers_lib.models import create_model, get_config_class, list_models
from s_transformers_lib.models.toto2 import Toto2, Toto2Config


class TestToto2Config:
    def test_default_values(self):
        c = Toto2Config()
        assert c.seq_len == 512
        assert c.pred_len == 96
        assert c.model_id == "Datadog/Toto-2.0-22m"
        assert c.decode_block_size == 768

    def test_custom_values(self):
        c = Toto2Config(seq_len=256, pred_len=48, enc_in=3, c_out=3, model_id="Datadog/Toto-2.0-4m")
        assert (c.seq_len, c.pred_len, c.enc_in, c.model_id) == (256, 48, 3, "Datadog/Toto-2.0-4m")

    def test_validation(self):
        with pytest.raises(ValueError):
            Toto2Config(pred_len=0)
        with pytest.raises(ValueError):
            Toto2Config(enc_in=0)


class TestToto2Capabilities:
    def test_declares_zeroshot_capabilities(self):
        from s_transformers_lib.models.toto2.config import CAPABILITIES

        assert CAPABILITIES.family == "pretrained_zeroshot"
        assert CAPABILITIES.is_pretrained_zeroshot is True
        assert CAPABILITIES.requires_time_marks is False
        assert CAPABILITIES.supports_regular_mts is True


class TestToto2Registration:
    def test_registered(self):
        assert "toto2" in list_models()
        assert get_config_class("toto2") is Toto2Config

    def test_create_model_builds_without_toto_package(self):
        # Construction must not require the optional toto-2 package (lazy import).
        # (the import is lazy, only on the first predict).
        model = create_model("toto2", config=Toto2Config(seq_len=128, pred_len=24, enc_in=2, c_out=2))
        assert isinstance(model, Toto2)
        assert model._model_id == "Datadog/Toto-2.0-22m"


class _StubToto:
    """Stand-in for toto2.Toto2Model.forecast: returns known quantiles and records its inputs."""

    config = types.SimpleNamespace(patch_size=32)

    def forecast(self, inputs, horizon, **kwargs):
        self.inputs, self.kwargs = inputs, kwargs
        target = inputs["target"]              # (B, C, L)
        B, C, _ = target.shape
        # (9, B, C, horizon); make the median level (index 4) uniquely identifiable.
        q = torch.zeros(9, B, C, horizon)
        for i in range(9):
            q[i] = float(i)
        return q


class TestToto2Predict:
    def test_run_pretrained_predict_layout_and_median(self):
        model = create_model("toto2", config=Toto2Config(seq_len=64, pred_len=16, enc_in=3, c_out=3))
        # Inject the stub so no toto-2 package / weights / Python 3.12 are needed.
        model._toto = _StubToto()
        model._ensure_model = lambda device: None  # type: ignore[method-assign]

        x = np.random.randn(2, 64, 3).astype("float32")  # (B, L, C)
        out = model._run_pretrained_predict(x, "cpu")

        # Output must be (B, pred_len, C) and equal to the 0.5-quantile (index 4).
        assert out.shape == (2, 16, 3)
        assert out.dtype == np.float32
        assert np.allclose(out, 4.0)

    def test_short_context_is_left_padded_as_unobserved(self):
        # Toto reads the context in 32-step patches: a 24-step context is padded to 32 with
        # unobserved positions, and the decode block is a multiple of the patch.
        model = create_model("toto2", config=Toto2Config(seq_len=24, pred_len=14, enc_in=2, c_out=2))
        stub = _StubToto()
        model._toto = stub
        model._ensure_model = lambda device: None  # type: ignore[method-assign]

        x = np.arange(2 * 24 * 2, dtype="float32").reshape(2, 24, 2)
        out = model._run_pretrained_predict(x, "cpu")

        assert out.shape == (2, 14, 2)
        target, mask = stub.inputs["target"], stub.inputs["target_mask"]
        assert target.shape == (2, 2, 32) and mask.shape == (2, 2, 32)
        assert not mask[..., :8].any() and mask[..., 8:].all()
        assert torch.equal(target[..., 8:], torch.tensor(x.transpose(0, 2, 1)))
        assert stub.kwargs["has_missing_values"] is True
        assert stub.kwargs["decode_block_size"] % 32 == 0
