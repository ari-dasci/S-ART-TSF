"""Unit tests for ETSformer model"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.etsformer import ETSformer, ETSformerConfig
from s_transformers_lib.models.etsformer.modules import ETSEmbedding, Feedforward
from s_transformers_lib.models.etsformer.exponential_smoothing import ExponentialSmoothing, conv1d_fft
from s_transformers_lib.models.etsformer.encoder import (
    GrowthLayer, FourierLayer, LevelLayer, EncoderLayer, Encoder,
)
from s_transformers_lib.models.etsformer.decoder import DampingLayer, DecoderLayer, Decoder
from tests.test_utils import DataGenerator, ModelValidator


# ======================================================================
# Config tests
# ======================================================================

class TestETSformerConfig:
    """Test ETSformerConfig creation and serialisation."""

    def test_config_defaults(self):
        config = ETSformerConfig()
        assert config.seq_len == 96
        assert config.label_len == 48
        assert config.pred_len == 24
        assert config.enc_in == 7
        assert config.c_out == 7
        assert config.d_model == 512
        assert config.d_ff == 2048
        assert config.n_heads == 8
        assert config.e_layers == 2
        assert config.d_layers == 2
        assert config.K == 3
        assert config.dropout == 0.1
        assert config.activation == "sigmoid"
        assert config.std == 0.2

    def test_config_custom(self):
        config = ETSformerConfig(seq_len=48, pred_len=12, K=5, d_model=128)
        assert config.seq_len == 48
        assert config.pred_len == 12
        assert config.K == 5
        assert config.d_model == 128

    def test_config_to_dict(self):
        config = ETSformerConfig(seq_len=100, pred_len=50)
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["seq_len"] == 100
        assert d["pred_len"] == 50

    def test_config_from_dict(self):
        config = ETSformerConfig(seq_len=64, K=7)
        d = config.to_dict()
        restored = ETSformerConfig.from_dict(d)
        assert restored.seq_len == 64
        assert restored.K == 7


# ======================================================================
# Module tests
# ======================================================================

class TestETSEmbedding:
    def test_output_shape(self):
        emb = ETSEmbedding(c_in=7, d_model=64)
        x = torch.randn(2, 96, 7)
        out = emb(x)
        assert out.shape == (2, 96, 64)

    def test_no_nan(self):
        emb = ETSEmbedding(c_in=3, d_model=32)
        x = torch.randn(4, 48, 3)
        out = emb(x)
        ModelValidator.validate_no_nan_inf(out, "ETSEmbedding output")

    def test_different_seq_lengths(self):
        emb = ETSEmbedding(c_in=5, d_model=32)
        for T in [24, 48, 96, 192]:
            out = emb(torch.randn(2, T, 5))
            assert out.shape == (2, T, 32)


class TestFeedforward:
    def test_output_shape(self):
        ff = Feedforward(d_model=64, dim_feedforward=128)
        x = torch.randn(2, 96, 64)
        out = ff(x)
        assert out.shape == x.shape

    def test_relu_activation(self):
        ff = Feedforward(d_model=32, dim_feedforward=64, activation="relu")
        out = ff(torch.randn(2, 10, 32))
        assert out.shape == (2, 10, 32)


# ======================================================================
# Exponential smoothing tests
# ======================================================================

class TestConv1dFFT:
    def test_output_length_matches_f(self):
        f = torch.randn(2, 96, 4, 8)
        g = torch.randn(2, 96, 4, 8)
        out = conv1d_fft(f, g, dim=1)
        assert out.shape == f.shape

    def test_no_nan(self):
        f = torch.randn(1, 32, 2, 4)
        g = torch.randn(1, 32, 2, 4)
        out = conv1d_fft(f, g, dim=1)
        ModelValidator.validate_no_nan_inf(out, "conv1d_fft output")


class TestExponentialSmoothing:
    def test_output_shape(self):
        es = ExponentialSmoothing(dim=16, nhead=4)
        values = torch.randn(2, 96, 4, 16)
        out = es(values)
        assert out.shape == (2, 96, 4, 16)

    def test_weight_in_01(self):
        es = ExponentialSmoothing(dim=8, nhead=4)
        w = es.weight
        assert (w > 0).all()
        assert (w < 1).all()

    def test_get_exponential_weight_shapes(self):
        es = ExponentialSmoothing(dim=8, nhead=4)
        init_w, w = es.get_exponential_weight(96, torch.device("cpu"))
        assert init_w.shape == (1, 96, 4, 1)
        assert w.shape == (1, 96, 4, 1)

    def test_aux_mode(self):
        es = ExponentialSmoothing(dim=8, nhead=4, aux=True)
        values = torch.randn(2, 32, 4, 8)
        aux = torch.randn(2, 32, 4, 8)
        out = es(values, aux_values=aux)
        assert out.shape == (2, 32, 4, 8)
        ModelValidator.validate_no_nan_inf(out, "ES aux output")


# ======================================================================
# Encoder component tests
# ======================================================================

class TestGrowthLayer:
    def test_output_shape(self):
        layer = GrowthLayer(d_model=64, nhead=4)
        x = torch.randn(2, 96, 64)
        out, attn = layer(x)
        # Growth output has T+1 length (prepended z0)
        assert out.shape == (2, 97, 64)

    def test_attn_shape(self):
        layer = GrowthLayer(d_model=64, nhead=4)
        x = torch.randn(2, 48, 64)
        _, attn = layer(x)
        assert attn.shape == (1, 48, 4, 1)

    def test_no_nan(self):
        layer = GrowthLayer(d_model=32, nhead=2)
        x = torch.randn(2, 24, 32)
        out, _ = layer(x)
        ModelValidator.validate_no_nan_inf(out, "GrowthLayer output")


class TestFourierLayer:
    def test_output_shape(self):
        layer = FourierLayer(d_model=64, pred_len=24, k=3)
        x = torch.randn(2, 96, 64)
        out, attn = layer(x)
        # Fourier extrapolates to T + pred_len
        assert out.shape == (2, 120, 64)
        assert attn is None

    def test_different_seq_lengths(self):
        layer = FourierLayer(d_model=32, pred_len=12, k=2)
        for T in [24, 48, 96]:
            out, _ = layer(torch.randn(1, T, 32))
            assert out.shape == (1, T + 12, 32)

    def test_odd_even_seq_len(self):
        layer = FourierLayer(d_model=16, pred_len=8, k=2)
        out_even, _ = layer(torch.randn(1, 32, 16))
        assert out_even.shape == (1, 40, 16)
        out_odd, _ = layer(torch.randn(1, 33, 16))
        assert out_odd.shape == (1, 41, 16)


class TestLevelLayer:
    def test_output_shape(self):
        layer = LevelLayer(d_model=64, c_out=7)
        level = torch.randn(2, 96, 7)
        growth = torch.randn(2, 96, 64)
        season = torch.randn(2, 96, 64)
        out = layer(level, growth, season)
        assert out.shape == (2, 96, 7)

    def test_no_nan(self):
        layer = LevelLayer(d_model=32, c_out=3)
        level = torch.randn(1, 48, 3)
        growth = torch.randn(1, 48, 32)
        season = torch.randn(1, 48, 32)
        out = layer(level, growth, season)
        ModelValidator.validate_no_nan_inf(out, "LevelLayer output")


class TestEncoderLayer:
    @pytest.fixture
    def layer(self):
        return EncoderLayer(
            d_model=64, nhead=4, c_out=7,
            seq_len=96, pred_len=24, k=3,
            dim_feedforward=128, dropout=0.0,
        )

    def test_output_shapes(self, layer):
        res = torch.randn(2, 96, 64)
        level = torch.randn(2, 96, 7)
        res_out, level_out, growth, season, s_attn, g_attn = layer(res, level)
        assert res_out.shape == (2, 96, 64)
        assert level_out.shape == (2, 96, 7)
        assert growth.shape == (2, 97, 64)
        assert season.shape == (2, 120, 64)

    def test_no_nan(self, layer):
        res = torch.randn(2, 96, 64)
        level = torch.randn(2, 96, 7)
        res_out, level_out, growth, season, _, _ = layer(res, level)
        for name, t in [("res", res_out), ("level", level_out),
                         ("growth", growth), ("season", season)]:
            ModelValidator.validate_no_nan_inf(t, name)


class TestEncoder:
    def test_output_lists_length(self):
        layers = [
            EncoderLayer(64, 4, 7, 96, 24, 3, dim_feedforward=128, dropout=0.0)
            for _ in range(3)
        ]
        enc = Encoder(layers)
        res = torch.randn(2, 96, 64)
        level = torch.randn(2, 96, 7)
        lvl, growths, seasons, s_attns, g_attns = enc(res, level)
        assert len(growths) == 3
        assert len(seasons) == 3
        assert lvl.shape == (2, 96, 7)


# ======================================================================
# Decoder component tests
# ======================================================================

class TestDampingLayer:
    def test_output_shape(self):
        layer = DampingLayer(pred_len=24, nhead=4)
        x = torch.randn(2, 1, 64)
        out, factors = layer(x)
        assert out.shape == (2, 24, 64)
        assert factors.shape == (24, 4)

    def test_damping_factor_in_01(self):
        layer = DampingLayer(pred_len=12, nhead=4)
        phi = layer.damping_factor
        assert (phi > 0).all()
        assert (phi < 1).all()


class TestDecoderLayer:
    def test_output_shapes(self):
        layer = DecoderLayer(d_model=64, nhead=4, c_out=7, pred_len=24)
        growth = torch.randn(2, 97, 64)
        season = torch.randn(2, 120, 64)
        g_out, s_out, damping = layer(growth, season)
        assert g_out.shape == (2, 24, 64)
        assert s_out.shape == (2, 24, 64)


class TestDecoder:
    def test_output_shapes(self):
        layers = [
            DecoderLayer(d_model=64, nhead=4, c_out=7, pred_len=24)
            for _ in range(2)
        ]
        dec = Decoder(layers)
        growths = [torch.randn(2, 97, 64) for _ in range(2)]
        seasons = [torch.randn(2, 120, 64) for _ in range(2)]
        g_pred, s_pred, dampings = dec(growths, seasons)
        assert g_pred.shape == (2, 24, 7)
        assert s_pred.shape == (2, 24, 7)
        assert len(dampings) == 2


# ======================================================================
# Full model tests
# ======================================================================

def _make_config(**kwargs):
    defaults = dict(
        seq_len=96, label_len=48, pred_len=24,
        enc_in=7, c_out=7,
        d_model=64, n_heads=4,
        e_layers=2, d_layers=2,
        d_ff=128, K=3, dropout=0.0,
    )
    defaults.update(kwargs)
    return ETSformerConfig(**defaults)


def _make_model(**kwargs):
    return ETSformer(_make_config(**kwargs))


class TestETSformerInit:
    """Test model initialisation."""

    def test_creation_with_config(self):
        model = _make_model()
        assert isinstance(model, ETSformer)

    def test_creation_with_dict(self):
        cfg = _make_config().to_dict()
        model = ETSformer(cfg)
        assert isinstance(model, ETSformer)

    def test_has_required_attributes(self):
        model = _make_model()
        assert hasattr(model, "enc_embedding")
        assert hasattr(model, "encoder")
        assert hasattr(model, "decoder")
        assert hasattr(model, "transform")

    def test_parameter_count_positive(self):
        model = _make_model()
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_e_layers_must_equal_d_layers(self):
        with pytest.raises(AssertionError, match="e_layers == d_layers"):
            _make_model(e_layers=3, d_layers=2)

    def test_repr(self):
        model = _make_model()
        text = repr(model)
        assert "ETSformer" in text
        assert "d_model=64" in text


class TestETSformerForward:
    """Test forward pass."""

    @pytest.fixture
    def model(self):
        return _make_model()

    def test_output_shape(self, model):
        x = torch.randn(2, 96, 7)
        out = model(x)
        assert out.shape == (2, 24, 7)

    def test_output_shape_with_ignored_args(self, model):
        """ETSformer ignores marks and decoder input."""
        x = torch.randn(2, 96, 7)
        x_mark = torch.randn(2, 96, 4)
        dec = torch.randn(2, 72, 7)
        dec_mark = torch.randn(2, 72, 4)
        out = model(x, x_mark, dec, dec_mark)
        assert out.shape == (2, 24, 7)

    def test_no_nan_inf(self, model):
        x = torch.randn(2, 96, 7)
        out = model(x)
        ModelValidator.validate_no_nan_inf(out, "ETSformer output")

    def test_different_batch_sizes(self, model):
        for bs in [1, 2, 4, 8]:
            out = model(torch.randn(bs, 96, 7))
            assert out.shape == (bs, 24, 7)

    def test_different_pred_lens(self):
        for pred_len in [12, 24, 48, 96]:
            m = _make_model(pred_len=pred_len)
            out = m(torch.randn(2, 96, 7))
            assert out.shape == (2, pred_len, 7)

    def test_different_seq_lens(self):
        for seq_len in [48, 96, 192]:
            m = _make_model(seq_len=seq_len)
            out = m(torch.randn(2, seq_len, 7))
            assert out.shape == (2, 24, 7)

    def test_single_feature(self):
        m = _make_model(enc_in=1, c_out=1)
        out = m(torch.randn(2, 96, 1))
        assert out.shape == (2, 24, 1)

    def test_many_features(self):
        m = _make_model(enc_in=32, c_out=32, n_heads=8, d_model=64)
        out = m(torch.randn(2, 96, 32))
        assert out.shape == (2, 24, 32)


class TestETSformerTraining:
    """Test train_step."""

    @pytest.fixture
    def setup(self):
        model = _make_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    def _batch(self, bs=2, seq_len=96, pred_len=24, n_feat=7):
        return {
            "x": torch.randn(bs, seq_len, n_feat),
            "y": torch.randn(bs, pred_len, n_feat),
        }

    def test_train_step_returns_loss(self, setup):
        model, opt, loss_fn = setup
        loss = model.train_step(self._batch(), opt, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0

    def test_train_step_updates_params(self, setup):
        model, opt, loss_fn = setup
        initial = [p.clone() for p in model.parameters()]
        model.train_step(self._batch(), opt, loss_fn)
        changed = any(
            not torch.allclose(i, c) for i, c in zip(initial, model.parameters())
        )
        assert changed, "Parameters were not updated during training"

    def test_gradient_flow(self, setup):
        model, opt, loss_fn = setup
        model.train_step(self._batch(), opt, loss_fn)
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters()
        )
        assert has_grad, "No gradients found after train_step"

    def test_no_nan_gradients(self, setup):
        model, opt, loss_fn = setup
        model.train_step(self._batch(), opt, loss_fn)
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert not torch.isnan(p.grad).any(), f"NaN grad in {name}"

    def test_multiple_steps(self, setup):
        model, opt, loss_fn = setup
        losses = []
        for _ in range(5):
            loss = model.train_step(self._batch(), opt, loss_fn)
            losses.append(loss)
        assert all(isinstance(l, float) for l in losses)


class TestETSformerEval:
    """Test eval_step."""

    @pytest.fixture
    def setup(self):
        model = _make_model()
        loss_fn = nn.MSELoss()
        return model, loss_fn

    def _batch(self, bs=2, seq_len=96, pred_len=24, n_feat=7):
        return {
            "x": torch.randn(bs, seq_len, n_feat),
            "y": torch.randn(bs, pred_len, n_feat),
        }

    def test_eval_step_returns_loss_and_metrics(self, setup):
        model, loss_fn = setup
        model.eval()
        loss, metrics = model.eval_step(self._batch(), loss_fn)
        assert isinstance(loss, float)
        assert isinstance(metrics, dict)
        assert "predictions" in metrics

    def test_eval_predictions_shape(self, setup):
        model, loss_fn = setup
        model.eval()
        _, metrics = model.eval_step(self._batch(), loss_fn)
        assert metrics["predictions"].shape == (2, 24, 7)

    def test_eval_no_gradients(self, setup):
        model, loss_fn = setup
        model.eval()
        model.eval_step(self._batch(), loss_fn)
        for p in model.parameters():
            assert p.grad is None

    def test_eval_deterministic(self, setup):
        model, loss_fn = setup
        model.eval()
        batch = self._batch()
        _, m1 = model.eval_step(batch, loss_fn)
        _, m2 = model.eval_step(batch, loss_fn)
        assert torch.allclose(m1["predictions"], m2["predictions"])


class TestETSformerNumericalStability:
    """Test numerical stability under edge-case inputs."""

    @pytest.fixture
    def model(self):
        return _make_model(dropout=0.0)

    def test_zero_input(self, model):
        model.eval()
        x = torch.zeros(2, 96, 7)
        out = model(x)
        ModelValidator.validate_no_nan_inf(out, "zero input output")

    def test_large_input(self, model):
        model.eval()
        x = torch.randn(2, 96, 7) * 100
        out = model(x)
        ModelValidator.validate_no_nan_inf(out, "large input output")

    def test_small_input(self, model):
        model.eval()
        x = torch.randn(2, 96, 7) * 1e-6
        out = model(x)
        ModelValidator.validate_no_nan_inf(out, "small input output")

    def test_constant_input(self, model):
        model.eval()
        x = torch.ones(2, 96, 7) * 5.0
        out = model(x)
        ModelValidator.validate_no_nan_inf(out, "constant input output")


class TestETSformerConfigurations:
    """Test various model configuration combinations."""

    @pytest.mark.parametrize("e_layers", [1, 2, 3])
    def test_layer_depths(self, e_layers):
        m = _make_model(e_layers=e_layers, d_layers=e_layers)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    @pytest.mark.parametrize("n_heads", [1, 2, 4, 8])
    def test_head_counts(self, n_heads):
        m = _make_model(d_model=64, n_heads=n_heads)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    @pytest.mark.parametrize("K", [1, 3, 5])
    def test_top_k_frequencies(self, K):
        m = _make_model(K=K)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    def test_minimal_model(self):
        m = _make_model(
            seq_len=24, enc_in=1, c_out=1,
            d_model=16, n_heads=2, e_layers=1, d_layers=1,
            d_ff=32, K=1,
        )
        out = m(torch.randn(1, 24, 1))
        assert out.shape == (1, 24, 1)

    @pytest.mark.parametrize("activation", ["sigmoid", "relu"])
    def test_activations(self, activation):
        m = _make_model(activation=activation)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)
