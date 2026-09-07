"""Unit tests for iTransformer model"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.itransformer import (
    iTransformer, iTransformerConfig,
    InvertedEmbedding, MultiHeadAttention, FeedForward,
    EncoderLayer, Encoder,
)
from tests.test_utils import DataGenerator, ModelValidator


# ======================================================================
# Config tests
# ======================================================================

class TestiTransformerConfig:
    """Test iTransformerConfig creation and serialisation."""

    def test_config_defaults(self):
        config = iTransformerConfig()
        assert config.seq_len == 96
        assert config.pred_len == 24
        assert config.enc_in == 7
        assert config.c_out == 7
        assert config.d_model == 512
        assert config.d_ff == 2048
        assert config.n_heads == 8
        assert config.e_layers == 3
        assert config.dropout == 0.1
        assert config.activation == "gelu"
        assert config.use_norm is True
        assert config.output_attention is False

    def test_config_custom(self):
        config = iTransformerConfig(seq_len=48, pred_len=12, d_model=128)
        assert config.seq_len == 48
        assert config.pred_len == 12
        assert config.d_model == 128

    def test_config_to_dict(self):
        config = iTransformerConfig(seq_len=100, pred_len=50)
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["seq_len"] == 100
        assert d["pred_len"] == 50

    def test_config_from_dict(self):
        config = iTransformerConfig(seq_len=64, use_norm=False)
        d = config.to_dict()
        restored = iTransformerConfig.from_dict(d)
        assert restored.seq_len == 64
        assert restored.use_norm is False


# ======================================================================
# Module tests
# ======================================================================

class TestInvertedEmbedding:
    def test_output_shape(self):
        emb = InvertedEmbedding(seq_len=96, d_model=64)
        x = torch.randn(2, 96, 7)
        out = emb(x)
        assert out.shape == (2, 7, 64)

    def test_no_nan(self):
        emb = InvertedEmbedding(seq_len=48, d_model=32)
        x = torch.randn(4, 48, 3)
        out = emb(x)
        ModelValidator.validate_no_nan_inf(out, "InvertedEmbedding output")

    def test_different_num_variates(self):
        emb = InvertedEmbedding(seq_len=96, d_model=32)
        for n_var in [1, 5, 7, 21]:
            out = emb(torch.randn(2, 96, n_var))
            assert out.shape == (2, n_var, 32)


class TestMultiHeadAttention:
    def test_output_shape(self):
        attn = MultiHeadAttention(d_model=64, n_heads=4)
        x = torch.randn(2, 7, 64)
        out, weights = attn(x)
        assert out.shape == (2, 7, 64)
        assert weights is None  # SDPA doesn't return weights

    def test_no_nan(self):
        attn = MultiHeadAttention(d_model=32, n_heads=2)
        x = torch.randn(4, 10, 32)
        out, _ = attn(x)
        ModelValidator.validate_no_nan_inf(out, "MultiHeadAttention output")

    def test_single_head(self):
        attn = MultiHeadAttention(d_model=16, n_heads=1)
        x = torch.randn(2, 5, 16)
        out, _ = attn(x)
        assert out.shape == (2, 5, 16)


class TestFeedForward:
    def test_output_shape(self):
        ff = FeedForward(d_model=64, d_ff=128)
        x = torch.randn(2, 7, 64)
        out = ff(x)
        assert out.shape == x.shape

    def test_relu_activation(self):
        ff = FeedForward(d_model=32, d_ff=64, activation="relu")
        out = ff(torch.randn(2, 10, 32))
        assert out.shape == (2, 10, 32)

    def test_gelu_activation(self):
        ff = FeedForward(d_model=32, d_ff=64, activation="gelu")
        out = ff(torch.randn(2, 10, 32))
        assert out.shape == (2, 10, 32)


class TestEncoderLayer:
    @pytest.fixture
    def layer(self):
        return EncoderLayer(
            d_model=64, n_heads=4, d_ff=128, dropout=0.0,
        )

    def test_output_shape(self, layer):
        x = torch.randn(2, 7, 64)
        out, attn = layer(x)
        assert out.shape == (2, 7, 64)

    def test_no_nan(self, layer):
        x = torch.randn(2, 7, 64)
        out, _ = layer(x)
        ModelValidator.validate_no_nan_inf(out, "EncoderLayer output")


class TestEncoder:
    def test_output_shape(self):
        layers = [
            EncoderLayer(64, 4, 128, dropout=0.0) for _ in range(3)
        ]
        enc = Encoder(layers, norm_layer=nn.LayerNorm(64))
        x = torch.randn(2, 7, 64)
        out, attns = enc(x)
        assert out.shape == (2, 7, 64)
        assert len(attns) == 3

    def test_without_norm(self):
        layers = [EncoderLayer(32, 2, 64, dropout=0.0)]
        enc = Encoder(layers)
        x = torch.randn(2, 5, 32)
        out, _ = enc(x)
        assert out.shape == (2, 5, 32)


# ======================================================================
# Full model tests
# ======================================================================

def _make_config(**kwargs):
    defaults = dict(
        seq_len=96, pred_len=24,
        enc_in=7, c_out=7,
        d_model=64, n_heads=4,
        e_layers=2,
        d_ff=128, dropout=0.0,
    )
    defaults.update(kwargs)
    return iTransformerConfig(**defaults)


def _make_model(**kwargs):
    return iTransformer(_make_config(**kwargs))


class TestiTransformerInit:
    """Test model initialisation."""

    def test_creation_with_config(self):
        model = _make_model()
        assert isinstance(model, iTransformer)

    def test_creation_with_dict(self):
        cfg = _make_config().to_dict()
        model = iTransformer(cfg)
        assert isinstance(model, iTransformer)

    def test_has_required_attributes(self):
        model = _make_model()
        assert hasattr(model, "enc_embedding")
        assert hasattr(model, "encoder")
        assert hasattr(model, "projector")

    def test_parameter_count_positive(self):
        model = _make_model()
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_repr(self):
        model = _make_model()
        text = repr(model)
        assert "iTransformer" in text
        assert "d_model=64" in text

    def test_use_norm_flag(self):
        m1 = _make_model(use_norm=True)
        m2 = _make_model(use_norm=False)
        assert m1.use_norm is True
        assert m2.use_norm is False


class TestiTransformerForward:
    """Test forward pass."""

    @pytest.fixture
    def model(self):
        return _make_model()

    def test_output_shape(self, model):
        x = torch.randn(2, 96, 7)
        out = model(x)
        assert out.shape == (2, 24, 7)

    def test_output_shape_with_ignored_args(self, model):
        """iTransformer ignores marks and decoder input."""
        x = torch.randn(2, 96, 7)
        x_mark = torch.randn(2, 96, 4)
        dec = torch.randn(2, 72, 7)
        dec_mark = torch.randn(2, 72, 4)
        out = model(x, x_mark, dec, dec_mark)
        assert out.shape == (2, 24, 7)

    def test_no_nan_inf(self, model):
        x = torch.randn(2, 96, 7)
        out = model(x)
        ModelValidator.validate_no_nan_inf(out, "iTransformer output")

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

    def test_output_attention(self):
        m = _make_model(output_attention=True)
        result = m(torch.randn(2, 96, 7))
        assert isinstance(result, tuple)
        dec_out, attns = result
        assert dec_out.shape == (2, 24, 7)
        assert len(attns) == 2  # e_layers=2

    def test_without_norm(self):
        m = _make_model(use_norm=False)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)


class TestiTransformerTraining:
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


class TestiTransformerEval:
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


class TestiTransformerNumericalStability:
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


class TestiTransformerConfigurations:
    """Test various model configuration combinations."""

    @pytest.mark.parametrize("e_layers", [1, 2, 3, 4])
    def test_layer_depths(self, e_layers):
        m = _make_model(e_layers=e_layers)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    @pytest.mark.parametrize("n_heads", [1, 2, 4, 8])
    def test_head_counts(self, n_heads):
        m = _make_model(d_model=64, n_heads=n_heads)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    @pytest.mark.parametrize("activation", ["gelu", "relu"])
    def test_activations(self, activation):
        m = _make_model(activation=activation)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    @pytest.mark.parametrize("use_norm", [True, False])
    def test_norm_options(self, use_norm):
        m = _make_model(use_norm=use_norm)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    def test_minimal_model(self):
        m = _make_model(
            seq_len=24, enc_in=1, c_out=1,
            d_model=16, n_heads=2, e_layers=1,
            d_ff=32,
        )
        out = m(torch.randn(1, 24, 1))
        assert out.shape == (1, 24, 1)

    def test_large_model(self):
        m = _make_model(
            d_model=128, n_heads=8, e_layers=4, d_ff=512,
            enc_in=21, c_out=21,
        )
        out = m(torch.randn(2, 96, 21))
        assert out.shape == (2, 24, 21)
