"""Unit tests for MultiPatchFormer model"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.multipatchformer import (
    MultiPatchFormer, MultiPatchFormerConfig,
    MultiScalePatchEmbedding, MultiHeadAttention, FeedForward,
    EncoderLayer,
)
from tests.test_utils import ModelValidator


# ======================================================================
# Config tests
# ======================================================================

class TestMultiPatchFormerConfig:
    """Test MultiPatchFormerConfig creation and serialisation."""

    def test_config_defaults(self):
        config = MultiPatchFormerConfig()
        assert config.seq_len == 96
        assert config.pred_len == 24
        assert config.enc_in == 7
        assert config.c_out == 7
        assert config.d_model == 512
        assert config.d_ff == 512
        assert config.n_heads == 8
        assert config.e_layers == 2
        assert config.dropout == 0.1
        assert config.patch_sizes == (8, 16, 24, 32)
        assert config.patch_strides == (8, 8, 7, 6)
        assert config.n_sar_steps == 8
        assert config.use_causal is True

    def test_config_custom(self):
        config = MultiPatchFormerConfig(seq_len=48, pred_len=16, d_model=128)
        assert config.seq_len == 48
        assert config.pred_len == 16
        assert config.d_model == 128

    def test_config_to_dict(self):
        config = MultiPatchFormerConfig(seq_len=100, pred_len=50)
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["seq_len"] == 100
        assert d["pred_len"] == 50

    def test_config_from_dict(self):
        config = MultiPatchFormerConfig(seq_len=64, n_sar_steps=4)
        d = config.to_dict()
        restored = MultiPatchFormerConfig.from_dict(d)
        assert restored.seq_len == 64
        assert restored.n_sar_steps == 4


# ======================================================================
# Module tests
# ======================================================================

class TestMultiScalePatchEmbedding:
    def test_output_shape(self):
        emb = MultiScalePatchEmbedding(
            seq_len=96, d_model=64,
            patch_sizes=(8, 16, 24, 32), patch_strides=(8, 8, 7, 6),
        )
        x = torch.randn(2, 96, 7)
        out = emb(x)
        assert out.shape == (2 * 7, emb.num_patches, 64)

    def test_num_patches_default(self):
        emb = MultiScalePatchEmbedding(
            seq_len=96, d_model=64,
            patch_sizes=(8, 16, 24, 32), patch_strides=(8, 8, 7, 6),
        )
        assert emb.num_patches == 12

    def test_no_nan(self):
        emb = MultiScalePatchEmbedding(
            seq_len=96, d_model=32,
            patch_sizes=(8, 16, 24, 32), patch_strides=(8, 8, 7, 6),
        )
        x = torch.randn(4, 96, 3)
        out = emb(x)
        ModelValidator.validate_no_nan_inf(out, "MultiScalePatchEmbedding output")

    def test_different_seq_len(self):
        emb = MultiScalePatchEmbedding(
            seq_len=48, d_model=32,
            patch_sizes=(8, 16, 24, 32), patch_strides=(8, 8, 7, 6),
        )
        x = torch.randn(2, 48, 5)
        out = emb(x)
        assert out.shape[0] == 2 * 5
        assert out.shape[2] == 32

    def test_single_channel(self):
        emb = MultiScalePatchEmbedding(
            seq_len=96, d_model=64,
            patch_sizes=(8, 16, 24, 32), patch_strides=(8, 8, 7, 6),
        )
        x = torch.randn(2, 96, 1)
        out = emb(x)
        assert out.shape == (2, emb.num_patches, 64)


class TestMultiHeadAttention:
    def test_self_attention_output_shape(self):
        attn = MultiHeadAttention(d_model=64, n_heads=4)
        x = torch.randn(2, 12, 64)
        out, _ = attn(x, x, x)
        assert out.shape == (2, 12, 64)

    def test_cross_attention_output_shape(self):
        attn = MultiHeadAttention(d_model=64, n_heads=4)
        q = torch.randn(2, 7, 64)
        kv = torch.randn(2, 7, 64)
        out, _ = attn(q, kv, kv)
        assert out.shape == (2, 7, 64)

    def test_no_nan(self):
        attn = MultiHeadAttention(d_model=32, n_heads=2)
        x = torch.randn(4, 10, 32)
        out, _ = attn(x, x, x)
        ModelValidator.validate_no_nan_inf(out, "MultiHeadAttention output")

    def test_causal_masking(self):
        attn = MultiHeadAttention(d_model=32, n_heads=2)
        x = torch.randn(2, 8, 32)
        out, _ = attn(x, x, x, is_causal=True)
        assert out.shape == (2, 8, 32)
        ModelValidator.validate_no_nan_inf(out, "causal MHA output")


class TestFeedForward:
    def test_output_shape(self):
        ff = FeedForward(d_model=64, d_ff=128)
        x = torch.randn(2, 12, 64)
        out = ff(x)
        assert out.shape == x.shape

    def test_no_nan(self):
        ff = FeedForward(d_model=32, d_ff=64)
        out = ff(torch.randn(2, 10, 32))
        ModelValidator.validate_no_nan_inf(out, "FeedForward output")


class TestEncoderLayer:
    def test_temporal_output_shape(self):
        layer = EncoderLayer(
            d_model=64, n_heads=4, d_ff=128, dropout=0.0,
            channel_wise=False, use_causal=True,
        )
        x = torch.randn(14, 12, 64)  # B*C patches
        out, _ = layer(x)
        assert out.shape == (14, 12, 64)

    def test_channel_wise_output_shape(self):
        layer = EncoderLayer(
            d_model=64, n_heads=4, d_ff=128, dropout=0.0,
            channel_wise=True, use_causal=True,
        )
        x = torch.randn(2, 7, 64)  # B channels
        out, _ = layer(x)
        assert out.shape == (2, 7, 64)

    def test_no_nan_temporal(self):
        layer = EncoderLayer(
            d_model=32, n_heads=2, d_ff=64, dropout=0.0,
            channel_wise=False,
        )
        out, _ = layer(torch.randn(4, 10, 32))
        ModelValidator.validate_no_nan_inf(out, "TemporalEncoderLayer output")

    def test_no_nan_channel_wise(self):
        layer = EncoderLayer(
            d_model=32, n_heads=2, d_ff=64, dropout=0.0,
            channel_wise=True,
        )
        out, _ = layer(torch.randn(2, 5, 32))
        ModelValidator.validate_no_nan_inf(out, "ChannelEncoderLayer output")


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
        n_sar_steps=8,
    )
    defaults.update(kwargs)
    return MultiPatchFormerConfig(**defaults)


def _make_model(**kwargs):
    return MultiPatchFormer(_make_config(**kwargs))


class TestMultiPatchFormerInit:
    """Test model initialisation."""

    def test_creation_with_config(self):
        model = _make_model()
        assert isinstance(model, MultiPatchFormer)

    def test_creation_with_dict(self):
        cfg = _make_config().to_dict()
        model = MultiPatchFormer(cfg)
        assert isinstance(model, MultiPatchFormer)

    def test_has_required_attributes(self):
        model = _make_model()
        assert hasattr(model, "enc_embedding")
        assert hasattr(model, "temporal_encoder")
        assert hasattr(model, "channel_embed")
        assert hasattr(model, "channel_encoder")
        assert hasattr(model, "sar_linears")

    def test_parameter_count_positive(self):
        model = _make_model()
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_repr(self):
        model = _make_model()
        text = repr(model)
        assert "MultiPatchFormer" in text
        assert "d_model=64" in text

    def test_pred_len_must_be_ge_n_sar_steps(self):
        with pytest.raises(AssertionError, match="pred_len"):
            _make_model(pred_len=4, n_sar_steps=8)


class TestMultiPatchFormerForward:
    """Test forward pass."""

    @pytest.fixture
    def model(self):
        return _make_model()

    def test_output_shape(self, model):
        x = torch.randn(2, 96, 7)
        out = model(x)
        assert out.shape == (2, 24, 7)

    def test_output_shape_with_ignored_args(self, model):
        x = torch.randn(2, 96, 7)
        x_mark = torch.randn(2, 96, 4)
        dec = torch.randn(2, 72, 7)
        dec_mark = torch.randn(2, 72, 4)
        out = model(x, x_mark, dec, dec_mark)
        assert out.shape == (2, 24, 7)

    def test_no_nan_inf(self, model):
        x = torch.randn(2, 96, 7)
        out = model(x)
        ModelValidator.validate_no_nan_inf(out, "MultiPatchFormer output")

    def test_different_batch_sizes(self, model):
        for bs in [1, 2, 4, 8]:
            out = model(torch.randn(bs, 96, 7))
            assert out.shape == (bs, 24, 7)

    def test_different_pred_lens(self):
        for pred_len in [8, 16, 24, 48, 96]:
            m = _make_model(pred_len=pred_len)
            out = m(torch.randn(2, 96, 7))
            assert out.shape == (2, pred_len, 7)

    def test_different_seq_lens(self):
        for seq_len in [32, 48, 96, 192]:
            m = _make_model(seq_len=seq_len)
            out = m(torch.randn(2, seq_len, 7))
            assert out.shape == (2, 24, 7)

    def test_single_feature(self):
        m = _make_model(enc_in=1, c_out=1)
        out = m(torch.randn(2, 96, 1))
        assert out.shape == (2, 24, 1)

    def test_many_features(self):
        m = _make_model(enc_in=21, c_out=21, n_heads=4, d_model=64)
        out = m(torch.randn(2, 96, 21))
        assert out.shape == (2, 24, 21)

    def test_without_causal(self):
        m = _make_model(use_causal=False)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)


class TestMultiPatchFormerTraining:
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
            not torch.allclose(i, c)
            for i, c in zip(initial, model.parameters())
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


class TestMultiPatchFormerEval:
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


class TestMultiPatchFormerNumericalStability:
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


class TestMultiPatchFormerConfigurations:
    """Test various model configuration combinations."""

    @pytest.mark.parametrize("e_layers", [1, 2, 3])
    def test_layer_depths(self, e_layers):
        m = _make_model(e_layers=e_layers)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    @pytest.mark.parametrize("n_heads", [1, 2, 4, 8])
    def test_head_counts(self, n_heads):
        m = _make_model(d_model=64, n_heads=n_heads)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    @pytest.mark.parametrize("use_causal", [True, False])
    def test_causal_options(self, use_causal):
        m = _make_model(use_causal=use_causal)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    @pytest.mark.parametrize("n_sar_steps", [4, 8])
    def test_sar_steps(self, n_sar_steps):
        m = _make_model(pred_len=24, n_sar_steps=n_sar_steps)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 24, 7)

    def test_minimal_model(self):
        m = _make_model(
            seq_len=32, pred_len=8, enc_in=1, c_out=1,
            d_model=16, n_heads=2, e_layers=1,
            d_ff=32, n_sar_steps=4,
        )
        out = m(torch.randn(1, 32, 1))
        assert out.shape == (1, 8, 1)

    def test_large_model(self):
        m = _make_model(
            d_model=128, n_heads=8, e_layers=3, d_ff=256,
            enc_in=21, c_out=21,
        )
        out = m(torch.randn(2, 96, 21))
        assert out.shape == (2, 24, 21)

    def test_non_divisible_pred_len(self):
        """pred_len=25 with n_sar_steps=8: chunk=3, remainder=4."""
        m = _make_model(pred_len=25, n_sar_steps=8)
        out = m(torch.randn(2, 96, 7))
        assert out.shape == (2, 25, 7)
