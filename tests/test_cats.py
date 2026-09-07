"""Unit tests for CATS model."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.cats import (
    CATS,
    CATSConfig,
    MultiheadCrossAttention,
    GEGLU,
    QueryAdaptiveMasking,
    DummyEmbedding,
    Projection,
    DecoderLayer,
    Decoder,
)
from tests.test_utils import DataGenerator, ModelValidator


# ------------------------------------------------------------------ #
#  Config
# ------------------------------------------------------------------ #

class TestCATSConfig:
    """Test CATSConfig dataclass."""

    def test_default_values(self):
        config = CATSConfig()
        assert config.seq_len == 96
        assert config.pred_len == 24
        assert config.enc_in == 7
        assert config.patch_len == 24
        assert config.d_model == 128
        assert config.n_heads == 16

    def test_custom_values(self):
        config = CATSConfig(seq_len=192, pred_len=48, d_model=256)
        assert config.seq_len == 192
        assert config.pred_len == 48
        assert config.d_model == 256

    def test_to_dict(self):
        config = CATSConfig()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["patch_len"] == 24


# ------------------------------------------------------------------ #
#  Subcomponents
# ------------------------------------------------------------------ #

class TestMultiheadCrossAttention:
    """Test cross-attention module."""

    def test_output_shape(self):
        B, N_q, N_kv, D = 2, 8, 10, 64
        attn = MultiheadCrossAttention(d_model=D, n_heads=4)
        q = torch.randn(B, N_q, D)
        k = torch.randn(B, N_kv, D)
        v = torch.randn(B, N_kv, D)
        out, prev = attn(q, k, v, prev=None)
        assert out.shape == (B, N_q, D)
        ModelValidator.validate_no_nan_inf(out)

    def test_residual_attention(self):
        B, N_q, N_kv, D = 2, 8, 10, 64
        attn = MultiheadCrossAttention(d_model=D, n_heads=4, res_attention=True)
        q = torch.randn(B, N_q, D)
        k = torch.randn(B, N_kv, D)
        v = torch.randn(B, N_kv, D)
        prev = torch.zeros(B, N_q, 4, N_kv)  # (B, P, H, S)
        out, attn_w, scores = attn(q, k, v, prev=prev)
        assert out.shape == (B, N_q, D)
        assert scores is not None


class TestGEGLU:
    """Test GEGLU activation."""

    def test_output_shape(self):
        B, N, D = 2, 10, 64
        geglu = GEGLU()
        x = torch.randn(B, N, 2 * D)  # chunks into two halves
        out = geglu(x)
        assert out.shape == (B, N, D)
        ModelValidator.validate_no_nan_inf(out)


class TestQueryAdaptiveMasking:
    """Test QAM module."""

    def test_output_shape(self):
        B, N, D = 2, 10, 64
        qam = QueryAdaptiveMasking(dim=1, start_prob=0.1, end_prob=0.5)
        qam.train()
        x = torch.randn(B, N, D)
        out = qam(x)
        assert out.shape == (B, N, D)

    def test_eval_mode_no_masking(self):
        B, N, D = 2, 10, 64
        qam = QueryAdaptiveMasking(dim=1, start_prob=0.1, end_prob=0.5)
        qam.eval()
        x = torch.randn(B, N, D)
        out = qam(x)
        # In eval mode (no training), all values pass through
        assert torch.allclose(x, out)


class TestDummyEmbedding:
    """Test DummyEmbedding (patch projection + dummy queries)."""

    def test_output_shape(self):
        B, C, seq_patch_num, patch_len = 2, 7, 4, 24
        d_model, pred_patch_num = 64, 1
        emb = DummyEmbedding(
            c_in=C, seq_patch_num=seq_patch_num,
            patch_len=patch_len, pred_patch_num=pred_patch_num,
            d_model=d_model, n_heads=4, n_layers=2,
            d_ff=128, dropout=0.0, independence=True,
        )
        x = torch.randn(B, C, seq_patch_num, patch_len)
        seq_patch, pred_patch = emb(x)
        assert seq_patch.shape == (B * C, seq_patch_num, d_model)
        assert pred_patch.shape == (B * C, pred_patch_num, d_model)
        ModelValidator.validate_no_nan_inf(seq_patch)


class TestProjection:
    """Test output projection."""

    def test_output_shape(self):
        B, n_q, d_model = 2, 4, 64
        patch_len = 24
        proj = Projection(d_model=d_model, patch_len=patch_len)
        x = torch.randn(B, n_q, d_model)
        out = proj(x)
        assert out.shape == (B, n_q * patch_len)


# ------------------------------------------------------------------ #
#  Full model
# ------------------------------------------------------------------ #

class TestCATSModel:
    """Test CATS end-to-end."""

    @pytest.fixture
    def config(self):
        return CATSConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            patch_len=24, stride=24,
            d_model=64, n_heads=4,
            n_layers=2, d_ff=128,
            dropout=0.0, attn_dropout=0.0,
        )

    @pytest.fixture
    def model(self, config):
        return CATS(config)

    def test_init(self, model):
        assert isinstance(model, CATS)
        assert hasattr(model, "backbone")
        assert hasattr(model, "decoder")
        assert hasattr(model, "proj")

    def test_forward_shape(self, model):
        B, L, C = 2, 96, 7
        x = torch.randn(B, L, C)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (B, 24, C)
        ModelValidator.validate_no_nan_inf(out)

    def test_forward_different_batch_sizes(self, model):
        model.eval()
        for bs in [1, 2, 4]:
            x = torch.randn(bs, 96, 7)
            with torch.no_grad():
                out = model(x)
            assert out.shape == (bs, 24, 7)

    def test_parameter_count(self, model):
        total = sum(p.numel() for p in model.parameters())
        assert total > 0


class TestCATSTrainStep:
    """Test training step."""

    @pytest.fixture
    def setup(self):
        config = CATSConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            patch_len=24, stride=24,
            d_model=64, n_heads=4,
            n_layers=1, d_ff=128,
            dropout=0.0, attn_dropout=0.0,
        )
        model = CATS(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    def test_train_step(self, setup):
        model, optimizer, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, pred_len=24, n_features=7,
        )
        loss = model.train_step(batch, optimizer, loss_fn, device="cpu")
        assert isinstance(loss, float)
        assert loss > 0

    def test_train_step_updates_params(self, setup):
        model, optimizer, loss_fn = setup
        initial = [p.clone() for p in model.parameters()]
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, pred_len=24, n_features=7,
        )
        model.train_step(batch, optimizer, loss_fn, device="cpu")
        changed = any(
            not torch.allclose(i, c)
            for i, c in zip(initial, model.parameters())
        )
        assert changed


class TestCATSEvalStep:
    """Test evaluation step."""

    @pytest.fixture
    def setup(self):
        config = CATSConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            patch_len=24, stride=24,
            d_model=64, n_heads=4,
            n_layers=1, d_ff=128,
            dropout=0.0, attn_dropout=0.0,
        )
        model = CATS(config)
        loss_fn = nn.MSELoss()
        return model, loss_fn

    def test_eval_step(self, setup):
        model, loss_fn = setup
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, pred_len=24, n_features=7,
        )
        loss, metrics = model.eval_step(batch, loss_fn, device="cpu")
        assert isinstance(loss, float)
        assert "mse" in metrics
        assert "mae" in metrics

    def test_eval_no_gradients(self, setup):
        model, loss_fn = setup
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, pred_len=24, n_features=7,
        )
        model.eval_step(batch, loss_fn, device="cpu")
        for param in model.parameters():
            assert param.grad is None


class TestCATSNumericalStability:
    """Test numerical stability."""

    @pytest.fixture
    def model(self):
        config = CATSConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            patch_len=24, stride=24,
            d_model=64, n_heads=4,
            n_layers=1, d_ff=128,
            dropout=0.0, attn_dropout=0.0,
        )
        return CATS(config)

    def test_no_nan_output(self, model):
        model.eval()
        x = torch.randn(2, 96, 7)
        with torch.no_grad():
            out = model(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_extreme_values(self, model):
        model.eval()
        x = torch.randn(2, 96, 7) * 100.0
        with torch.no_grad():
            out = model(x)
        assert not torch.isnan(out).any()
