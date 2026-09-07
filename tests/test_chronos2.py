"""Unit tests for Chronos2 model."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.chronos2 import (
    Chronos2,
    Chronos2Config,
    Chronos2TimeSelfAttention,
    Chronos2GroupSelfAttention,
    Chronos2ResidualBlock,
    Chronos2EncoderBlock,
    Chronos2Patcher,
)
from tests.test_utils import DataGenerator, ModelValidator


# ------------------------------------------------------------------ #
#  Config
# ------------------------------------------------------------------ #


class TestChronos2Config:
    """Test Chronos2Config dataclass."""

    def test_default_values(self):
        config = Chronos2Config()
        assert config.seq_len == 96
        assert config.pred_len == 24
        assert config.enc_in == 7
        assert config.d_model == 256
        assert config.n_heads == 8

    def test_custom_values(self):
        config = Chronos2Config(seq_len=192, pred_len=48, d_model=128, n_heads=4)
        assert config.seq_len == 192
        assert config.pred_len == 48
        assert config.d_model == 128
        assert config.n_heads == 4

    def test_to_dict(self):
        config = Chronos2Config()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["output_patch_size"] == 8


# ------------------------------------------------------------------ #
#  Subcomponents
# ------------------------------------------------------------------ #


class TestChronos2Patcher:
    """Test patch extraction."""

    def test_output_shape(self):
        bsz, seq_len = 2, 96
        patcher = Chronos2Patcher(patch_size=16, stride=8)
        x = torch.randn(bsz, seq_len)
        patches = patcher(x)
        assert patches.shape == (bsz, 11, 16)
        ModelValidator.validate_no_nan_inf(patches)


class TestChronos2ResidualBlock:
    """Test residual block."""

    def test_output_shape(self):
        bsz, n_tok, d_in = 2, 10, 48
        block = Chronos2ResidualBlock(in_dim=d_in, hidden_dim=64, out_dim=32, dropout=0.0)
        x = torch.randn(bsz, n_tok, d_in)
        out = block(x)
        assert out.shape == (bsz, n_tok, 32)
        ModelValidator.validate_no_nan_inf(out)


class TestChronos2TimeSelfAttention:
    """Test temporal self-attention."""

    def test_output_shape(self):
        bsz, n_tok, d_model = 4, 12, 64
        attn = Chronos2TimeSelfAttention(d_model=d_model, n_heads=4, dropout=0.0)
        x = torch.randn(bsz, n_tok, d_model)
        out = attn(x)
        assert out.shape == (bsz, n_tok, d_model)
        ModelValidator.validate_no_nan_inf(out)


class TestChronos2GroupSelfAttention:
    """Test group attention."""

    def test_output_shape(self):
        bsz, n_tok, d_model = 6, 10, 64
        attn = Chronos2GroupSelfAttention(d_model=d_model, n_heads=4, dropout=0.0)
        x = torch.randn(bsz, n_tok, d_model)
        group_ids = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
        out = attn(x, group_ids)
        assert out.shape == (bsz, n_tok, d_model)
        ModelValidator.validate_no_nan_inf(out)


class TestChronos2EncoderBlock:
    """Test encoder block."""

    def test_output_shape(self):
        bsz, n_tok, d_model = 6, 10, 64
        block = Chronos2EncoderBlock(
            d_model=d_model,
            n_heads=4,
            d_ff=128,
            dropout=0.0,
            use_group_attention=True,
        )
        x = torch.randn(bsz, n_tok, d_model)
        group_ids = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
        out = block(x, group_ids)
        assert out.shape == (bsz, n_tok, d_model)
        ModelValidator.validate_no_nan_inf(out)


# ------------------------------------------------------------------ #
#  Full model
# ------------------------------------------------------------------ #


class TestChronos2Model:
    """Test Chronos2 end-to-end."""

    @pytest.fixture
    def config(self):
        return Chronos2Config(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            c_out=7,
            d_model=64,
            n_heads=4,
            e_layers=2,
            d_ff=128,
            dropout=0.0,
            input_patch_size=16,
            input_patch_stride=8,
            output_patch_size=8,
            max_output_patches=8,
            use_revin=True,
        )

    @pytest.fixture
    def model(self, config):
        return Chronos2(config)

    def test_init(self, model):
        assert isinstance(model, Chronos2)
        assert hasattr(model, "patcher")
        assert hasattr(model, "encoder_blocks")
        assert hasattr(model, "quantile_head")

    def test_forward_shape(self, model):
        bsz, seq_len, n_vars = 2, 96, 7
        x = torch.randn(bsz, seq_len, n_vars)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (bsz, 24, n_vars)
        ModelValidator.validate_no_nan_inf(out)

    def test_forward_with_quantiles(self, model):
        bsz, seq_len, n_vars = 2, 96, 7
        x = torch.randn(bsz, seq_len, n_vars)
        model.eval()
        with torch.no_grad():
            point, quantiles = model(x, return_quantiles=True)
        assert point.shape == (bsz, 24, n_vars)
        assert quantiles.shape == (bsz, 3, 24, n_vars)

    def test_forward_different_batch_sizes(self, model):
        model.eval()
        for bs in [1, 2, 4]:
            x = torch.randn(bs, 96, 7)
            with torch.no_grad():
                out = model(x)
            assert out.shape == (bs, 24, 7)

    def test_forward_with_group_ids(self, model):
        bsz, seq_len, n_vars = 2, 96, 7
        x = torch.randn(bsz, seq_len, n_vars)
        group_ids = torch.tensor([0, 1], dtype=torch.long)
        model.eval()
        with torch.no_grad():
            out = model(x, group_ids=group_ids)
        assert out.shape == (bsz, 24, n_vars)

    def test_parameter_count(self, model):
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_state_dict_roundtrip(self, config):
        model = Chronos2(config)
        model.eval()
        x = torch.randn(2, 96, 7)
        with torch.no_grad():
            out_before = model(x)

        reloaded = Chronos2(config)
        reloaded.load_state_dict(model.state_dict())
        reloaded.eval()
        with torch.no_grad():
            out_after = reloaded(x)

        assert torch.allclose(out_before, out_after, atol=1e-6, rtol=1e-5)


class TestChronos2TrainStep:
    """Test training step."""

    @pytest.fixture
    def setup(self):
        config = Chronos2Config(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            c_out=7,
            d_model=64,
            n_heads=4,
            e_layers=1,
            d_ff=128,
            dropout=0.0,
            input_patch_size=16,
            input_patch_stride=8,
            output_patch_size=8,
            max_output_patches=8,
            use_revin=True,
            use_pinball_loss=True,
        )
        model = Chronos2(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    def test_train_step(self, setup):
        model, optimizer, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=96,
            pred_len=24,
            n_features=7,
        )
        loss = model.train_step(batch, optimizer, loss_fn, device="cpu")
        assert isinstance(loss, float)
        assert loss > 0

    def test_train_step_updates_params(self, setup):
        model, optimizer, loss_fn = setup
        initial = [p.clone() for p in model.parameters()]
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=96,
            pred_len=24,
            n_features=7,
        )
        model.train_step(batch, optimizer, loss_fn, device="cpu")
        changed = any(not torch.allclose(i, c) for i, c in zip(initial, model.parameters()))
        assert changed


class TestChronos2EvalStep:
    """Test evaluation step."""

    @pytest.fixture
    def setup(self):
        config = Chronos2Config(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            c_out=7,
            d_model=64,
            n_heads=4,
            e_layers=1,
            d_ff=128,
            dropout=0.0,
            input_patch_size=16,
            input_patch_stride=8,
            output_patch_size=8,
            max_output_patches=8,
        )
        model = Chronos2(config)
        loss_fn = nn.MSELoss()
        return model, loss_fn

    def test_eval_step(self, setup):
        model, loss_fn = setup
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=96,
            pred_len=24,
            n_features=7,
        )
        loss, metrics = model.eval_step(batch, loss_fn, device="cpu")
        assert isinstance(loss, float)
        assert isinstance(metrics, dict)
        assert "mse" in metrics
        assert "mae" in metrics


class TestChronos2NumericalStability:
    """Test numerical stability."""

    @pytest.fixture
    def model(self):
        config = Chronos2Config(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            c_out=7,
            d_model=64,
            n_heads=4,
            e_layers=1,
            d_ff=128,
            dropout=0.0,
            input_patch_size=16,
            input_patch_stride=8,
            output_patch_size=8,
            max_output_patches=8,
        )
        return Chronos2(config)

    def test_no_nan_output(self, model):
        x = torch.randn(2, 96, 7)
        model.eval()
        with torch.no_grad():
            out = model(x)
        ModelValidator.validate_no_nan_inf(out)

    def test_extreme_values(self, model):
        x = torch.randn(2, 96, 7) * 1000.0
        model.eval()
        with torch.no_grad():
            out = model(x)
        ModelValidator.validate_no_nan_inf(out)
