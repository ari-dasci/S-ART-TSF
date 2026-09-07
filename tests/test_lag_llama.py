"""Unit tests for Lag-Llama model."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.lag_llama import (
    LagLlama,
    LagLlamaConfig,
    RMSNorm,
    CausalSelfAttention,
    LagLlamaMLP,
    LagLlamaBlock,
)
from tests.test_utils import DataGenerator, ModelValidator


class TestLagLlamaConfig:
    """Test LagLlamaConfig dataclass."""

    def test_default_values(self):
        config = LagLlamaConfig()
        assert config.seq_len == 96
        assert config.pred_len == 24
        assert config.enc_in == 7
        assert config.n_layer == 4

    def test_custom_values(self):
        config = LagLlamaConfig(seq_len=64, pred_len=16, n_layer=2, n_head=2, n_embd_per_head=16)
        assert config.seq_len == 64
        assert config.pred_len == 16
        assert config.n_layer == 2
        assert config.n_head == 2

    def test_invalid_lags(self):
        with pytest.raises(ValueError):
            LagLlamaConfig(lags_seq=(1, 0, 3))


class TestLagLlamaSubcomponents:
    """Test core decoder components."""

    def test_rms_norm_shape(self):
        layer = RMSNorm(32)
        x = torch.randn(2, 8, 32)
        out = layer(x)
        assert out.shape == x.shape
        ModelValidator.validate_no_nan_inf(out)

    def test_attention_shape(self):
        attn = CausalSelfAttention(d_model=64, n_head=4, dropout=0.0)
        x = torch.randn(3, 20, 64)
        out = attn(x)
        assert out.shape == x.shape
        ModelValidator.validate_no_nan_inf(out)

    def test_mlp_shape(self):
        mlp = LagLlamaMLP(d_model=64, multiple_of=32, dropout=0.0)
        x = torch.randn(2, 10, 64)
        out = mlp(x)
        assert out.shape == x.shape
        ModelValidator.validate_no_nan_inf(out)

    def test_block_shape(self):
        block = LagLlamaBlock(d_model=64, n_head=4, dropout=0.0, multiple_of=32)
        x = torch.randn(2, 10, 64)
        out = block(x)
        assert out.shape == x.shape
        ModelValidator.validate_no_nan_inf(out)


class TestLagLlamaModel:
    """Test LagLlama end-to-end behavior."""

    @pytest.fixture
    def config(self):
        return LagLlamaConfig(
            seq_len=64,
            pred_len=16,
            enc_in=5,
            c_out=5,
            n_layer=2,
            n_head=2,
            n_embd_per_head=16,
            d_ff_multiple_of=32,
            dropout=0.0,
            lags_seq=(1, 2, 3, 6, 12),
            quantiles=(0.1, 0.5, 0.9),
            scaling="mean",
        )

    @pytest.fixture
    def model(self, config):
        return LagLlama(config)

    def test_init(self, model):
        assert isinstance(model, LagLlama)
        assert hasattr(model, "input_proj")
        assert hasattr(model, "blocks")
        assert hasattr(model, "quantile_head")

    def test_forward_shape(self, model):
        x = torch.randn(2, 64, 5)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 16, 5)
        ModelValidator.validate_no_nan_inf(out)

    def test_forward_with_quantiles(self, model):
        x = torch.randn(2, 64, 5)
        model.eval()
        with torch.no_grad():
            point, quantiles = model(x, return_quantiles=True)
        assert point.shape == (2, 16, 5)
        assert quantiles.shape == (2, 3, 16, 5)
        ModelValidator.validate_no_nan_inf(point)
        ModelValidator.validate_no_nan_inf(quantiles)

    def test_forward_batch_sizes(self, model):
        model.eval()
        for batch_size in [1, 2, 4]:
            x = torch.randn(batch_size, 64, 5)
            with torch.no_grad():
                out = model(x)
            assert out.shape == (batch_size, 16, 5)

    def test_invalid_seq_len_raises(self, model):
        x = torch.randn(2, 63, 5)
        with pytest.raises(ValueError):
            _ = model(x)

    def test_zero_input_no_nan(self, model):
        x = torch.zeros(2, 64, 5)
        model.eval()
        with torch.no_grad():
            out = model(x)
        ModelValidator.validate_no_nan_inf(out)

    def test_state_dict_roundtrip(self, config):
        model = LagLlama(config)
        model.eval()
        x = torch.randn(2, 64, 5)
        with torch.no_grad():
            out_before = model(x)

        reloaded = LagLlama(config)
        reloaded.load_state_dict(model.state_dict())
        reloaded.eval()
        with torch.no_grad():
            out_after = reloaded(x)

        assert torch.allclose(out_before, out_after, atol=1e-6, rtol=1e-5)


class TestLagLlamaTrainEval:
    """Test train_step and eval_step interfaces."""

    @pytest.fixture
    def setup(self):
        config = LagLlamaConfig(
            seq_len=64,
            pred_len=16,
            enc_in=5,
            c_out=5,
            n_layer=1,
            n_head=2,
            n_embd_per_head=16,
            d_ff_multiple_of=32,
            dropout=0.0,
            lags_seq=(1, 2, 4, 8),
            use_pinball_loss=True,
        )
        model = LagLlama(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    def test_train_step(self, setup):
        model, optimizer, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=64,
            pred_len=16,
            n_features=5,
        )
        loss = model.train_step(batch, optimizer, loss_fn, device="cpu")
        assert isinstance(loss, float)
        assert loss > 0

    def test_eval_step(self, setup):
        model, _, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=64,
            pred_len=16,
            n_features=5,
        )
        loss, metrics = model.eval_step(batch, loss_fn, device="cpu")
        assert isinstance(loss, float)
        assert isinstance(metrics, dict)
        assert "mse" in metrics and "mae" in metrics
