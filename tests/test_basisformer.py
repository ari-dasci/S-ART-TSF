"""Unit tests for BasisFormer model."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.basisformer import (
    BasisFormer,
    BasisFormerConfig,
    ChannelCrossAttention,
    LastLayer,
    BCAB,
    Coefnet,
    MLPBottleneck,
)
from tests.test_utils import DataGenerator, ModelValidator


# ------------------------------------------------------------------ #
#  Config
# ------------------------------------------------------------------ #

class TestBasisFormerConfig:
    """Test BasisFormerConfig dataclass."""

    def test_default_values(self):
        config = BasisFormerConfig()
        assert config.seq_len == 96
        assert config.pred_len == 24
        assert config.enc_in == 7
        assert config.d_model == 512
        assert config.n_heads == 8
        assert config.basis_nums == 32
        assert config.block_nums == 2

    def test_custom_values(self):
        config = BasisFormerConfig(seq_len=192, pred_len=48, d_model=256)
        assert config.seq_len == 192
        assert config.pred_len == 48
        assert config.d_model == 256

    def test_to_dict(self):
        config = BasisFormerConfig()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["seq_len"] == 96
        assert d["basis_nums"] == 32


# ------------------------------------------------------------------ #
#  Subcomponents
# ------------------------------------------------------------------ #

class TestChannelCrossAttention:
    """Test ChannelCrossAttention module."""

    def test_output_shape(self):
        B, L, S, D = 2, 7, 16, 64
        attn = ChannelCrossAttention(d_model=D, n_heads=4)
        q = torch.randn(B, L, D)
        k = torch.randn(B, S, D)
        v = torch.randn(B, S, D)
        out, attn_w = attn(q, k, v)
        assert out.shape == (B, L, D)
        ModelValidator.validate_no_nan_inf(out)


class TestLastLayer:
    """Test LastLayer (coefficient scoring)."""

    def test_output_shape(self):
        B, C, N, D = 2, 7, 32, 64
        layer = LastLayer(d_model=D, n_heads=4)
        q = torch.randn(B, C, D)   # series features
        k = torch.randn(B, N, D)   # basis features
        out = layer(q, k)
        assert out.shape == (B, 4, C, N)  # (B, H, C, N)
        ModelValidator.validate_no_nan_inf(out)


class TestMLPBottleneck:
    """Test MLPBottleneck module."""

    def test_output_shape(self):
        B, N = 2, 16
        input_len, output_len, bottleneck = 96, 64, 24
        mlp = MLPBottleneck(input_len, output_len, bottleneck)
        x = torch.randn(B, N, input_len)
        out = mlp(x)
        assert out.shape == (B, N, output_len)
        ModelValidator.validate_no_nan_inf(out)


class TestBCAB:
    """Test Bidirectional Cross-Attention Block."""

    def test_output_shape(self):
        B, C, N, D = 2, 7, 32, 64
        bcab = BCAB(d_model=D, n_heads=4, d_ff=128)
        basis = torch.randn(B, N, D)
        series = torch.randn(B, C, D)
        b_out, s_out, b_attn, s_attn = bcab(basis, series)
        assert b_out.shape == (B, N, D)
        assert s_out.shape == (B, C, D)
        ModelValidator.validate_no_nan_inf(b_out)
        ModelValidator.validate_no_nan_inf(s_out)


class TestCoefnet:
    """Test Coefnet (stack of BCABs + scoring)."""

    def test_output_shape(self):
        B, C, N, D = 2, 7, 32, 64
        net = Coefnet(
            block_nums=2, d_model=D, n_heads=4, d_ff=128,
        )
        basis = torch.randn(B, N, D)
        series = torch.randn(B, C, D)
        coef, attns_b, attns_s = net(basis, series)
        assert coef.shape == (B, 4, C, N)  # (B, H, C, N)


# ------------------------------------------------------------------ #
#  Full model
# ------------------------------------------------------------------ #

class TestBasisFormerModel:
    """Test BasisFormer end-to-end."""

    @pytest.fixture
    def config(self):
        return BasisFormerConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            d_model=64, n_heads=4,
            basis_nums=16, block_nums=2,
            bottle=4, map_bottleneck=32,
            d_ff=128, dropout=0.0,
        )

    @pytest.fixture
    def model(self, config):
        return BasisFormer(config)

    def test_init(self, model):
        assert isinstance(model, BasisFormer)
        assert hasattr(model, "coefnet")
        assert hasattr(model, "map_MLP")

    def test_forward_train_mode(self, model):
        model.train()
        B, L, C = 2, 96, 7
        x = torch.randn(B, L, C)
        x_mark = torch.randn(B, L, 4)
        y = torch.randn(B, 24, C)
        result = model(x, x_mark, y_enc=y, is_training=True)

        # In training mode: (output, l_entropy, l_smooth)
        assert isinstance(result, tuple)
        output, l_entropy, l_smooth = result
        assert output.shape == (B, 24, C)
        ModelValidator.validate_no_nan_inf(output)

    def test_forward_eval_mode(self, model):
        model.eval()
        B, L, C = 2, 96, 7
        x = torch.randn(B, L, C)
        x_mark = torch.randn(B, L, 4)
        with torch.no_grad():
            output = model(x, x_mark)
        assert output.shape == (B, 24, C)
        ModelValidator.validate_no_nan_inf(output)

    def test_forward_different_batch_sizes(self, model):
        model.eval()
        for bs in [1, 2, 4]:
            x = torch.randn(bs, 96, 7)
            x_mark = torch.randn(bs, 96, 4)
            with torch.no_grad():
                out = model(x, x_mark)
            assert out.shape == (bs, 24, 7)

    def test_parameter_count(self, model):
        total = sum(p.numel() for p in model.parameters())
        assert total > 0


class TestBasisFormerTrainStep:
    """Test training step."""

    @pytest.fixture
    def setup(self):
        config = BasisFormerConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            d_model=64, n_heads=4,
            basis_nums=16, block_nums=1,
            bottle=4, map_bottleneck=32,
            d_ff=128, dropout=0.0,
        )
        model = BasisFormer(config)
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
        assert changed, "Parameters were not updated"


class TestBasisFormerEvalStep:
    """Test evaluation step."""

    @pytest.fixture
    def setup(self):
        config = BasisFormerConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            d_model=64, n_heads=4,
            basis_nums=16, block_nums=1,
            bottle=4, map_bottleneck=32,
            d_ff=128, dropout=0.0,
        )
        model = BasisFormer(config)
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


class TestBasisFormerNumericalStability:
    """Test numerical stability."""

    @pytest.fixture
    def model(self):
        config = BasisFormerConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            d_model=64, n_heads=4,
            basis_nums=16, block_nums=1,
            bottle=4, map_bottleneck=32,
            d_ff=128, dropout=0.0,
        )
        return BasisFormer(config)

    def test_no_nan_output(self, model):
        model.eval()
        x = torch.randn(2, 96, 7)
        x_mark = torch.randn(2, 96, 4)
        with torch.no_grad():
            out = model(x, x_mark)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_extreme_values(self, model):
        model.eval()
        x = torch.randn(2, 96, 7) * 100.0
        x_mark = torch.randn(2, 96, 4)
        with torch.no_grad():
            out = model(x, x_mark)
        assert not torch.isnan(out).any()
