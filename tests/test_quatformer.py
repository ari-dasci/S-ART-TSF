"""Unit tests for Quatformer model."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.quatformer import (
    Quatformer,
    QuatformerConfig,
    QuaternionAttention,
    LearningToRotateAttentionLayer,
    DecouplingLearningToRotateAttentionLayer,
    DataEmbeddingWithoutPosition,
    TrendNorm,
    SeriesDecomp,
    QuatEncoderLayer,
    QuatEncoder,
    QuatDecoderLayer,
    QuatDecoder,
)
from tests.test_utils import DataGenerator, ModelValidator


# ------------------------------------------------------------------ #
#  Config
# ------------------------------------------------------------------ #

class TestQuatformerConfig:
    """Test QuatformerConfig dataclass."""

    def test_default_values(self):
        config = QuatformerConfig()
        assert config.seq_len == 96
        assert config.label_len == 48
        assert config.pred_len == 24
        assert config.d_model == 512
        assert config.n_heads == 8
        assert config.n_periods == 2

    def test_custom_values(self):
        config = QuatformerConfig(
            seq_len=192, pred_len=48, d_model=256, n_periods=4,
        )
        assert config.seq_len == 192
        assert config.n_periods == 4

    def test_to_dict(self):
        config = QuatformerConfig()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["lambda_1"] == 1.0


# ------------------------------------------------------------------ #
#  Decomposition / Norm
# ------------------------------------------------------------------ #

class TestSeriesDecomp:
    """Test series decomposition."""

    def test_output_shapes(self):
        decomp = SeriesDecomp(kernel_size=25)
        x = torch.randn(2, 96, 128)
        res, trend = decomp(x)
        assert res.shape == x.shape
        assert trend.shape == x.shape
        # Residual + trend == original
        reconstructed = res + trend
        assert torch.allclose(reconstructed, x, atol=1e-5)


class TestTrendNorm:
    """Test TrendNorm module."""

    def test_output_shape(self):
        norm = TrendNorm(dimension=128, seq_len=96, kernel_size=25)
        x = torch.randn(2, 96, 128)
        out = norm(x)
        assert out.shape == (2, 96, 128)
        ModelValidator.validate_no_nan_inf(out)


# ------------------------------------------------------------------ #
#  Attention
# ------------------------------------------------------------------ #

class TestQuaternionAttention:
    """Test core quaternion attention."""

    def test_output_shape(self):
        B, L, S, H, E, M = 2, 96, 96, 4, 64, 2
        attn = QuaternionAttention(query_size=L, key_size=S)
        q = torch.randn(B, L, H, E)
        k = torch.randn(B, S, H, E)
        v = torch.randn(B, S, H, E)
        q_omegas = torch.randn(B, L, H, M)
        q_thetas = torch.randn(B, L, H, M)
        k_omegas = torch.randn(B, S, H, M)
        k_thetas = torch.randn(B, S, H, M)

        out, a = attn(q, k, v, q_omegas, q_thetas, k_omegas, k_thetas, None)
        assert out.shape == (B, L, H, E)
        ModelValidator.validate_no_nan_inf(out)


class TestLearningToRotateAttentionLayer:
    """Test LRA wrapper layer."""

    def test_output_and_penalties(self):
        B, L, D, H = 2, 32, 64, 4
        inner = QuaternionAttention(query_size=L, key_size=L)
        layer = LearningToRotateAttentionLayer(
            inner, query_size=L, key_size=L,
            d_model=D, n_heads=H, n_periods=2,
        )
        x = torch.randn(B, L, D)
        out, attn, omega_pen, theta_pen = layer(x, x, x)
        assert out.shape == (B, L, D)
        assert omega_pen.item() >= 0
        assert theta_pen.item() >= 0
        ModelValidator.validate_no_nan_inf(out)


class TestDecouplingAttention:
    """Test decoupling variant with inducing points."""

    def test_output_shape(self):
        B, L, D, H = 2, 32, 64, 4
        layer = DecouplingLearningToRotateAttentionLayer(
            query_size=L, key_size=L,
            d_model=D, n_heads=H,
            n_periods=2, inducing_size=16,
        )
        x = torch.randn(B, L, D)
        out, _, omega_pen, theta_pen = layer(x, x, x)
        assert out.shape == (B, L, D)
        ModelValidator.validate_no_nan_inf(out)


# ------------------------------------------------------------------ #
#  Embedding
# ------------------------------------------------------------------ #

class TestDataEmbeddingWithoutPosition:
    """Test the value + temporal embedding."""

    def test_output_shape(self):
        B, L, C, D = 2, 96, 7, 64
        emb = DataEmbeddingWithoutPosition(
            c_in=C, d_model=D, embed_type="timeF", freq="h", dropout=0.0,
        )
        x = torch.randn(B, L, C)
        x_mark = torch.randn(B, L, 4)
        out = emb(x, x_mark)
        assert out.shape == (B, L, D)
        ModelValidator.validate_no_nan_inf(out)


# ------------------------------------------------------------------ #
#  Encoder / Decoder blocks
# ------------------------------------------------------------------ #

class TestQuatEncoderLayer:
    """Test one encoder layer."""

    def test_output_shape(self):
        B, L, D, H = 2, 32, 64, 4
        attn = DecouplingLearningToRotateAttentionLayer(
            query_size=L, key_size=L,
            d_model=D, n_heads=H, n_periods=2, inducing_size=16,
        )
        layer = QuatEncoderLayer(attn, D, seq_len=L, d_ff=128, dropout=0.0)
        x = torch.randn(B, L, D)
        out, _, op, tp = layer(x)
        assert out.shape == (B, L, D)


class TestQuatDecoderLayer:
    """Test one decoder layer."""

    def test_output_shape(self):
        B, L, S, D, H = 2, 32, 48, 64, 4
        self_attn = DecouplingLearningToRotateAttentionLayer(
            query_size=L, key_size=L, d_model=D, n_heads=H,
            n_periods=2, inducing_size=16,
        )
        cross_attn = DecouplingLearningToRotateAttentionLayer(
            query_size=L, key_size=S, d_model=D, n_heads=H,
            n_periods=2, inducing_size=16,
        )
        layer = QuatDecoderLayer(self_attn, cross_attn, D, 7, seq_len=L, d_ff=128)
        x = torch.randn(B, L, D)
        cross = torch.randn(B, S, D)
        out, op, tp = layer(x, cross)
        assert out.shape == (B, L, D)


# ------------------------------------------------------------------ #
#  Full model
# ------------------------------------------------------------------ #

class TestQuatformerModel:
    """Test Quatformer end-to-end."""

    @pytest.fixture
    def config(self):
        return QuatformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            d_model=64, n_heads=4,
            e_layers=1, d_layers=1,
            d_ff=128, dropout=0.0,
            n_periods=2, embed="timeF", freq="h",
            moving_avg=25, lambda_1=1.0, lambda_2=1.0,
        )

    @pytest.fixture
    def model(self, config):
        return Quatformer(config)

    def test_init(self, model):
        assert isinstance(model, Quatformer)
        assert hasattr(model, "encoder")
        assert hasattr(model, "decoder")
        assert hasattr(model, "enc_embedding")

    def test_forward_train_mode(self, model):
        model.train()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48,
            pred_len=24, n_features=7, n_time_features=4,
        )
        result = model(batch["x"], batch["x_mark"])
        assert isinstance(result, tuple)
        output, reg_loss = result
        assert output.shape == (2, 24, 7)
        ModelValidator.validate_no_nan_inf(output)

    def test_forward_eval_mode(self, model):
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48,
            pred_len=24, n_features=7, n_time_features=4,
        )
        with torch.no_grad():
            output = model(batch["x"], batch["x_mark"])
        assert output.shape == (2, 24, 7)
        ModelValidator.validate_no_nan_inf(output)

    def test_forward_with_explicit_decoder_input(self, model):
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48,
            pred_len=24, n_features=7, n_time_features=4,
        )
        dec_inp = batch["y_full"]
        with torch.no_grad():
            output = model(
                batch["x"], batch["x_mark"],
                dec_inp, batch["y_mark"],
            )
        assert output.shape == (2, 24, 7)

    def test_forward_different_batch_sizes(self, model):
        model.eval()
        for bs in [1, 2, 4]:
            batch = DataGenerator.generate_dummy_data(
                batch_size=bs, seq_len=96, label_len=48,
                pred_len=24, n_features=7, n_time_features=4,
            )
            with torch.no_grad():
                out = model(batch["x"], batch["x_mark"])
            assert out.shape[0] == bs
            assert out.shape[1] == 24

    def test_parameter_count(self, model):
        total = sum(p.numel() for p in model.parameters())
        assert total > 0


class TestQuatformerTrainStep:
    """Test training step."""

    @pytest.fixture
    def setup(self):
        config = QuatformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            d_model=64, n_heads=4,
            e_layers=1, d_layers=1,
            d_ff=128, dropout=0.0,
            n_periods=2, embed="timeF", freq="h",
        )
        model = Quatformer(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    def test_train_step(self, setup):
        model, optimizer, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48,
            pred_len=24, n_features=7, n_time_features=4,
        )
        loss = model.train_step(batch, optimizer, loss_fn, device="cpu")
        assert isinstance(loss, float)
        assert loss > 0

    def test_train_step_updates_params(self, setup):
        model, optimizer, loss_fn = setup
        initial = [p.clone() for p in model.parameters()]
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48,
            pred_len=24, n_features=7, n_time_features=4,
        )
        model.train_step(batch, optimizer, loss_fn, device="cpu")
        changed = any(
            not torch.allclose(i, c)
            for i, c in zip(initial, model.parameters())
        )
        assert changed


class TestQuatformerEvalStep:
    """Test evaluation step."""

    @pytest.fixture
    def setup(self):
        config = QuatformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            d_model=64, n_heads=4,
            e_layers=1, d_layers=1,
            d_ff=128, dropout=0.0,
            n_periods=2, embed="timeF", freq="h",
        )
        model = Quatformer(config)
        loss_fn = nn.MSELoss()
        return model, loss_fn

    def test_eval_step(self, setup):
        model, loss_fn = setup
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48,
            pred_len=24, n_features=7, n_time_features=4,
        )
        loss, metrics = model.eval_step(batch, loss_fn, device="cpu")
        assert isinstance(loss, float)
        assert "mse" in metrics
        assert "mae" in metrics

    def test_eval_no_gradients(self, setup):
        model, loss_fn = setup
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48,
            pred_len=24, n_features=7, n_time_features=4,
        )
        model.eval_step(batch, loss_fn, device="cpu")
        for param in model.parameters():
            assert param.grad is None


class TestQuatformerNumericalStability:
    """Test numerical stability."""

    @pytest.fixture
    def model(self):
        config = QuatformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            d_model=64, n_heads=4,
            e_layers=1, d_layers=1,
            d_ff=128, dropout=0.0,
            n_periods=2, embed="timeF", freq="h",
        )
        return Quatformer(config)

    def test_no_nan_output(self, model):
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48,
            pred_len=24, n_features=7, n_time_features=4,
        )
        with torch.no_grad():
            out = model(batch["x"], batch["x_mark"])
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_extreme_values(self, model):
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48,
            pred_len=24, n_features=7, n_time_features=4,
        )
        batch["x"] = batch["x"] * 100.0
        with torch.no_grad():
            out = model(batch["x"], batch["x_mark"])
        assert not torch.isnan(out).any()
