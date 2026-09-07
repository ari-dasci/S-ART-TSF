"""Unit tests for Pathformer model."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.pathformer import Pathformer, PathformerConfig
from s_transformers_lib.models.pathformer.embed import RevIN, positional_encoding
from s_transformers_lib.models.pathformer.attention import (
    WeightGenerator,
    CustomLinear,
    IntraPatchAttention,
    InterPatchAttention,
)
from s_transformers_lib.models.pathformer.encoder import (
    MovingAvg,
    SeriesDecompMulti,
    FourierLayer,
    SparseDispatcher,
    TransformerLayer,
    AMS,
)
from tests.test_utils import ModelValidator


# ===================================================================
#  Small test config
# ===================================================================

def _small_config(**overrides) -> PathformerConfig:
    """Create a small config for fast tests.

    seq_len=24, all patch sizes divide 24 evenly.
    """
    defaults = dict(
        seq_len=24,
        pred_len=12,
        enc_in=3,
        c_out=3,
        d_model=8,
        d_ff=32,
        layer_nums=2,
        patch_size_list=((8, 4), (6, 3)),
        k=2,
        revin=True,
        batch_norm=False,
        dropout=0.1,
        noisy_gating=True,
        balance_loss_coef=1e-2,
        residual_connection=False,
        fourier_k=2,
        decomp_kernels=(3, 5),
    )
    defaults.update(overrides)
    return PathformerConfig(**defaults)


# ===================================================================
#  Config tests
# ===================================================================

class TestPathformerConfig:
    """Test PathformerConfig creation & validation."""

    def test_default_config(self):
        config = PathformerConfig()
        assert config.seq_len == 96
        assert config.pred_len == 96
        assert config.enc_in == 7
        assert config.c_out == 7
        assert config.d_model == 16
        assert config.d_ff == 64
        assert config.layer_nums == 3
        assert config.k == 2
        assert config.revin is True
        assert config.batch_norm is False
        assert config.dropout == 0.1
        assert config.noisy_gating is True
        assert config.balance_loss_coef == 1e-2
        assert config.residual_connection is False
        assert config.fourier_k == 3
        assert config.decomp_kernels == (4, 8, 12)

    def test_custom_config(self):
        config = _small_config()
        assert config.seq_len == 24
        assert config.pred_len == 12
        assert config.enc_in == 3
        assert config.d_model == 8
        assert config.layer_nums == 2
        assert config.patch_size_list == ((8, 4), (6, 3))

    def test_to_dict_roundtrip(self):
        config = _small_config()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["seq_len"] == 24
        assert d["d_model"] == 8

    def test_validate_config_raises(self):
        """Invalid config should be caught."""
        with pytest.raises(ValueError):
            # d_model must be even
            Pathformer(PathformerConfig(d_model=7, seq_len=24, pred_len=12,
                                        enc_in=3, c_out=3, layer_nums=1,
                                        patch_size_list=((8,),)))

    def test_validate_patch_divisibility(self):
        """patch sizes must divide seq_len."""
        with pytest.raises(ValueError):
            Pathformer(PathformerConfig(seq_len=25, pred_len=12,
                                        enc_in=3, c_out=3, d_model=8,
                                        layer_nums=1,
                                        patch_size_list=((8,),)))

    def test_validate_layer_nums_mismatch(self):
        """layer_nums must equal len(patch_size_list)."""
        with pytest.raises(ValueError):
            Pathformer(PathformerConfig(seq_len=24, pred_len=12,
                                        enc_in=3, c_out=3, d_model=8,
                                        layer_nums=2,
                                        patch_size_list=((8, 4),)))

    def test_validate_k_too_large(self):
        with pytest.raises(ValueError):
            Pathformer(PathformerConfig(seq_len=24, pred_len=12,
                                        enc_in=3, c_out=3, d_model=8,
                                        layer_nums=1, k=5,
                                        patch_size_list=((8, 4),)))


# ===================================================================
#  Embedding tests (RevIN + positional encoding)
# ===================================================================

class TestRevIN:
    def test_norm_denorm_roundtrip(self):
        rev = RevIN(num_features=3)
        x = torch.randn(2, 10, 3)
        x_norm = rev(x, mode="norm")
        x_back = rev(x_norm, mode="denorm")
        assert x_back.shape == x.shape
        torch.testing.assert_close(x_back, x, atol=1e-5, rtol=1e-5)

    def test_norm_shape(self):
        rev = RevIN(num_features=5)
        x = torch.randn(4, 20, 5)
        out = rev(x, mode="norm")
        assert out.shape == (4, 20, 5)

    def test_invalid_mode(self):
        rev = RevIN(num_features=3)
        x = torch.randn(2, 10, 3)
        rev(x, mode="norm")
        with pytest.raises(ValueError):
            rev(x, mode="invalid")


class TestPositionalEncoding:
    def test_shape(self):
        pe = positional_encoding(16, 32)
        assert pe.shape == (16, 32)
        assert pe.requires_grad

    def test_learnable(self):
        pe = positional_encoding(8, 16)
        assert isinstance(pe, nn.Parameter)


# ===================================================================
#  Attention tests
# ===================================================================

class TestWeightGenerator:
    def test_factorized_output_shapes(self):
        wg = WeightGenerator(8, 8, mem_dim=8, num_nodes=3,
                              factorized=True, number_of_weights=2)
        weights, biases = wg()
        assert len(weights) == 2
        assert len(biases) == 2
        # Node-specific: (N, in, out)
        assert weights[0].shape == (3, 8, 8)
        assert biases[0].shape == (3, 8)

    def test_non_factorized_output_shapes(self):
        wg = WeightGenerator(8, 8, mem_dim=8, num_nodes=3,
                              factorized=False, number_of_weights=2)
        weights, biases = wg()
        assert len(weights) == 2
        assert weights[0].shape == (8, 8)
        assert biases[0].shape == (1, 8)


class TestIntraPatchAttention:
    def test_forward_shapes(self):
        attn = IntraPatchAttention(d_model=8, factorized=True)
        B, N, D = 2, 3, 8
        Q = torch.randn(B, 1, N, D)
        KV = torch.randn(B, 5, N, D)  # ps+1 = 5
        # Need weight generator
        wg_d = WeightGenerator(D, D, mem_dim=D, num_nodes=N,
                                factorized=True, number_of_weights=2)
        wg_s = WeightGenerator(D, D, mem_dim=D, num_nodes=N,
                                factorized=False, number_of_weights=2)
        wd, bd = wg_d()
        ws, bs = wg_s()
        out, _ = attn(Q, KV, KV, wd, bd, ws, bs)
        assert out.shape == (B, 1, N, D)

    def test_no_nan(self):
        attn = IntraPatchAttention(d_model=8, factorized=True)
        B, N, D = 4, 3, 8
        Q = torch.randn(B, 1, N, D)
        KV = torch.randn(B, 9, N, D)
        wg_d = WeightGenerator(D, D, mem_dim=D, num_nodes=N,
                                factorized=True, number_of_weights=2)
        wg_s = WeightGenerator(D, D, mem_dim=D, num_nodes=N,
                                factorized=False, number_of_weights=2)
        wd, bd = wg_d()
        ws, bs = wg_s()
        out, _ = attn(Q, KV, KV, wd, bd, ws, bs)
        ModelValidator.validate_no_nan_inf(out, "intra_attn_out")


class TestInterPatchAttention:
    def test_forward_shapes(self):
        # d_model=8, patch_size=4 → inter_d=32, n_heads=8
        attn = InterPatchAttention(d_model=32, n_heads=8, proj_dropout=0.0)
        x = torch.randn(6, 3, 32)  # (B*N, patch_nums, d*ps)
        out, _ = attn(x)
        assert out.shape == (6, 3, 32)

    def test_no_nan(self):
        attn = InterPatchAttention(d_model=16, n_heads=4, proj_dropout=0.0)
        x = torch.randn(4, 6, 16)
        out, _ = attn(x)
        ModelValidator.validate_no_nan_inf(out, "inter_attn_out")


# ===================================================================
#  Encoder component tests
# ===================================================================

class TestMovingAvg:
    def test_output_shape(self):
        m = MovingAvg(kernel_size=5)
        x = torch.randn(2, 24, 3)
        out = m(x)
        assert out.shape == (2, 24, 3)


class TestSeriesDecompMulti:
    def test_output_shapes(self):
        sd = SeriesDecompMulti(kernel_sizes=(3, 5, 7))
        x = torch.randn(2, 24, 3)
        seasonal, trend = sd(x)
        assert seasonal.shape == x.shape
        assert trend.shape == x.shape


class TestFourierLayer:
    def test_output_shape(self):
        fl = FourierLayer(pred_len=0, k=2)
        x = torch.randn(2, 24, 3)
        out, _ = fl(x)
        assert out.shape == (2, 24, 3)

    def test_with_pred_len(self):
        fl = FourierLayer(pred_len=6, k=2)
        x = torch.randn(2, 24, 3)
        out, _ = fl(x)
        assert out.shape == (2, 30, 3)

    def test_no_nan(self):
        fl = FourierLayer(pred_len=0, k=3)
        x = torch.randn(4, 48, 5)
        out, _ = fl(x)
        ModelValidator.validate_no_nan_inf(out, "fourier_out")


class TestSparseDispatcher:
    def test_dispatch_and_combine(self):
        gates = torch.tensor([
            [0.6, 0.4, 0.0],
            [0.0, 0.3, 0.7],
            [0.5, 0.0, 0.5],
        ])  # (3, 3)
        sd = SparseDispatcher(num_experts=3, gates=gates)
        x = torch.randn(3, 10, 4)  # (B, T, D)
        parts = sd.dispatch(x)
        assert len(parts) == 3

        # Combine
        out = sd.combine(parts)
        assert out.shape == (3, 10, 4)

    def test_no_nan_combine(self):
        gates = torch.tensor([
            [0.7, 0.3],
            [0.4, 0.6],
        ])
        sd = SparseDispatcher(num_experts=2, gates=gates)
        x = torch.randn(2, 5, 3)
        parts = sd.dispatch(x)
        out = sd.combine(parts)
        ModelValidator.validate_no_nan_inf(out, "sparse_combine")


class TestTransformerLayer:
    def test_forward_shape(self):
        layer = TransformerLayer(
            seq_len=24, d_model=8, d_ff=32, num_nodes=3,
            patch_size=8, batch_norm=False, dropout=0.0,
        )
        x = torch.randn(2, 24, 3, 8)
        out, _ = layer(x)
        assert out.shape == (2, 24, 3, 8)

    def test_with_batch_norm(self):
        layer = TransformerLayer(
            seq_len=24, d_model=8, d_ff=32, num_nodes=3,
            patch_size=4, batch_norm=True, dropout=0.0,
        )
        x = torch.randn(4, 24, 3, 8)
        out, _ = layer(x)
        assert out.shape == (4, 24, 3, 8)

    def test_no_nan(self):
        layer = TransformerLayer(
            seq_len=24, d_model=8, d_ff=32, num_nodes=3,
            patch_size=6, batch_norm=False, dropout=0.0,
        )
        x = torch.randn(2, 24, 3, 8)
        out, _ = layer(x)
        ModelValidator.validate_no_nan_inf(out, "transformer_layer")


class TestAMS:
    def test_forward_shape(self):
        ams = AMS(
            seq_len=24, pred_len=12, d_model=8, d_ff=32,
            num_nodes=3, patch_sizes=(8, 4), k=2,
            noisy_gating=True, batch_norm=False,
            dropout=0.0, fourier_k=2, decomp_kernels=(3, 5),
        )
        x = torch.randn(4, 24, 3, 8)
        ams.train()
        out, bloss = ams(x, training=True)
        assert out.shape == (4, 24, 3, 8)
        assert bloss.ndim == 0  # scalar

    def test_eval_mode(self):
        ams = AMS(
            seq_len=24, pred_len=12, d_model=8, d_ff=32,
            num_nodes=3, patch_sizes=(6, 3), k=2,
            noisy_gating=True, batch_norm=False,
            dropout=0.0, fourier_k=2, decomp_kernels=(3, 5),
        )
        ams.eval()
        x = torch.randn(2, 24, 3, 8)
        out, bloss = ams(x, training=False)
        assert out.shape == (2, 24, 3, 8)

    def test_no_nan(self):
        ams = AMS(
            seq_len=24, pred_len=12, d_model=8, d_ff=32,
            num_nodes=3, patch_sizes=(8, 4), k=2,
            noisy_gating=True, dropout=0.0, fourier_k=2,
            decomp_kernels=(3, 5),
        )
        ams.eval()
        x = torch.randn(2, 24, 3, 8)
        out, _ = ams(x, training=False)
        ModelValidator.validate_no_nan_inf(out, "ams_out")


# ===================================================================
#  Model integration tests
# ===================================================================

class TestPathformerModel:
    """End-to-end model tests."""

    def test_model_init(self):
        config = _small_config()
        model = Pathformer(config)
        assert model is not None
        ModelValidator.validate_gradients(model)

    def test_forward_shape(self):
        config = _small_config()
        model = Pathformer(config)
        model.eval()
        x = torch.randn(2, 24, 3)
        out = model(x)
        assert out.shape == (2, 12, 3)

    def test_forward_batch_size_1(self):
        config = _small_config(batch_norm=False)
        model = Pathformer(config)
        model.eval()
        x = torch.randn(1, 24, 3)
        out = model(x)
        assert out.shape == (1, 12, 3)

    def test_forward_batch_size_8(self):
        config = _small_config()
        model = Pathformer(config)
        model.eval()
        x = torch.randn(8, 24, 3)
        out = model(x)
        assert out.shape == (8, 12, 3)

    def test_forward_no_revin(self):
        config = _small_config(revin=False)
        model = Pathformer(config)
        model.eval()
        x = torch.randn(2, 24, 3)
        out = model(x)
        assert out.shape == (2, 12, 3)

    def test_forward_with_residual(self):
        config = _small_config(residual_connection=True)
        model = Pathformer(config)
        model.eval()
        x = torch.randn(2, 24, 3)
        out = model(x)
        assert out.shape == (2, 12, 3)

    def test_forward_with_batch_norm(self):
        config = _small_config(batch_norm=True)
        model = Pathformer(config)
        model.train()
        x = torch.randn(4, 24, 3)
        out = model(x)
        assert out.shape == (4, 12, 3)

    def test_forward_no_nan(self):
        config = _small_config()
        model = Pathformer(config)
        model.eval()
        x = torch.randn(4, 24, 3)
        out = model(x)
        ModelValidator.validate_no_nan_inf(out, "pathformer_out")

    def test_train_step(self):
        config = _small_config()
        model = Pathformer(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        batch = {
            "x": torch.randn(4, 24, 3),
            "y": torch.randn(4, 12, 3),
        }
        loss = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0

    def test_eval_step(self):
        config = _small_config()
        model = Pathformer(config)
        loss_fn = nn.MSELoss()
        batch = {
            "x": torch.randn(4, 24, 3),
            "y": torch.randn(4, 12, 3),
        }
        loss, metrics = model.eval_step(batch, loss_fn)
        assert isinstance(loss, float)
        assert "predictions" in metrics
        assert metrics["predictions"].shape == (4, 12, 3)

    def test_two_train_steps(self):
        """Verify loss decreases or at least no errors over 2 steps."""
        config = _small_config()
        model = Pathformer(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        batch = {
            "x": torch.randn(4, 24, 3),
            "y": torch.randn(4, 12, 3),
        }
        loss1 = model.train_step(batch, optimizer, loss_fn)
        loss2 = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss1, float) and isinstance(loss2, float)

    def test_larger_pred_len(self):
        config = _small_config(pred_len=24)
        model = Pathformer(config)
        model.eval()
        x = torch.randn(2, 24, 3)
        out = model(x)
        assert out.shape == (2, 24, 3)

    def test_balance_loss_stored(self):
        config = _small_config()
        model = Pathformer(config)
        model.train()
        x = torch.randn(4, 24, 3)
        _ = model(x)
        assert hasattr(model, "_balance_loss")
        assert model._balance_loss.ndim == 0
        assert model._balance_loss.item() >= 0

    def test_repr(self):
        config = _small_config()
        model = Pathformer(config)
        r = repr(model)
        assert "Pathformer" in r
        assert "24 → 12" in r

    def test_summary(self):
        config = _small_config()
        model = Pathformer(config)
        s = model.summary()
        assert "Pathformer" in s
        assert "Total" in s

    def test_default_config_model(self):
        """Verify model builds with default (big) config."""
        config = PathformerConfig()
        model = Pathformer(config)
        model.eval()
        x = torch.randn(2, 96, 7)
        out = model(x)
        assert out.shape == (2, 96, 7)

    def test_no_noisy_gating(self):
        config = _small_config(noisy_gating=False)
        model = Pathformer(config)
        model.eval()
        x = torch.randn(2, 24, 3)
        out = model(x)
        assert out.shape == (2, 12, 3)
