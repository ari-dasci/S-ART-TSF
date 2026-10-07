"""Unit tests for AirFormer model."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.airformer import (
    AirFormer,
    AirFormerConfig,
    TokenEmbedding,
    TemporalAttention,
    SpatialAttention,
    PreNorm,
    FeedForward,
    CT_MSA,
    DS_MSA,
    AirFormerBlock,
    LatentLayer,
    StochasticModel,
)
from tests.test_utils import ModelValidator


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestAirFormerConfig:
    """Test AirFormerConfig."""

    def test_config_creation(self):
        """Test creating config with default values."""
        config = AirFormerConfig()
        assert config.seq_len == 96
        assert config.pred_len == 96
        assert config.enc_in == 7
        assert config.c_out == 7
        assert config.d_model == 32
        assert config.n_heads == 2
        assert config.e_layers == 4
        assert config.d_ff == 64
        assert config.dropout == 0.3
        assert config.spatial_flag is True
        assert config.stochastic_flag is True
        assert config.window_size is None
        assert config.mlp_expansion == 2
        assert config.end_channels == 512

    def test_config_custom_values(self):
        """Test creating config with custom values."""
        config = AirFormerConfig(
            seq_len=48,
            pred_len=24,
            enc_in=3,
            c_out=1,
            d_model=64,
            n_heads=4,
            e_layers=2,
            d_ff=128,
            dropout=0.1,
            spatial_flag=False,
            stochastic_flag=False,
            window_size=12,
            mlp_expansion=4,
            end_channels=256,
        )
        assert config.seq_len == 48
        assert config.pred_len == 24
        assert config.enc_in == 3
        assert config.c_out == 1
        assert config.d_model == 64
        assert config.n_heads == 4
        assert config.e_layers == 2
        assert config.d_ff == 128
        assert config.dropout == 0.1
        assert config.spatial_flag is False
        assert config.stochastic_flag is False
        assert config.window_size == 12
        assert config.mlp_expansion == 4
        assert config.end_channels == 256

    def test_config_c_out_defaults_to_enc_in(self):
        """Test that c_out defaults to enc_in when not specified."""
        config = AirFormerConfig(enc_in=5)
        assert config.c_out == 5

    def test_config_as_dict(self):
        """Test converting config to dict."""
        config = AirFormerConfig(seq_len=100, pred_len=50, enc_in=5)
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert config_dict['seq_len'] == 100
        assert config_dict['pred_len'] == 50
        assert config_dict['enc_in'] == 5
        assert config_dict['d_model'] == 32
        assert config_dict['n_heads'] == 2

    def test_config_round_trip(self):
        """Test that to_dict preserves all AirFormer-specific fields."""
        config = AirFormerConfig(
            seq_len=48, pred_len=24, enc_in=3, c_out=1,
            d_model=64, n_heads=4, e_layers=2, d_ff=128,
            dropout=0.1, spatial_flag=False, stochastic_flag=False,
            window_size=12, mlp_expansion=4, end_channels=256,
        )
        d = config.to_dict()
        for key in ['seq_len', 'pred_len', 'enc_in', 'c_out', 'd_model',
                     'n_heads', 'e_layers', 'd_ff', 'dropout', 'spatial_flag',
                     'stochastic_flag', 'window_size', 'mlp_expansion',
                     'end_channels']:
            assert key in d, f"Missing key '{key}' in to_dict()"


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

class TestAirFormerInitialization:
    """Test AirFormer model initialization."""

    def test_model_creation_with_dict(self):
        """Test creating model with dict config."""
        config = {
            'seq_len': 96,
            'pred_len': 24,
            'enc_in': 7,
            'd_model': 32,
            'n_heads': 2,
            'e_layers': 2,
        }
        model = AirFormer(config)
        assert isinstance(model, AirFormer)
        assert model.seq_len == 96
        assert model.pred_len == 24

    def test_model_creation_with_config_object(self):
        """Test creating model with AirFormerConfig object."""
        config = AirFormerConfig(seq_len=48, pred_len=24, enc_in=3, d_model=32, n_heads=2, e_layers=2)
        model = AirFormer(config)
        assert isinstance(model, AirFormer)
        assert model.seq_len == 48
        assert model.pred_len == 24

    def test_model_has_required_attributes(self):
        """Test model has all required attributes."""
        config = AirFormerConfig(d_model=32, n_heads=2, e_layers=2)
        model = AirFormer(config)

        assert hasattr(model, 'embedding')
        assert hasattr(model, 'blocks')
        assert hasattr(model, 'end_conv_1')
        assert hasattr(model, 'end_conv_2')
        assert isinstance(model.embedding, TokenEmbedding)

    def test_model_spatial_flag_on(self):
        """Test that spatial_flag=True creates spatial modules in blocks."""
        config = AirFormerConfig(d_model=32, n_heads=2, e_layers=2, spatial_flag=True)
        model = AirFormer(config)
        assert hasattr(model.blocks[0], 'spatial_module')

    def test_model_spatial_flag_off(self):
        """Test that spatial_flag=False does NOT create spatial modules."""
        config = AirFormerConfig(d_model=32, n_heads=2, e_layers=2, spatial_flag=False)
        model = AirFormer(config)
        assert not hasattr(model.blocks[0], 'spatial_module')

    def test_model_stochastic_flag_on(self):
        """Test that stochastic_flag=True creates stochastic model."""
        config = AirFormerConfig(d_model=32, n_heads=2, e_layers=2, stochastic_flag=True)
        model = AirFormer(config)
        assert hasattr(model, 'stochastic_model')
        assert isinstance(model.stochastic_model, StochasticModel)

    def test_model_stochastic_flag_off(self):
        """Test that stochastic_flag=False does NOT create stochastic model."""
        config = AirFormerConfig(d_model=32, n_heads=2, e_layers=2, stochastic_flag=False)
        model = AirFormer(config)
        assert not hasattr(model, 'stochastic_model')

    def test_parameter_count(self):
        """Test model has trainable parameters."""
        config = AirFormerConfig(d_model=32, n_heads=2, e_layers=2)
        model = AirFormer(config)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        assert total_params > 0
        assert total_params == trainable_params

    def test_missing_required_config_key(self):
        """Test that _validate_config raises ValueError for missing keys."""
        from s_transformers_lib.interfaces.base_model import BaseTransformerModel
        with pytest.raises(ValueError, match="Missing required parameter"):
            BaseTransformerModel.__init__(
                AirFormer.__new__(AirFormer),
                {'pred_len': 96, 'enc_in': 7},
            )

    def test_number_of_blocks(self):
        """Test that the number of encoder blocks matches e_layers."""
        for n_layers in [1, 2, 4, 6]:
            config = AirFormerConfig(d_model=32, n_heads=2, e_layers=n_layers)
            model = AirFormer(config)
            assert len(model.blocks) == n_layers


# ---------------------------------------------------------------------------
# TokenEmbedding
# ---------------------------------------------------------------------------

class TestTokenEmbedding:
    """Test TokenEmbedding module."""

    def test_output_shape(self):
        """Test embedding output shape: [B,T,N] → [B,d_model,N,T]."""
        embed = TokenEmbedding(enc_in=7, d_model=32, seq_len=96)
        x = torch.randn(2, 96, 7)
        out = embed(x)
        assert out.shape == (2, 32, 7, 96)

    def test_different_d_models(self):
        """Test with different d_model dimensions."""
        for d_model in [16, 32, 64, 128]:
            embed = TokenEmbedding(enc_in=5, d_model=d_model, seq_len=48)
            x = torch.randn(2, 48, 5)
            out = embed(x)
            assert out.shape == (2, d_model, 5, 48)

    def test_no_nan_inf(self):
        """Test embedding produces valid outputs."""
        embed = TokenEmbedding(enc_in=7, d_model=32, seq_len=96)
        x = torch.randn(4, 96, 7)
        out = embed(x)
        ModelValidator.validate_no_nan_inf(out, "TokenEmbedding output")


# ---------------------------------------------------------------------------
# TemporalAttention
# ---------------------------------------------------------------------------

class TestTemporalAttention:
    """Test TemporalAttention module."""

    def test_output_shape(self):
        """Test temporal attention output shape: [B,C,N,T]."""
        attn = TemporalAttention(d_model=32, n_heads=2)
        x = torch.randn(2, 32, 7, 96)
        out = attn(x)
        assert out.shape == (2, 32, 7, 96)

    def test_windowed_attention(self):
        """Test with window_size."""
        attn = TemporalAttention(d_model=32, n_heads=2, window_size=12)
        x = torch.randn(2, 32, 7, 96)
        out = attn(x)
        assert out.shape == (2, 32, 7, 96)

    def test_different_seq_lengths(self):
        """Test with different sequence lengths."""
        attn = TemporalAttention(d_model=32, n_heads=2)
        for T in [24, 48, 96]:
            x = torch.randn(2, 32, 5, T)
            out = attn(x)
            assert out.shape == x.shape

    def test_no_nan_inf(self):
        """Test temporal attention produces valid outputs."""
        attn = TemporalAttention(d_model=32, n_heads=2)
        x = torch.randn(2, 32, 5, 48)
        out = attn(x)
        ModelValidator.validate_no_nan_inf(out, "TemporalAttention output")


# ---------------------------------------------------------------------------
# SpatialAttention
# ---------------------------------------------------------------------------

class TestSpatialAttention:
    """Test SpatialAttention module."""

    def test_output_shape(self):
        """Test spatial attention output shape: [B,C,N,T]."""
        attn = SpatialAttention(d_model=32, n_heads=2)
        x = torch.randn(2, 32, 7, 96)
        out = attn(x)
        assert out.shape == (2, 32, 7, 96)

    def test_different_num_channels(self):
        """Test with different numbers of channels/nodes."""
        attn = SpatialAttention(d_model=32, n_heads=2)
        for N in [1, 3, 7, 21]:
            x = torch.randn(2, 32, N, 48)
            out = attn(x)
            assert out.shape == x.shape

    def test_no_nan_inf(self):
        """Test spatial attention produces valid outputs."""
        attn = SpatialAttention(d_model=32, n_heads=2)
        x = torch.randn(2, 32, 5, 48)
        out = attn(x)
        ModelValidator.validate_no_nan_inf(out, "SpatialAttention output")


# ---------------------------------------------------------------------------
# PreNorm & FeedForward
# ---------------------------------------------------------------------------

class TestPreNormFeedForward:
    """Test PreNorm and FeedForward building blocks."""

    def test_prenorm_output_shape(self):
        """Test PreNorm preserves shape."""
        ff = FeedForward(dim=32, hidden_dim=64)
        pn = PreNorm(dim=32, fn=ff)
        x = torch.randn(2, 10, 32)
        out = pn(x)
        assert out.shape == x.shape

    def test_feedforward_output_shape(self):
        """Test FeedForward preserves shape."""
        ff = FeedForward(dim=64, hidden_dim=128, dropout=0.1)
        x = torch.randn(2, 10, 64)
        out = ff(x)
        assert out.shape == x.shape

    def test_feedforward_no_nan_inf(self):
        """Test FeedForward produces valid outputs."""
        ff = FeedForward(dim=32, hidden_dim=64)
        x = torch.randn(4, 20, 32)
        out = ff(x)
        ModelValidator.validate_no_nan_inf(out, "FeedForward output")


# ---------------------------------------------------------------------------
# CT_MSA & DS_MSA
# ---------------------------------------------------------------------------

class TestCT_MSA:
    """Test CT_MSA (Causal Temporal MSA block)."""

    def test_output_shape(self):
        """Test CT_MSA output shape: [B,C,N,T]."""
        block = CT_MSA(d_model=32, n_heads=2, mlp_expansion=2)
        x = torch.randn(2, 32, 7, 48)
        out = block(x)
        assert out.shape == (2, 32, 7, 48)

    def test_with_window(self):
        """Test CT_MSA with window_size."""
        block = CT_MSA(d_model=32, n_heads=2, window_size=8)
        x = torch.randn(2, 32, 5, 48)
        out = block(x)
        assert out.shape == x.shape

    def test_no_nan_inf(self):
        """Test CT_MSA produces valid outputs."""
        block = CT_MSA(d_model=32, n_heads=2)
        x = torch.randn(2, 32, 5, 24)
        out = block(x)
        ModelValidator.validate_no_nan_inf(out, "CT_MSA output")


class TestDS_MSA:
    """Test DS_MSA (Spatial MSA block)."""

    def test_output_shape(self):
        """Test DS_MSA output shape: [B,C,N,T]."""
        block = DS_MSA(d_model=32, n_heads=2, mlp_expansion=2)
        x = torch.randn(2, 32, 7, 48)
        out = block(x)
        assert out.shape == (2, 32, 7, 48)

    def test_no_nan_inf(self):
        """Test DS_MSA produces valid outputs."""
        block = DS_MSA(d_model=32, n_heads=2)
        x = torch.randn(2, 32, 5, 24)
        out = block(x)
        ModelValidator.validate_no_nan_inf(out, "DS_MSA output")


# ---------------------------------------------------------------------------
# AirFormerBlock
# ---------------------------------------------------------------------------

class TestAirFormerBlock:
    """Test AirFormerBlock."""

    def test_output_shape_with_spatial(self):
        """Test block output shape with spatial attention."""
        block = AirFormerBlock(d_model=32, n_heads=2, spatial_flag=True)
        x = torch.randn(2, 32, 7, 48)
        out = block(x)
        assert out.shape == (2, 32, 7, 48)

    def test_output_shape_without_spatial(self):
        """Test block output shape without spatial attention."""
        block = AirFormerBlock(d_model=32, n_heads=2, spatial_flag=False)
        x = torch.randn(2, 32, 7, 48)
        out = block(x)
        assert out.shape == (2, 32, 7, 48)

    def test_no_nan_inf(self):
        """Test block produces valid outputs."""
        block = AirFormerBlock(d_model=32, n_heads=2)
        x = torch.randn(2, 32, 5, 24)
        out = block(x)
        ModelValidator.validate_no_nan_inf(out, "AirFormerBlock output")


# ---------------------------------------------------------------------------
# LatentLayer & StochasticModel
# ---------------------------------------------------------------------------

class TestLatentLayer:
    """Test LatentLayer."""

    def test_output_shapes(self):
        """Test LatentLayer returns z, mu, logvar with correct shapes."""
        layer = LatentLayer(d_model=32)
        x = torch.randn(2, 32, 7, 48)
        z, mu, logvar = layer(x)
        assert z.shape == (2, 32, 7, 48)
        assert mu.shape == (2, 32, 7, 48)
        assert logvar.shape == (2, 32, 7, 48)

    def test_eval_returns_mu(self):
        """Test that in eval mode z equals mu (no sampling)."""
        layer = LatentLayer(d_model=32)
        layer.eval()
        x = torch.randn(2, 32, 5, 24)
        with torch.no_grad():
            z, mu, logvar = layer(x)
        assert torch.allclose(z, mu)


class TestStochasticModel:
    """Test StochasticModel."""

    def test_output_shape(self):
        """Test StochasticModel output shape."""
        sm = StochasticModel(d_model=32, num_layers=2)
        det_states = [torch.randn(2, 32, 7, 48) for _ in range(2)]
        sm.eval()
        with torch.no_grad():
            z, kl = sm(det_states)
        assert z.shape == (2, 32, 7, 48)

    def test_kl_zero_in_eval(self):
        """Test that KL loss is zero in eval mode."""
        sm = StochasticModel(d_model=32, num_layers=2)
        det_states = [torch.randn(2, 32, 7, 48) for _ in range(2)]
        sm.eval()
        with torch.no_grad():
            _, kl = sm(det_states)
        assert kl.item() == 0.0

    def test_kl_nonzero_in_train(self):
        """Test that KL loss is non-zero in train mode."""
        sm = StochasticModel(d_model=32, num_layers=2)
        det_states = [torch.randn(2, 32, 7, 48) for _ in range(2)]
        sm.train()
        _, kl = sm(det_states)
        # KL should be a finite non-zero value
        assert kl.item() != 0.0
        assert not torch.isnan(kl)
        assert not torch.isinf(kl)


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------

class TestAirFormerForward:
    """Test forward pass."""

    @pytest.fixture
    def model(self):
        """Create model for testing."""
        config = AirFormerConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            d_model=32,
            n_heads=2,
            e_layers=2,
        )
        return AirFormer(config)

    @pytest.fixture
    def model_no_stochastic(self):
        """Create model without stochastic or spatial modules."""
        config = AirFormerConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            d_model=32,
            n_heads=2,
            e_layers=2,
            stochastic_flag=False,
            spatial_flag=False,
        )
        return AirFormer(config)

    def test_forward_output_shape(self, model):
        """Test forward pass produces correct output shape."""
        x = torch.randn(2, 96, 7)
        model.eval()
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 24, 7)

    def test_forward_no_stochastic(self, model_no_stochastic):
        """Test forward pass without stochastic/spatial."""
        x = torch.randn(2, 96, 7)
        model_no_stochastic.eval()
        with torch.no_grad():
            output = model_no_stochastic(x)
        assert output.shape == (2, 24, 7)

    def test_forward_no_nan_inf(self, model):
        """Test forward pass produces valid outputs."""
        x = torch.randn(2, 96, 7)
        model.eval()
        with torch.no_grad():
            output = model(x)
        ModelValidator.validate_no_nan_inf(output, "forward output")

    def test_forward_different_batch_sizes(self, model):
        """Test forward pass with different batch sizes."""
        model.eval()
        for batch_size in [1, 2, 4, 8]:
            x = torch.randn(batch_size, 96, 7)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (batch_size, 24, 7)

    def test_forward_different_configurations(self):
        """Test forward with various seq_len / pred_len / enc_in."""
        configs = [
            {'seq_len': 48, 'pred_len': 12, 'enc_in': 1, 'd_model': 32, 'n_heads': 2, 'e_layers': 1},
            {'seq_len': 96, 'pred_len': 96, 'enc_in': 7, 'd_model': 32, 'n_heads': 2, 'e_layers': 2},
            {'seq_len': 192, 'pred_len': 48, 'enc_in': 21, 'd_model': 32, 'n_heads': 4, 'e_layers': 2},
        ]
        for cfg in configs:
            model = AirFormer(cfg)
            model.eval()
            x = torch.randn(2, cfg['seq_len'], cfg['enc_in'])
            with torch.no_grad():
                output = model(x)
            assert output.shape == (2, cfg['pred_len'], cfg['enc_in']), (
                f"Failed for config {cfg}: got {output.shape}"
            )

    def test_forward_with_window_size(self):
        """Test forward with windowed temporal attention."""
        config = AirFormerConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, n_heads=2, e_layers=2, window_size=12,
        )
        model = AirFormer(config)
        model.eval()
        x = torch.randn(2, 96, 7)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 24, 7)

    def test_forecast_method(self, model):
        """Test forecast method directly."""
        model.eval()
        x = torch.randn(2, 96, 7)
        with torch.no_grad():
            output, kl = model.forecast(x)
        assert output.shape == (2, 24, 7)
        assert kl.item() == 0.0  # eval mode, kl should be 0
        ModelValidator.validate_no_nan_inf(output, "forecast output")

    def test_forward_with_kl(self):
        """Test forward_with_kl method."""
        config = AirFormerConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, n_heads=2, e_layers=2,
        )
        model = AirFormer(config)
        model.train()
        x = torch.randn(2, 96, 7)
        preds, kl = model.forward_with_kl(x)
        assert preds.shape == (2, 24, 7)
        assert kl.item() != 0.0  # train mode with stochastic, kl > 0

    def test_c_out_different_from_enc_in(self):
        """Test model with c_out different from enc_in."""
        config = AirFormerConfig(
            seq_len=96, pred_len=24, enc_in=7, c_out=3,
            d_model=32, n_heads=2, e_layers=2,
        )
        model = AirFormer(config)
        model.eval()
        x = torch.randn(2, 96, 7)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 24, 3)


# ---------------------------------------------------------------------------
# Train step
# ---------------------------------------------------------------------------

class TestAirFormerTrainStep:
    """Test training step."""

    @pytest.fixture
    def setup(self):
        """Setup for training tests."""
        config = AirFormerConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            d_model=32,
            n_heads=2,
            e_layers=2,
        )
        model = AirFormer(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    @staticmethod
    def _make_batch(batch_size=2, seq_len=96, pred_len=24, n_features=7):
        """Create a random training batch dict with keys ``'x'`` and ``'y'``."""
        return {
            'x': torch.randn(batch_size, seq_len, n_features),
            'y': torch.randn(batch_size, pred_len, n_features),
        }

    def test_train_step(self, setup):
        """Test single training step."""
        model, optimizer, loss_fn = setup
        batch = self._make_batch()

        loss = model.train_step(batch, optimizer, loss_fn)

        assert isinstance(loss, float)
        assert loss > 0
        assert not torch.isnan(torch.tensor(loss))

    def test_train_step_updates_parameters(self, setup):
        """Test that train step updates parameters."""
        model, optimizer, loss_fn = setup

        initial_params = [p.clone() for p in model.parameters()]

        batch = self._make_batch()
        model.train_step(batch, optimizer, loss_fn)

        params_changed = False
        for initial, current in zip(initial_params, model.parameters()):
            if not torch.allclose(initial, current):
                params_changed = True
                break

        assert params_changed, "Parameters were not updated during training"

    def test_loss_decreases_over_steps(self, setup):
        """Test that loss decreases over multiple training steps."""
        model, optimizer, loss_fn = setup
        batch = self._make_batch()

        losses = []
        for _ in range(20):
            loss = model.train_step(batch, optimizer, loss_fn)
            losses.append(loss)

        # Loss should generally decrease (last < first)
        assert losses[-1] < losses[0], (
            f"Loss did not decrease: first={losses[0]:.4f}, last={losses[-1]:.4f}"
        )

    def test_train_step_with_kl_weight(self):
        """Test train_step with custom kl_weight."""
        config = AirFormerConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, n_heads=2, e_layers=2,
        )
        model = AirFormer(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()
        batch = self._make_batch()

        loss = model.train_step(batch, optimizer, loss_fn, kl_weight=0.1)
        assert isinstance(loss, float)
        assert loss > 0


# ---------------------------------------------------------------------------
# Eval step
# ---------------------------------------------------------------------------

class TestAirFormerEvalStep:
    """Test evaluation step."""

    @pytest.fixture
    def setup(self):
        """Setup for eval tests."""
        config = AirFormerConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            d_model=32,
            n_heads=2,
            e_layers=2,
        )
        model = AirFormer(config)
        loss_fn = nn.MSELoss()
        return model, loss_fn

    @staticmethod
    def _make_batch(batch_size=2, seq_len=96, pred_len=24, n_features=7):
        """Create a random evaluation batch dict with keys ``'x'`` and ``'y'``."""
        return {
            'x': torch.randn(batch_size, seq_len, n_features),
            'y': torch.randn(batch_size, pred_len, n_features),
        }

    def test_eval_step(self, setup):
        """Test evaluation step."""
        model, loss_fn = setup
        batch = self._make_batch()

        model.eval()
        loss, metrics = model.eval_step(batch, loss_fn)

        assert isinstance(loss, float)
        assert isinstance(metrics, dict)
        assert 'mse' in metrics
        assert 'mae' in metrics

    def test_eval_step_no_gradients(self, setup):
        """Test that eval step doesn't compute gradients."""
        model, loss_fn = setup
        batch = self._make_batch()

        model.eval()
        model.eval_step(batch, loss_fn)

        for param in model.parameters():
            assert param.grad is None

    def test_eval_step_deterministic(self, setup):
        """Test that eval step produces identical results on same input."""
        model, loss_fn = setup
        torch.manual_seed(42)
        batch = self._make_batch()

        model.eval()
        loss1, metrics1 = model.eval_step(batch, loss_fn)
        loss2, metrics2 = model.eval_step(batch, loss_fn)

        assert loss1 == loss2
        assert metrics1['mse'] == metrics2['mse']
        assert metrics1['mae'] == metrics2['mae']


# ---------------------------------------------------------------------------
# Model consistency & reproducibility
# ---------------------------------------------------------------------------

class TestModelConsistency:
    """Test model consistency and reproducibility."""

    def test_same_input_same_output(self):
        """Test deterministic output in eval mode."""
        torch.manual_seed(42)
        config = AirFormerConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, n_heads=2, e_layers=2,
        )
        model = AirFormer(config)
        model.eval()

        x = torch.randn(2, 96, 7)

        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)

        assert torch.allclose(out1, out2), "Model is not deterministic in eval mode"

    def test_spatial_changes_param_count(self):
        """Test that enabling spatial attention changes the parameter count."""
        torch.manual_seed(0)
        cfg_no = AirFormerConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, n_heads=2, e_layers=2, spatial_flag=False,
        )
        cfg_yes = AirFormerConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, n_heads=2, e_layers=2, spatial_flag=True,
        )

        model_no = AirFormer(cfg_no)
        model_yes = AirFormer(cfg_yes)

        params_no = sum(p.numel() for p in model_no.parameters())
        params_yes = sum(p.numel() for p in model_yes.parameters())
        assert params_yes > params_no

    def test_stochastic_changes_param_count(self):
        """Test that enabling stochastic model changes the parameter count."""
        cfg_no = AirFormerConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, n_heads=2, e_layers=2, stochastic_flag=False,
        )
        cfg_yes = AirFormerConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, n_heads=2, e_layers=2, stochastic_flag=True,
        )

        model_no = AirFormer(cfg_no)
        model_yes = AirFormer(cfg_yes)

        params_no = sum(p.numel() for p in model_no.parameters())
        params_yes = sum(p.numel() for p in model_yes.parameters())
        assert params_yes > params_no

    def test_get_config(self):
        """Test get_config returns valid dictionary."""
        config = AirFormerConfig(seq_len=48, pred_len=12, enc_in=3, d_model=32, n_heads=2, e_layers=2)
        model = AirFormer(config)
        cfg = model.get_config()

        assert isinstance(cfg, dict)
        assert cfg['seq_len'] == 48
        assert cfg['pred_len'] == 12
        assert cfg['enc_in'] == 3


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------

class TestGradientFlow:
    """Test gradient flow through the model."""

    def test_gradients_exist_after_backward(self):
        """Test that all parameters receive gradients."""
        config = AirFormerConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, n_heads=2, e_layers=2,
            spatial_flag=True, stochastic_flag=True,
        )
        model = AirFormer(config)
        model.train()

        x = torch.randn(2, 96, 7)
        y = torch.randn(2, 24, 7)

        preds, kl = model.forward_with_kl(x)
        loss = nn.MSELoss()(preds, y) + 0.01 * kl
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"
            assert not torch.isinf(param.grad).any(), f"Inf gradient for {name}"

    def test_gradients_no_nan_on_large_input(self):
        """Test numerical stability with larger inputs."""
        config = AirFormerConfig(
            seq_len=192, pred_len=96, enc_in=21,
            d_model=32, n_heads=2, e_layers=2,
        )
        model = AirFormer(config)
        model.train()

        x = torch.randn(4, 192, 21)
        y = torch.randn(4, 96, 21)

        out = model(x)
        loss = nn.MSELoss()(out, y)
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None:
                assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"


# ---------------------------------------------------------------------------
# Repr / Summary
# ---------------------------------------------------------------------------

class TestAirFormerRepr:
    """Test __repr__ and summary() for AirFormer."""

    @pytest.fixture()
    def model(self):
        """Create an AirFormer model instance for repr tests."""
        cfg = AirFormerConfig(
            seq_len=96, pred_len=48, enc_in=7,
            d_model=64, n_heads=4, e_layers=4,
            d_ff=128, dropout=0.2,
            spatial_flag=True, stochastic_flag=True,
            window_size=12, end_channels=256,
        )
        return AirFormer(cfg)

    def test_repr_contains_class_name(self, model):
        """repr should start with the model class name."""
        r = repr(model)
        assert r.startswith('AirFormer(')

    def test_repr_contains_task(self, model):
        """repr should show input/output lengths and channels."""
        r = repr(model)
        assert '96 → 48' in r
        assert '7 channels' in r

    def test_repr_contains_architecture_params(self, model):
        """repr should display AirFormer-specific architecture parameters."""
        r = repr(model)
        assert 'd_model=64' in r
        assert 'n_heads=4' in r
        assert 'e_layers=4' in r
        assert 'spatial=True' in r
        assert 'stochastic=True' in r
        assert 'window_size=12' in r
        assert 'dropout=0.2' in r

    def test_repr_contains_parameter_count(self, model):
        """repr should include total and trainable parameter counts."""
        r = repr(model)
        assert 'Parameters:' in r
        assert 'trainable' in r

    def test_repr_no_base_config_noise(self, model):
        """BaseConfig defaults like num_attention_heads should not appear."""
        r = repr(model)
        assert 'num_attention_heads' not in r
        assert 'intermediate_size' not in r
        assert 'num_hidden_layers' not in r

    def test_summary_contains_module_breakdown(self, model):
        """summary() should contain per-module parameter breakdown."""
        s = model.summary()
        assert 'Module' in s
        assert 'embedding' in s
        assert 'Total' in s
        assert 'Trainable' in s

    def test_str_equals_repr(self, model):
        """print(model) uses __repr__ via __str__ fallback."""
        assert str(model) == repr(model)


class TestLogvarClamp:
    """The optional log-variance clamp of the stochastic block."""

    @staticmethod
    def _small(**overrides):
        """Small AirFormer configuration with the stochastic block on."""
        cfg = dict(seq_len=8, pred_len=4, enc_in=3, d_model=8, n_heads=2, e_layers=2,
                   dropout=0.0, stochastic_flag=True)
        cfg.update(overrides)
        return AirFormer(cfg)

    def test_clamp_defaults_to_none(self):
        """Default configuration keeps the original unbounded behaviour."""
        assert AirFormerConfig().logvar_clamp is None
        assert AirFormerConfig(logvar_clamp=6.0).to_dict()["logvar_clamp"] == 6.0

    def test_clamp_reaches_every_latent_layer(self):
        """The bound is applied by every latent layer of the model."""
        model = self._small(logvar_clamp=5.0)
        layers = [m for m in model.modules() if isinstance(m, LatentLayer)]
        assert layers and all(layer.logvar_clamp == 5.0 for layer in layers)

    def test_logvar_is_bounded(self):
        """A huge logvar head output is clamped to the bound."""
        layer = LatentLayer(4, logvar_clamp=3.0)
        nn.init.constant_(layer.logvar_layer.weight, 100.0)
        _, _, logvar = layer(torch.ones(1, 4, 2, 2))
        assert logvar.abs().max().item() <= 3.0

    def test_clamp_is_noop_inside_the_bound(self):
        """Where the log-variance stays inside the bound the output is unchanged."""
        torch.manual_seed(0)
        plain = self._small()
        clamped = self._small(logvar_clamp=50.0)
        clamped.load_state_dict(plain.state_dict())
        plain.eval()
        clamped.eval()
        x = torch.randn(2, 8, 3)
        assert torch.equal(plain(x), clamped(x))

    def test_extreme_inputs_stay_finite_with_clamp(self):
        """Outlier-heavy inputs (weather-like) train without producing NaN."""
        torch.manual_seed(0)
        model = self._small(logvar_clamp=6.0)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = nn.MSELoss()
        for _ in range(20):
            x = torch.randn(4, 8, 3)
            x[:, :, 0] *= 150.0   # ~150-sigma outliers
            batch = {"x": x, "y": torch.randn(4, 4, 3)}
            assert torch.isfinite(torch.tensor(model.train_step(batch, opt, loss_fn)))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
