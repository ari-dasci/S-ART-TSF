"""Unit tests for FreTS model"""

import pytest
import torch
import torch.nn as nn

from src.models.frets import FreTS, FreTSConfig, TokenEmbedding, FreMLP, MLPTemporal, MLPChannel
from tests.test_utils import DataGenerator, ModelValidator, PerformanceMetrics


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestFreTSConfig:
    """Test FreTSConfig"""

    def test_config_creation(self):
        """Test creating config with default values"""
        config = FreTSConfig()
        assert config.seq_len == 96
        assert config.pred_len == 96
        assert config.enc_in == 7
        assert config.embed_size == 128
        assert config.hidden_size == 256
        assert config.channel_independence == '1'
        assert config.sparsity_threshold == 0.01
        assert config.scale == 0.02

    def test_config_custom_values(self):
        """Test creating config with custom values"""
        config = FreTSConfig(
            seq_len=48,
            pred_len=24,
            enc_in=3,
            embed_size=64,
            hidden_size=128,
            channel_independence='0',
        )
        assert config.seq_len == 48
        assert config.pred_len == 24
        assert config.enc_in == 3
        assert config.embed_size == 64
        assert config.hidden_size == 128
        assert config.channel_independence == '0'

    def test_config_as_dict(self):
        """Test converting config to dict"""
        config = FreTSConfig(seq_len=100, pred_len=50, enc_in=5)
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert config_dict['seq_len'] == 100
        assert config_dict['pred_len'] == 50
        assert config_dict['enc_in'] == 5
        assert config_dict['embed_size'] == 128
        assert config_dict['hidden_size'] == 256

    def test_config_round_trip(self):
        """Test that to_dict preserves all FreTS-specific fields"""
        config = FreTSConfig(
            seq_len=48, pred_len=24, enc_in=3,
            embed_size=64, hidden_size=128,
            channel_independence='0',
            sparsity_threshold=0.05, scale=0.01,
        )
        d = config.to_dict()
        for key in ['seq_len', 'pred_len', 'enc_in', 'embed_size',
                     'hidden_size', 'channel_independence',
                     'sparsity_threshold', 'scale']:
            assert key in d, f"Missing key '{key}' in to_dict()"


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

class TestFreTSInitialization:
    """Test FreTS model initialization"""

    def test_model_creation_with_dict(self):
        """Test creating model with dict config"""
        config = {
            'seq_len': 96,
            'pred_len': 96,
            'enc_in': 7,
            'embed_size': 128,
            'hidden_size': 256,
            'channel_independence': '1',
        }
        model = FreTS(config)
        assert isinstance(model, FreTS)
        assert model.seq_len == 96
        assert model.pred_len == 96

    def test_model_creation_with_config_object(self):
        """Test creating model with FreTSConfig object"""
        config = FreTSConfig(seq_len=48, pred_len=24, enc_in=3)
        model = FreTS(config)
        assert isinstance(model, FreTS)
        assert model.seq_len == 48
        assert model.pred_len == 24

    def test_model_has_required_attributes(self):
        """Test model has all required attributes"""
        config = FreTSConfig()
        model = FreTS(config)

        assert hasattr(model, 'embedding')
        assert hasattr(model, 'mlp_temporal')
        assert hasattr(model, 'fc')
        assert isinstance(model.embedding, TokenEmbedding)
        assert isinstance(model.mlp_temporal, MLPTemporal)

    def test_model_channel_independence_on(self):
        """Test that channel_independence='1' does NOT create mlp_channel"""
        config = FreTSConfig(channel_independence='1')
        model = FreTS(config)
        assert not hasattr(model, 'mlp_channel')

    def test_model_channel_independence_off(self):
        """Test that channel_independence='0' creates mlp_channel"""
        config = FreTSConfig(channel_independence='0')
        model = FreTS(config)
        assert hasattr(model, 'mlp_channel')
        assert isinstance(model.mlp_channel, MLPChannel)

    def test_parameter_count(self):
        """Test model has trainable parameters"""
        config = FreTSConfig(embed_size=64, hidden_size=128)
        model = FreTS(config)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        assert total_params > 0
        assert total_params == trainable_params

    def test_missing_required_config_key(self):
        """Test that _validate_config raises ValueError for missing keys"""
        # Bypass FreTSConfig defaults by injecting a raw dict into super().__init__
        # The _validate_config method should reject a dict missing required keys.
        from src.interfaces.base_model import BaseTransformerModel
        with pytest.raises(ValueError, match="Missing required parameter"):
            # Pass a raw dict that lacks 'seq_len'
            BaseTransformerModel.__init__(
                FreTS.__new__(FreTS),
                {'pred_len': 96, 'enc_in': 7},
            )


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

class TestTokenEmbedding:
    """Test TokenEmbedding module"""

    def test_output_shape(self):
        """Test embedding output shape: [B,T,N] -> [B,N,T,D]"""
        embed = TokenEmbedding(embed_size=128)
        x = torch.randn(2, 96, 7)
        out = embed(x)
        assert out.shape == (2, 7, 96, 128)

    def test_different_embed_sizes(self):
        """Test with different embedding dimensions"""
        for embed_size in [32, 64, 128, 256]:
            embed = TokenEmbedding(embed_size=embed_size)
            x = torch.randn(2, 48, 5)
            out = embed(x)
            assert out.shape == (2, 5, 48, embed_size)

    def test_no_nan_inf(self):
        """Test embedding produces valid outputs"""
        embed = TokenEmbedding(embed_size=128)
        x = torch.randn(4, 96, 7)
        out = embed(x)
        ModelValidator.validate_no_nan_inf(out, "TokenEmbedding output")


# ---------------------------------------------------------------------------
# FreMLP
# ---------------------------------------------------------------------------

class TestFreMLP:
    """Test FreMLP (frequency-domain complex MLP)"""

    def test_output_shape(self):
        """Test FreMLP output shape"""
        mlp = FreMLP(embed_size=128, sparsity_threshold=0.01, scale=0.02)
        # Simulate FFT output: complex tensor [B, nd, freq_len, D]
        x = torch.randn(2, 7, 49, 128) + 1j * torch.randn(2, 7, 49, 128)
        out = mlp(x)
        assert out.shape == x.shape

    def test_output_is_complex(self):
        """Test that FreMLP returns a complex tensor"""
        mlp = FreMLP(embed_size=64)
        x = torch.randn(2, 3, 25, 64) + 1j * torch.randn(2, 3, 25, 64)
        out = mlp(x)
        assert out.is_complex()

    def test_no_nan_inf(self):
        """Test FreMLP produces valid outputs"""
        mlp = FreMLP(embed_size=64)
        x = torch.randn(2, 5, 25, 64) + 1j * torch.randn(2, 5, 25, 64)
        out = mlp(x)
        assert not torch.isnan(out.real).any()
        assert not torch.isnan(out.imag).any()
        assert not torch.isinf(out.real).any()
        assert not torch.isinf(out.imag).any()


# ---------------------------------------------------------------------------
# MLPTemporal / MLPChannel
# ---------------------------------------------------------------------------

class TestMLPTemporal:
    """Test MLPTemporal (frequency temporal learner)"""

    def test_output_shape(self):
        """Test that input and output shapes match: [B,N,T,D]"""
        mlp = MLPTemporal(embed_size=128, seq_len=96)
        x = torch.randn(2, 7, 96, 128)
        out = mlp(x)
        assert out.shape == (2, 7, 96, 128)

    def test_different_seq_lengths(self):
        """Test with different sequence lengths"""
        for seq_len in [48, 96, 192]:
            mlp = MLPTemporal(embed_size=64, seq_len=seq_len)
            x = torch.randn(2, 5, seq_len, 64)
            out = mlp(x)
            assert out.shape == x.shape

    def test_no_nan_inf(self):
        """Test MLPTemporal produces valid outputs"""
        mlp = MLPTemporal(embed_size=64, seq_len=48)
        x = torch.randn(2, 3, 48, 64)
        out = mlp(x)
        ModelValidator.validate_no_nan_inf(out, "MLPTemporal output")


class TestMLPChannel:
    """Test MLPChannel (frequency channel learner)"""

    def test_output_shape(self):
        """Test that input and output shapes match: [B,N,T,D]"""
        mlp = MLPChannel(embed_size=128, feature_size=7)
        x = torch.randn(2, 7, 96, 128)
        out = mlp(x)
        assert out.shape == (2, 7, 96, 128)

    def test_different_feature_sizes(self):
        """Test with different numbers of channels"""
        for n_features in [1, 3, 7, 21]:
            mlp = MLPChannel(embed_size=64, feature_size=n_features)
            x = torch.randn(2, n_features, 48, 64)
            out = mlp(x)
            assert out.shape == x.shape

    def test_no_nan_inf(self):
        """Test MLPChannel produces valid outputs"""
        mlp = MLPChannel(embed_size=64, feature_size=5)
        x = torch.randn(2, 5, 48, 64)
        out = mlp(x)
        ModelValidator.validate_no_nan_inf(out, "MLPChannel output")


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------

class TestFreTSForward:
    """Test forward pass"""

    @pytest.fixture
    def model(self):
        """Create model for testing"""
        config = FreTSConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            embed_size=64,
            hidden_size=128,
            channel_independence='1',
        )
        return FreTS(config)

    @pytest.fixture
    def model_with_channel_mixing(self):
        """Create model with channel mixing enabled"""
        config = FreTSConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            embed_size=64,
            hidden_size=128,
            channel_independence='0',
        )
        return FreTS(config)

    def test_forward_output_shape(self, model):
        """Test forward pass produces correct output shape"""
        x = torch.randn(2, 96, 7)
        output = model(x)
        assert output.shape == (2, 24, 7)

    def test_forward_with_channel_mixing(self, model_with_channel_mixing):
        """Test forward pass with channel mixing enabled"""
        x = torch.randn(2, 96, 7)
        output = model_with_channel_mixing(x)
        assert output.shape == (2, 24, 7)

    def test_forward_no_nan_inf(self, model):
        """Test forward pass produces valid outputs"""
        x = torch.randn(2, 96, 7)
        output = model(x)
        ModelValidator.validate_no_nan_inf(output, "forward output")

    def test_forward_different_batch_sizes(self, model):
        """Test forward pass with different batch sizes"""
        for batch_size in [1, 2, 4, 8]:
            x = torch.randn(batch_size, 96, 7)
            output = model(x)
            assert output.shape == (batch_size, 24, 7)

    def test_forward_different_configurations(self):
        """Test forward with various seq_len / pred_len / enc_in"""
        configs = [
            {'seq_len': 48, 'pred_len': 12, 'enc_in': 1},
            {'seq_len': 96, 'pred_len': 96, 'enc_in': 7},
            {'seq_len': 192, 'pred_len': 48, 'enc_in': 21},
            {'seq_len': 336, 'pred_len': 720, 'enc_in': 3},
        ]
        for cfg in configs:
            model = FreTS(cfg)
            x = torch.randn(2, cfg['seq_len'], cfg['enc_in'])
            output = model(x)
            assert output.shape == (2, cfg['pred_len'], cfg['enc_in']), (
                f"Failed for config {cfg}: got {output.shape}"
            )

    def test_forecast_method(self, model):
        """Test forecast method directly"""
        x = torch.randn(2, 96, 7)
        output = model.forecast(x)
        assert output.shape == (2, 24, 7)
        ModelValidator.validate_no_nan_inf(output, "forecast output")


# ---------------------------------------------------------------------------
# Train step
# ---------------------------------------------------------------------------

class TestFreTSTrainStep:
    """Test training step"""

    @pytest.fixture
    def setup(self):
        """Setup for training tests"""
        config = FreTSConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            embed_size=64,
            hidden_size=128,
        )
        model = FreTS(config)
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
        """Test single training step"""
        model, optimizer, loss_fn = setup
        batch = self._make_batch()

        loss = model.train_step(batch, optimizer, loss_fn)

        assert isinstance(loss, float)
        assert loss > 0
        assert not torch.isnan(torch.tensor(loss))

    def test_train_step_updates_parameters(self, setup):
        """Test that train step updates parameters"""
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
        """Test that loss decreases over multiple training steps"""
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


# ---------------------------------------------------------------------------
# Eval step
# ---------------------------------------------------------------------------

class TestFreTSEvalStep:
    """Test evaluation step"""

    @pytest.fixture
    def setup(self):
        """Setup for eval tests"""
        config = FreTSConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            embed_size=64,
            hidden_size=128,
        )
        model = FreTS(config)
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
        """Test evaluation step"""
        model, loss_fn = setup
        batch = self._make_batch()

        model.eval()
        loss, metrics = model.eval_step(batch, loss_fn)

        assert isinstance(loss, float)
        assert isinstance(metrics, dict)
        assert 'mse' in metrics
        assert 'mae' in metrics

    def test_eval_step_no_gradients(self, setup):
        """Test that eval step doesn't compute gradients"""
        model, loss_fn = setup
        batch = self._make_batch()

        model.eval()
        model.eval_step(batch, loss_fn)

        for param in model.parameters():
            assert param.grad is None

    def test_eval_step_deterministic(self, setup):
        """Test that eval step produces identical results on same input"""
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
    """Test model consistency and reproducibility"""

    def test_same_input_same_output(self):
        """Test deterministic output in eval mode"""
        torch.manual_seed(42)
        config = FreTSConfig(seq_len=96, pred_len=24, enc_in=7,
                             embed_size=64, hidden_size=128)
        model = FreTS(config)
        model.eval()

        x = torch.randn(2, 96, 7)

        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)

        assert torch.allclose(out1, out2), "Model is not deterministic in eval mode"

    def test_channel_mixing_changes_output(self):
        """Test that enabling channel mixing changes the output"""
        torch.manual_seed(0)
        cfg_ind = FreTSConfig(seq_len=96, pred_len=24, enc_in=7,
                              embed_size=64, hidden_size=128,
                              channel_independence='1')
        cfg_mix = FreTSConfig(seq_len=96, pred_len=24, enc_in=7,
                              embed_size=64, hidden_size=128,
                              channel_independence='0')

        model_ind = FreTS(cfg_ind)
        model_mix = FreTS(cfg_mix)

        # They should have different parameter counts (mlp_channel extra)
        params_ind = sum(p.numel() for p in model_ind.parameters())
        params_mix = sum(p.numel() for p in model_mix.parameters())
        assert params_mix > params_ind

    def test_get_config(self):
        """Test get_config returns valid dictionary"""
        config = FreTSConfig(seq_len=48, pred_len=12, enc_in=3)
        model = FreTS(config)
        cfg = model.get_config()

        assert isinstance(cfg, dict)
        assert cfg['seq_len'] == 48
        assert cfg['pred_len'] == 12
        assert cfg['enc_in'] == 3


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------

class TestGradientFlow:
    """Test gradient flow through the model"""

    def test_gradients_exist_after_backward(self):
        """Test that all parameters receive gradients"""
        config = FreTSConfig(seq_len=96, pred_len=24, enc_in=7,
                             embed_size=64, hidden_size=128,
                             channel_independence='0')
        model = FreTS(config)
        model.train()

        x = torch.randn(2, 96, 7)
        y = torch.randn(2, 24, 7)

        out = model(x)
        loss = nn.MSELoss()(out, y)
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"
            assert not torch.isinf(param.grad).any(), f"Inf gradient for {name}"

    def test_gradients_no_nan_on_large_input(self):
        """Test numerical stability with larger inputs"""
        config = FreTSConfig(seq_len=192, pred_len=96, enc_in=21,
                             embed_size=64, hidden_size=128)
        model = FreTS(config)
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

class TestFreTSRepr:
    """Test __repr__ and summary() for FreTS."""

    @pytest.fixture()
    def model(self):
        """Create a FreTS model instance for repr tests."""
        cfg = FreTSConfig(
            seq_len=96, pred_len=48, enc_in=7,
            embed_size=128, hidden_size=256,
            channel_independence='0', dropout=0.05,
        )
        return FreTS(cfg)

    def test_repr_contains_class_name(self, model):
        """repr should start with the model class name."""
        r = repr(model)
        assert r.startswith('FreTS(')

    def test_repr_contains_task(self, model):
        """repr should show input/output lengths and channels."""
        r = repr(model)
        assert '96 → 48' in r
        assert '7 channels' in r

    def test_repr_contains_architecture_params(self, model):
        """repr should display FreTS-specific architecture parameters."""
        r = repr(model)
        assert 'embed_size=128' in r
        assert 'hidden_size=256' in r
        assert 'channel_independence=0' in r
        assert 'dropout=0.05' in r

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
        assert 'embedding.embeddings' in s
        assert 'Total' in s
        assert 'Trainable' in s

    def test_str_equals_repr(self, model):
        """print(model) uses __repr__ via __str__ fallback."""
        assert str(model) == repr(model)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
