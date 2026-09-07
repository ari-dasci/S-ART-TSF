"""
Comprehensive test suite for PatchTST model.

Tests cover configuration validation, model architecture, forward passes,
training steps, and numerical stability.
"""

import pytest
import torch
import torch.nn as nn
from s_transformers_lib.models.patchtst.config import PatchTSTConfig
from s_transformers_lib.models.patchtst.model import PatchTST
from s_transformers_lib.models.patchtst.modules import (
    RevIN,
    PatchEmbedding,
    PositionalEmbedding,
    SeriesDecomposition,
)
from s_transformers_lib.models.patchtst.encoder import (
    TransformerEncoder,
    TransformerEncoderLayer,
    FeedForwardNetwork,
)
from s_transformers_lib.models.patchtst.decoder import PatchTSTDecoder


class TestPatchTSTConfig:
    """Test PatchTSTConfig dataclass and validation."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = PatchTSTConfig()
        assert config.seq_len == 96
        assert config.pred_len == 24
        assert config.patch_len == 16
        assert config.stride == 8
        assert config.d_model == 256
        assert config.n_heads == 8
        assert config.n_layers == 3
        assert config.enc_in == 7
        assert config.c_out == 7
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = PatchTSTConfig(
            seq_len=192,
            pred_len=48,
            patch_len=24,
            stride=12,
            d_model=512,
            n_heads=8,
            n_layers=4,
            enc_in=4,
            c_out=4
        )
        assert config.seq_len == 192
        assert config.pred_len == 48
        assert config.patch_len == 24
        assert config.stride == 12
        assert config.d_model == 512
        assert config.n_heads == 8
        assert config.n_layers == 4
    
    def test_n_patches_calculation(self):
        """Test automatic n_patches calculation."""
        config = PatchTSTConfig(seq_len=96, patch_len=16, stride=8, padding_patch='end')
        # (96 - 16) // 8 + 1 = 11
        assert config.n_patches == 11
    
    def test_config_validation_seq_len(self):
        """Test validation of seq_len."""
        with pytest.raises(AssertionError):
            config = PatchTSTConfig(seq_len=-1)
            config.validate()
    
    def test_config_validation_patch_len(self):
        """Test validation of patch_len."""
        with pytest.raises(AssertionError):
            config = PatchTSTConfig(seq_len=100, patch_len=150)
            config.validate()
    
    def test_config_validation_d_model_divisibility(self):
        """Test that d_model is divisible by n_heads."""
        with pytest.raises(AssertionError):
            config = PatchTSTConfig(d_model=100, n_heads=12)
            config.validate()
    
    def test_config_validation_d_ff(self):
        """Test validation of d_ff."""
        with pytest.raises(AssertionError):
            config = PatchTSTConfig(d_ff=-1)
            config.validate()


class TestRevIN:
    """Test RevIN (Reversible Instance Normalization) module."""
    
    def test_revin_forward_norm(self):
        """Test RevIN normalization forward pass."""
        batch_size, seq_len, num_features = 4, 96, 7
        revin = RevIN(num_features=num_features)
        x = torch.randn(batch_size, seq_len, num_features)
        
        # Normalize
        x_norm = revin(x, 'norm')
        
        assert x_norm.shape == x.shape
        assert not torch.isnan(x_norm).any()
        assert not torch.isinf(x_norm).any()
    
    def test_revin_forward_denorm(self):
        """Test RevIN denormalization."""
        batch_size, seq_len, num_features = 4, 96, 7
        revin = RevIN(num_features=num_features)
        x = torch.randn(batch_size, seq_len, num_features)
        
        # Normalize and denormalize
        x_norm = revin(x, 'norm')
        x_denorm = revin(x_norm, 'denorm')
        
        assert x_denorm.shape == x.shape
        assert torch.allclose(x, x_denorm, atol=1e-5)
    
    def test_revin_subtract_last(self):
        """Test RevIN with subtract_last mode."""
        batch_size, seq_len, num_features = 4, 96, 7
        revin = RevIN(num_features=num_features, subtract_last=True)
        x = torch.randn(batch_size, seq_len, num_features)
        
        x_norm = revin(x, 'norm')
        assert x_norm.shape == x.shape
    
    def test_revin_learnable_affine(self):
        """Test RevIN with learnable affine parameters."""
        batch_size, seq_len, num_features = 4, 96, 7
        revin = RevIN(num_features=num_features, affine=True)
        x = torch.randn(batch_size, seq_len, num_features)
        
        assert revin.affine_weight is not None
        assert revin.affine_bias is not None
        
        x_norm = revin(x, 'norm')
        assert x_norm.shape == x.shape


class TestPatchEmbedding:
    """Test PatchEmbedding module."""
    
    def test_patch_embedding_output_shape(self):
        """Test PatchEmbedding output shape."""
        batch_size, seq_len, enc_in = 4, 96, 7
        d_model, patch_len, stride = 768, 16, 8
        
        x = torch.randn(batch_size, seq_len, enc_in)
        embedding = PatchEmbedding(patch_len=patch_len, d_model=d_model, in_channels=enc_in, stride=stride)
        
        x_embedded = embedding(x)
        
        # Expected n_patches: (96 - 16) // 8 + 1 = 11
        assert x_embedded.shape == (batch_size, 11, d_model)
    
    def test_patch_embedding_with_dropout(self):
        """Test PatchEmbedding with dropout."""
        batch_size, seq_len, enc_in = 4, 96, 7
        embedding = PatchEmbedding(patch_len=16, d_model=768, in_channels=enc_in, stride=8, dropout=0.1)
        x = torch.randn(batch_size, seq_len, enc_in)
        
        # Training mode
        embedding.train()
        x_train = embedding(x)
        
        # Eval mode
        embedding.eval()
        x_eval = embedding(x)
        
        assert x_train.shape == x_eval.shape


class TestPositionalEmbedding:
    """Test PositionalEmbedding module."""
    
    def test_positional_embedding_output_shape(self):
        """Test PositionalEmbedding output shape."""
        batch_size, n_patches, d_model = 4, 11, 768
        pos_emb = PositionalEmbedding(d_model=d_model, n_patches=n_patches)
        
        x = torch.randn(batch_size, n_patches, d_model)
        x_pos = pos_emb(x)
        
        assert x_pos.shape == x.shape
    
    def test_positional_embedding_is_trainable(self):
        """Test that PositionalEmbedding parameters are trainable."""
        pos_emb = PositionalEmbedding(d_model=768, n_patches=11, trainable=True)
        assert pos_emb.W_pos.requires_grad


class TestSeriesDecomposition:
    """Test SeriesDecomposition module."""
    
    def test_series_decomposition_output_shapes(self):
        """Test SeriesDecomposition output shapes."""
        batch_size, seq_len, num_features = 4, 96, 7
        decomp = SeriesDecomposition(kernel_size=25)
        
        x = torch.randn(batch_size, seq_len, num_features)
        residual, trend = decomp(x)
        
        assert residual.shape == x.shape
        assert trend.shape == x.shape
        assert torch.allclose(residual + trend, x, atol=1e-5)


class TestTransformerComponents:
    """Test Transformer encoder components."""
    
    def test_feedforward_network_output_shape(self):
        """Test FeedForwardNetwork output shape."""
        batch_size, seq_len, d_model = 4, 11, 768
        d_ff = 3072
        
        ffn = FeedForwardNetwork(d_model=d_model, d_ff=d_ff)
        x = torch.randn(batch_size, seq_len, d_model)
        
        output = ffn(x)
        assert output.shape == x.shape
    
    def test_transformer_encoder_layer_output_shape(self):
        """Test TransformerEncoderLayer output shape."""
        batch_size, seq_len, d_model = 4, 11, 768
        n_heads = 12
        
        layer = TransformerEncoderLayer(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=3072,
        )
        x = torch.randn(batch_size, seq_len, d_model)
        
        output = layer(x)
        assert output.shape == x.shape
    
    def test_transformer_encoder_output_shape(self):
        """Test TransformerEncoder output shape."""
        batch_size, seq_len, d_model = 4, 11, 768
        n_heads, n_layers = 12, 3
        
        encoder = TransformerEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=3072,
        )
        x = torch.randn(batch_size, seq_len, d_model)
        
        output = encoder(x)
        assert output.shape == x.shape


class TestPatchTSTDecoder:
    """Test PatchTSTDecoder module."""
    
    def test_decoder_output_shape(self):
        """Test PatchTSTDecoder output shape."""
        batch_size, n_patches, d_model = 4, 11, 768
        pred_len, c_out = 24, 7
        
        decoder = PatchTSTDecoder(
            d_model=d_model,
            n_patches=n_patches,
            pred_len=pred_len,
            c_out=c_out
        )
        x = torch.randn(batch_size, n_patches, d_model)
        
        output = decoder(x)
        assert output.shape == (batch_size, pred_len, c_out)
    
    def test_decoder_with_individual_heads(self):
        """Test PatchTSTDecoder with individual channel heads."""
        batch_size, n_patches, d_model = 4, 11, 768
        pred_len, c_out = 24, 7
        
        decoder = PatchTSTDecoder(
            d_model=d_model,
            n_patches=n_patches,
            pred_len=pred_len,
            c_out=c_out,
            individual=True
        )
        x = torch.randn(batch_size, n_patches, d_model)
        
        output = decoder(x)
        assert output.shape == (batch_size, pred_len, c_out)


class TestPatchTSTModel:
    """Test PatchTST main model class."""
    
    def test_model_initialization(self):
        """Test PatchTST model initialization."""
        config = PatchTSTConfig()
        model = PatchTST(config)
        
        assert isinstance(model, nn.Module)
        assert model.config == config
    
    def test_model_forward_pass_basic(self):
        """Test forward pass with basic configuration."""
        batch_size, seq_len, enc_in = 4, 96, 7
        pred_len, c_out = 24, 7
        
        config = PatchTSTConfig(
            seq_len=seq_len,
            pred_len=pred_len,
            patch_len=16,
            stride=8,
            enc_in=enc_in,
            c_out=c_out,
            decomposition=False
        )
        model = PatchTST(config)
        
        x_enc = torch.randn(batch_size, seq_len, enc_in)
        output = model(x_enc)
        
        assert output.shape == (batch_size, pred_len, c_out)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_model_forward_pass_with_decomposition(self):
        """Test forward pass with series decomposition."""
        batch_size, seq_len, enc_in = 4, 96, 7
        pred_len, c_out = 24, 7
        
        config = PatchTSTConfig(
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=enc_in,
            c_out=c_out,
            decomposition=True,
            kernel_size=25
        )
        model = PatchTST(config)
        
        x_enc = torch.randn(batch_size, seq_len, enc_in)
        output = model(x_enc)
        
        assert output.shape == (batch_size, pred_len, c_out)
    
    def test_model_train_mode(self):
        """Test model in training mode."""
        config = PatchTSTConfig()
        model = PatchTST(config)
        model.train()
        
        assert model.training
    
    def test_model_eval_mode(self):
        """Test model in evaluation mode."""
        config = PatchTSTConfig()
        model = PatchTST(config)
        model.eval()
        
        assert not model.training
    
    def test_model_parameters_have_gradients(self):
        """Test that model parameters have gradients enabled."""
        config = PatchTSTConfig()
        model = PatchTST(config)
        model.train()
        
        has_grad = False
        for param in model.parameters():
            if param.requires_grad:
                has_grad = True
                break
        
        assert has_grad
    
    def test_model_train_step(self):
        """Test train_step method."""
        batch_size, seq_len, enc_in = 4, 96, 7
        pred_len, c_out = 24, 7
        
        config = PatchTSTConfig(seq_len=seq_len, pred_len=pred_len, enc_in=enc_in, c_out=c_out)
        model = PatchTST(config)
        
        x_enc = torch.randn(batch_size, seq_len, enc_in)
        y = torch.randn(batch_size, pred_len, c_out)
        batch = {'x': x_enc, 'y': y}
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        
        loss = model.train_step(batch, optimizer, loss_fn, device='cpu')
        
        assert isinstance(loss, float)
        assert not torch.isnan(torch.tensor(loss))
    
    def test_model_eval_step(self):
        """Test eval_step method."""
        batch_size, seq_len, enc_in = 4, 96, 7
        pred_len, c_out = 24, 7
        
        config = PatchTSTConfig(seq_len=seq_len, pred_len=pred_len, enc_in=enc_in, c_out=c_out)
        model = PatchTST(config)
        model.eval()
        
        x_enc = torch.randn(batch_size, seq_len, enc_in)
        y = torch.randn(batch_size, pred_len, c_out)
        batch = {'x': x_enc, 'y': y}
        
        loss_fn = nn.MSELoss()
        
        loss, metrics = model.eval_step(batch, loss_fn, device='cpu')
        
        assert isinstance(loss, float)
        assert isinstance(metrics, dict)
        assert 'mse' in metrics
        assert 'mae' in metrics

    def test_model_train_step_rejects_legacy_tuple_batch(self):
        """Test train_step rejects legacy tuple batch format."""
        config = PatchTSTConfig(seq_len=96, pred_len=24, enc_in=7, c_out=7)
        model = PatchTST(config)

        x_enc = torch.randn(4, 96, 7)
        y = torch.randn(4, 24, 7)
        legacy_batch = (x_enc, y)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()

        with pytest.raises(TypeError):
            model.train_step(legacy_batch, optimizer, loss_fn, device='cpu')
    
    def test_model_get_predictions(self):
        """Test get_predictions method."""
        batch_size, seq_len, enc_in = 4, 96, 7
        pred_len, c_out = 24, 7
        
        config = PatchTSTConfig(seq_len=seq_len, pred_len=pred_len, enc_in=enc_in, c_out=c_out)
        model = PatchTST(config)
        
        x_enc = torch.randn(batch_size, seq_len, enc_in)
        predictions = model.get_predictions(x_enc, device='cpu')
        
        assert predictions.shape == (batch_size, pred_len, c_out)
        assert not torch.isnan(predictions).any()


class TestNumericalStability:
    """Test numerical stability of model components."""
    
    def test_model_no_nan_values(self):
        """Test that model produces no NaN values."""
        config = PatchTSTConfig()
        model = PatchTST(config)
        model.eval()
        
        x_enc = torch.randn(4, 96, 7)
        
        with torch.no_grad():
            output = model(x_enc)
        
        assert not torch.isnan(output).any()
    
    def test_model_no_inf_values(self):
        """Test that model produces no infinite values."""
        config = PatchTSTConfig()
        model = PatchTST(config)
        model.eval()
        
        x_enc = torch.randn(4, 96, 7)
        
        with torch.no_grad():
            output = model(x_enc)
        
        assert not torch.isinf(output).any()
    
    def test_model_with_extreme_values(self):
        """Test model robustness with extreme input values."""
        config = PatchTSTConfig()
        model = PatchTST(config)
        model.eval()
        
        # Large values
        x_enc = torch.randn(4, 96, 7) * 1e6
        
        with torch.no_grad():
            output = model(x_enc)
        
        # Output should still be stable (not NaN/Inf)
        # RevIN normalization should handle this
        assert not torch.isinf(output).any()
    
    def test_training_stability(self):
        """Test stability during training."""
        config = PatchTSTConfig()
        model = PatchTST(config)
        model.train()
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        
        # Multiple training steps
        for _ in range(5):
            x_enc = torch.randn(4, 96, 7)
            y = torch.randn(4, 24, 7)
            batch = {'x': x_enc, 'y': y}
            
            loss = model.train_step(batch, optimizer, loss_fn, device='cpu')
            
            assert not torch.isnan(torch.tensor(loss))
            assert not torch.isinf(torch.tensor(loss))


class TestBatchProcessing:
    """Test batch processing and shape handling."""
    
    def test_different_batch_sizes(self):
        """Test model with different batch sizes."""
        config = PatchTSTConfig(seq_len=96, pred_len=24, enc_in=7, c_out=7)
        model = PatchTST(config)
        model.eval()
        
        batch_sizes = [1, 2, 4, 8, 16]
        
        for batch_size in batch_sizes:
            x_enc = torch.randn(batch_size, 96, 7)
            with torch.no_grad():
                output = model(x_enc)
            assert output.shape == (batch_size, 24, 7)
    
    def test_single_sample(self):
        """Test model with single sample (batch_size=1)."""
        config = PatchTSTConfig()
        model = PatchTST(config)
        model.eval()
        
        x_enc = torch.randn(1, 96, 7)
        
        with torch.no_grad():
            output = model(x_enc)
        
        assert output.shape == (1, 24, 7)


class TestConfigValidation:
    """Test configuration validation edge cases."""
    
    def test_minimal_config(self):
        """Test model with minimal valid configuration."""
        config = PatchTSTConfig(
            seq_len=32,
            pred_len=8,
            patch_len=8,
            stride=4,
            d_model=64,
            n_heads=2,
            n_layers=1,
            d_ff=256
        )
        config.validate()
        model = PatchTST(config)
        
        x_enc = torch.randn(2, 32, 7)
        output = model(x_enc)
        assert output.shape == (2, 8, 7)
    
    def test_large_config(self):
        """Test model with large configuration."""
        config = PatchTSTConfig(
            seq_len=512,
            pred_len=128,
            patch_len=32,
            stride=16,
            d_model=1024,
            n_heads=16,
            n_layers=6,
            d_ff=4096
        )
        config.validate()
        model = PatchTST(config)
        
        x_enc = torch.randn(2, 512, 7)
        output = model(x_enc)
        assert output.shape == (2, 128, 7)


# ---------------------------------------------------------------------------
# Repr / Summary
# ---------------------------------------------------------------------------

class TestPatchTSTRepr:
    """Test __repr__ and summary() for PatchTST."""

    @pytest.fixture()
    def model(self):
        """Create a PatchTST model instance for repr tests."""
        cfg = PatchTSTConfig(
            enc_in=7, seq_len=96, pred_len=24,
            d_model=128, n_heads=8, n_layers=3,
            d_ff=256, dropout=0.2, patch_len=16, stride=8,
        )
        return PatchTST(cfg)

    def test_repr_contains_class_name(self, model):
        """repr should start with the model class name."""
        r = repr(model)
        assert r.startswith('PatchTST(')

    def test_repr_contains_task(self, model):
        """repr should show input/output lengths and channels."""
        r = repr(model)
        assert '96 → 24' in r
        assert '7 channels' in r

    def test_repr_contains_architecture_params(self, model):
        """repr should display PatchTST-specific architecture parameters."""
        r = repr(model)
        assert 'd_model=128' in r
        assert 'n_heads=8' in r
        assert 'n_layers=3' in r
        assert 'd_ff=256' in r
        assert 'patch_len=16' in r
        assert 'stride=8' in r
        assert 'dropout=0.2' in r

    def test_repr_contains_parameter_count(self, model):
        """repr should include total and trainable parameter counts."""
        r = repr(model)
        assert 'Parameters:' in r
        assert 'trainable' in r

    def test_repr_no_base_config_noise(self, model):
        """BaseConfig defaults should not pollute the repr output."""
        r = repr(model)
        assert 'num_attention_heads' not in r
        assert 'hidden_dropout_prob' not in r

    def test_summary_contains_module_breakdown(self, model):
        """summary() should contain per-module parameter breakdown."""
        s = model.summary()
        assert 'Module' in s
        assert 'Total' in s
        assert 'Trainable' in s

    def test_str_equals_repr(self, model):
        """print(model) uses __repr__ via __str__ fallback."""
        assert str(model) == repr(model)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
