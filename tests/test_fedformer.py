"""
Tests for FEDformer model.

This module contains comprehensive unit tests for FEDformer configuration,
initialization, forward pass, training, and evaluation.
"""

import pytest
import torch
import numpy as np
from typing import Dict

from s_transformers_lib.models.fedformer import FEDformer, FEDformerConfig
from tests.test_utils import DataGenerator, ModelValidator, PerformanceMetrics


class TestFEDformerConfig:
    """Tests for FEDformerConfig."""
    
    def test_default_config_creation(self):
        """Test creating FEDformerConfig with default parameters."""
        config = FEDformerConfig()
        
        assert config.seq_len == 96
        assert config.label_len == 48
        assert config.pred_len == 24
        assert config.enc_in == 7
        assert config.dec_in == 7
        assert config.c_out == 7
        assert config.version == "Fourier"
        assert config.modes == 32
        assert config.moving_avg == 25
        assert config.hidden_size == 256
        assert config.num_hidden_layers == 4
    
    def test_wavelet_config_creation(self):
        """Test creating FEDformerConfig with Wavelets version."""
        config = FEDformerConfig(
            version="Wavelets",
            L=2,
            base="chebyshev"
        )
        
        assert config.version == "Wavelets"
        assert config.L == 2
        assert config.base == "chebyshev"
    
    def test_custom_dimensions(self):
        """Test creating FEDformerConfig with custom dimensions."""
        config = FEDformerConfig(
            seq_len=128,
            label_len=64,
            pred_len=32,
            enc_in=10,
            hidden_size=512,
            num_hidden_layers=6
        )
        
        assert config.seq_len == 128
        assert config.label_len == 64
        assert config.pred_len == 32
        assert config.enc_in == 10
        assert config.hidden_size == 512
        assert config.num_hidden_layers == 6
    
    def test_invalid_version_raises_error(self):
        """Test that invalid version raises ValueError."""
        with pytest.raises(ValueError, match="version must be"):
            FEDformerConfig(version="Invalid")
    
    def test_invalid_base_raises_error(self):
        """Test that invalid base raises ValueError."""
        with pytest.raises(ValueError, match="base must be"):
            FEDformerConfig(base="invalid")
    
    def test_label_len_validation(self):
        """Test that label_len >= seq_len raises ValueError."""
        with pytest.raises(ValueError, match="label_len"):
            FEDformerConfig(seq_len=96, label_len=96)
    
    def test_config_to_dict(self):
        """Test converting config to dictionary."""
        config = FEDformerConfig(seq_len=128, pred_len=32)
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert config_dict['seq_len'] == 128
        assert config_dict['pred_len'] == 32


class TestFEDformerInitialization:
    """Tests for FEDformer model initialization."""
    
    def test_fourier_model_initialization(self):
        """Test initializing FEDformer with Fourier version."""
        config = FEDformerConfig(
            seq_len=96,
            label_len=48,
            pred_len=24,
            version="Fourier"
        )
        model = FEDformer(config)
        
        assert isinstance(model, FEDformer)
        assert model.version == "Fourier"
        assert model.seq_len == 96
        assert model.pred_len == 24
    
    def test_wavelet_model_initialization(self):
        """Test initializing FEDformer with Wavelets version."""
        config = FEDformerConfig(
            seq_len=96,
            label_len=48,
            pred_len=24,
            version="Wavelets",
            L=2
        )
        model = FEDformer(config)
        
        assert isinstance(model, FEDformer)
        assert model.version == "Wavelets"
    
    def test_model_parameters_created(self):
        """Test that model parameters are created correctly."""
        config = FEDformerConfig()
        model = FEDformer(config)
        
        # Check that model has encoder and decoder
        assert hasattr(model, 'encoder')
        assert hasattr(model, 'decoder')
        assert hasattr(model, 'enc_embedding')
        assert hasattr(model, 'dec_embedding')
        
        # Check that parameters are initialized
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 0
    
    def test_different_input_channels(self):
        """Test model initialization with different input channels."""
        config = FEDformerConfig(
            enc_in=10,
            dec_in=10,
            c_out=5
        )
        model = FEDformer(config)
        
        assert model.enc_in == 10
        assert model.dec_in == 10
        assert model.c_out == 5


class TestFEDformerForwardPass:
    """Tests for FEDformer forward pass."""
    
    def test_forward_pass_output_shape(self):
        """Test that forward pass produces correct output shape."""
        config = FEDformerConfig(
            seq_len=96,
            label_len=48,
            pred_len=24,
            enc_in=7,
            c_out=7
        )
        model = FEDformer(config).eval()
        
        # Create dummy input
        batch_size = 4
        x_enc = torch.randn(batch_size, config.seq_len, config.enc_in)
        
        with torch.no_grad():
            output = model(x_enc)
        
        # Check output shape
        assert output.shape == (batch_size, config.pred_len, config.c_out)
    
    def test_forward_pass_with_marks(self):
        """Test forward pass with time feature marks."""
        config = FEDformerConfig(embed_type="timeF")
        model = FEDformer(config).eval()
        
        batch_size = 4
        x_enc = torch.randn(batch_size, config.seq_len, config.enc_in)
        x_mark_enc = torch.randn(batch_size, config.seq_len, 4)
        
        with torch.no_grad():
            output = model(x_enc, x_mark_enc=x_mark_enc)
        
        assert output.shape == (batch_size, config.pred_len, config.c_out)
    
    def test_fourier_forward_pass(self):
        """Test Fourier version forward pass."""
        config = FEDformerConfig(version="Fourier", seq_len=96)
        model = FEDformer(config).eval()
        
        x_enc = torch.randn(2, 96, 7)
        
        with torch.no_grad():
            output = model(x_enc)
        
        assert not torch.isnan(output).any()
        assert output.shape == (2, 24, 7)
    
    def test_wavelet_forward_pass(self):
        """Test Wavelets version forward pass."""
        config = FEDformerConfig(version="Wavelets", L=2, seq_len=96)
        model = FEDformer(config).eval()
        
        x_enc = torch.randn(2, 96, 7)
        
        with torch.no_grad():
            output = model(x_enc)
        
        assert not torch.isnan(output).any()
        assert output.shape == (2, 24, 7)
    
    def test_batch_independence(self):
        """Test that batch elements are processed independently."""
        config = FEDformerConfig()
        model = FEDformer(config).eval()
        
        x = torch.randn(4, config.seq_len, config.enc_in)
        
        # Process batch
        with torch.no_grad():
            batch_output = model(x)
        
        # Process individual samples and stack
        single_outputs = []
        for i in range(4):
            with torch.no_grad():
                single_output = model(x[i:i+1])
            single_outputs.append(single_output)
        
        individual_output = torch.cat(single_outputs, dim=0)
        
        # Results should be identical
        assert torch.allclose(batch_output, individual_output, atol=1e-5)
    
    def test_different_batch_sizes(self):
        """Test forward pass with different batch sizes."""
        config = FEDformerConfig()
        model = FEDformer(config).eval()
        
        for batch_size in [1, 2, 4, 8]:
            x = torch.randn(batch_size, config.seq_len, config.enc_in)
            
            with torch.no_grad():
                output = model(x)
            
            assert output.shape == (batch_size, config.pred_len, config.c_out)


class TestFEDformerTraining:
    """Tests for FEDformer training."""
    
    
    def test_train_step_fourier(self):
        """Test training step with Fourier version."""
        config = FEDformerConfig(version="Fourier")
        model = FEDformer(config)
        
        # Create dummy batch
        batch = {
            'x': torch.randn(4, config.seq_len, config.enc_in),
            'y': torch.randn(4, config.pred_len, config.c_out)
        }
        
        # Define loss function
        loss_fn = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters())
        
        # Training step
        loss = model.train_step(batch, optimizer, loss_fn)
        
        assert isinstance(loss, float)
        assert not np.isnan(loss)
    
    def test_train_step_wavelets(self):
        """Test training step with Wavelets version."""
        config = FEDformerConfig(version="Wavelets")
        model = FEDformer(config)
        
        batch = {
            'x': torch.randn(4, config.seq_len, config.enc_in),
            'y': torch.randn(4, config.pred_len, config.c_out)
        }
        
        loss_fn = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters())
        loss = model.train_step(batch, optimizer, loss_fn)
        
        assert isinstance(loss, float)
        assert not np.isnan(loss)
    
    def test_eval_step_fourier(self):
        """Test evaluation step with Fourier version."""
        config = FEDformerConfig(version="Fourier")
        model = FEDformer(config).eval()
        
        batch = {
            'x': torch.randn(4, config.seq_len, config.enc_in),
            'y': torch.randn(4, config.pred_len, config.c_out)
        }
        
        loss_fn = torch.nn.MSELoss()
        
        with torch.no_grad():
            loss, metrics = model.eval_step(batch, loss_fn)
        
        assert isinstance(loss, float)
        assert isinstance(metrics, dict)
        assert 'mse' in metrics
        assert 'mae' in metrics
    
    def test_eval_step_wavelets(self):
        """Test evaluation step with Wavelets version."""
        config = FEDformerConfig(version="Wavelets")
        model = FEDformer(config).eval()
        
        batch = {
            'x': torch.randn(4, config.seq_len, config.enc_in),
            'y': torch.randn(4, config.pred_len, config.c_out)
        }
        
        loss_fn = torch.nn.MSELoss()
        
        with torch.no_grad():
            loss, metrics = model.eval_step(batch, loss_fn)
        
        assert isinstance(loss, float)
        assert isinstance(metrics, dict)
    
    def test_gradient_flow(self):
        """Test that gradients flow correctly during backpropagation."""
        config = FEDformerConfig()
        model = FEDformer(config)
        
        batch = {
            'x': torch.randn(2, config.seq_len, config.enc_in, requires_grad=False),
            'y': torch.randn(2, config.pred_len, config.c_out)
        }
        
        loss_fn = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters())
        
        loss = model.train_step(batch, optimizer, loss_fn)
        
        # Check that gradients are computed
        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                has_grad = True
                break
        
        assert has_grad


class TestFEDformerFeatures:
    """Tests for specific FEDformer features."""
    
    def test_series_decomposition(self):
        """Test series decomposition functionality."""
        config = FEDformerConfig()
        model = FEDformer(config)
        
        x = torch.randn(2, config.seq_len, config.enc_in)
        seasonal, trend = model.decomp(x)
        
        assert seasonal.shape == x.shape
        assert trend.shape[0] == x.shape[0]
        assert trend.shape[2] == x.shape[2]
    
    def test_version_parameter_affects_attention(self):
        """Test that version parameter affects model architecture."""
        fourier_config = FEDformerConfig(version="Fourier")
        wavelet_config = FEDformerConfig(version="Wavelets")
        
        fourier_model = FEDformer(fourier_config)
        wavelet_model = FEDformer(wavelet_config)
        
        # Models should have different structure
        fourier_type = type(fourier_model.encoder.layers[0].attention)
        wavelet_type = type(wavelet_model.encoder.layers[0].attention)
        
        assert fourier_type.__name__ == "FourierBlock"
        assert wavelet_type.__name__ == "MultiWaveletTransform"
    
    def test_modes_parameter_fourier(self):
        """Test that modes parameter is correctly passed to Fourier model."""
        config = FEDformerConfig(version="Fourier", modes=64)
        model = FEDformer(config)
        
        assert model.encoder.layers[0].attention.modes == 64
    
    def test_L_parameter_wavelets(self):
        """Test that L parameter is correctly passed to Wavelet model."""
        config = FEDformerConfig(version="Wavelets", L=3)
        model = FEDformer(config)
        
        assert model.encoder.layers[0].attention.L == 3
    
    def test_encoder_decoder_sizes(self):
        """Test that encoder and decoder have expected number of layers."""
        config = FEDformerConfig(num_hidden_layers=4, d_layers=2)
        model = FEDformer(config)
        
        assert len(model.encoder.layers) == 4
        assert len(model.decoder.layers) == 2
    
    def test_custom_activation(self):
        """Test custom activation function."""
        config = FEDformerConfig(activation="relu")
        model = FEDformer(config)
        
        # Model should initialize without error
        assert isinstance(model, FEDformer)


class TestFEDformerModelMetrics:
    """Tests for model output metrics."""
    
    def test_output_no_nan_inf(self):
        """Test that model output contains no NaN or Inf values."""
        config = FEDformerConfig()
        model = FEDformer(config).eval()
        
        x = torch.randn(4, config.seq_len, config.enc_in)
        
        with torch.no_grad():
            output = model(x)
        
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_output_reasonable_values(self):
        """Test that model output has reasonable value ranges."""
        config = FEDformerConfig()
        model = FEDformer(config).eval()
        
        x = torch.randn(4, config.seq_len, config.enc_in)
        
        with torch.no_grad():
            output = model(x)
        
        # Output should not be extremely large
        assert output.abs().max() < 1e3


class TestFEDformerComparison:
    """Tests comparing Fourier and Wavelet versions."""
    
    def test_fourier_and_wavelet_output_difference(self):
        """Test that Fourier and Wavelet versions produce different outputs."""
        torch.manual_seed(42)
        x = torch.randn(2, 96, 7)
        
        # Fourier version
        torch.manual_seed(0)
        fourier_config = FEDformerConfig(version="Fourier")
        fourier_model = FEDformer(fourier_config).eval()
        with torch.no_grad():
            fourier_output = fourier_model(x)
        
        # Wavelet version
        torch.manual_seed(0)
        wavelet_config = FEDformerConfig(version="Wavelets")
        wavelet_model = FEDformer(wavelet_config).eval()
        with torch.no_grad():
            wavelet_output = wavelet_model(x)
        
        # Outputs should be different
        assert not torch.allclose(fourier_output, wavelet_output, rtol=0.1)
    
    def test_both_versions_trainable(self):
        """Test that both versions can be trained."""
        batch = {
            'x': torch.randn(4, 96, 7),
            'y': torch.randn(4, 24, 7)
        }
        
        loss_fn = torch.nn.MSELoss()
        
        # Fourier
        fourier_config = FEDformerConfig(version="Fourier")
        fourier_model = FEDformer(fourier_config)
        fourier_optimizer = torch.optim.Adam(fourier_model.parameters())
        fourier_loss = fourier_model.train_step(batch, fourier_optimizer, loss_fn)
        
        # Wavelet
        wavelet_config = FEDformerConfig(version="Wavelets")
        wavelet_model = FEDformer(wavelet_config)
        wavelet_optimizer = torch.optim.Adam(wavelet_model.parameters())
        wavelet_loss = wavelet_model.train_step(batch, wavelet_optimizer, loss_fn)
        
        assert not np.isnan(fourier_loss)
        assert not np.isnan(wavelet_loss)


# ---------------------------------------------------------------------------
# Repr / Summary
# ---------------------------------------------------------------------------

class TestFEDformerRepr:
    """Test __repr__ and summary() for FEDformer."""

    @pytest.fixture()
    def model(self):
        """Create a FEDformer model instance for repr tests."""
        cfg = FEDformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            hidden_size=512, num_attention_heads=8,
            num_hidden_layers=2, intermediate_size=2048,
            hidden_dropout_prob=0.05,
            version='Fourier', modes=64, moving_avg=25,
            activation='gelu',
        )
        return FEDformer(cfg)

    def test_repr_contains_class_name(self, model):
        """repr should start with the model class name."""
        r = repr(model)
        assert r.startswith('FEDformer(')

    def test_repr_contains_task(self, model):
        """repr should show input/output lengths and channels."""
        r = repr(model)
        assert '96 → 24' in r
        assert '7 channels' in r

    def test_repr_contains_architecture_params(self, model):
        """repr should display FEDformer-specific architecture parameters."""
        r = repr(model)
        assert 'version=Fourier' in r
        assert 'hidden_size=512' in r
        assert 'num_hidden_layers=2' in r
        assert 'modes=64' in r
        assert 'moving_avg=25' in r
        assert 'dropout=0.05' in r
        assert 'activation=gelu' in r

    def test_repr_contains_parameter_count(self, model):
        """repr should include total and trainable parameter counts."""
        r = repr(model)
        assert 'Parameters:' in r
        assert 'trainable' in r

    def test_summary_contains_module_breakdown(self, model):
        """summary() should contain per-module parameter breakdown."""
        s = model.summary()
        assert 'Module' in s
        assert 'Total' in s
        assert 'Trainable' in s

    def test_str_equals_repr(self, model):
        """print(model) uses __repr__ via __str__ fallback."""
        assert str(model) == repr(model)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
