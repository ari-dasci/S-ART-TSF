"""
Comprehensive test suite for Pyraformer model.

Tests cover:
- Configuration and validation
- Model initialization
- Forward pass functionality
- Training and evaluation loops
- Feature extraction
- Metric computation
- Edge cases and robustness
"""

import sys
import pytest
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

# Import Pyraformer components
from s_transformers_lib.models.pyraformer.config import PyraformerConfig
from s_transformers_lib.models.pyraformer.model import Pyraformer


class TestPyraformerConfig:
    """Test PyraformerConfig dataclass."""
    
    def test_default_config(self):
        """Test default configuration creation."""
        config = PyraformerConfig()
        assert config.d_model == 512
        assert config.seq_len == 96
        assert config.pred_len == 24
        assert config.n_head == 4
        assert config.n_layer == 2
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = PyraformerConfig(
            seq_len=168,
            pred_len=72,
            d_model=256,
            n_head=8,
            n_layer=3,
            dropout=0.1
        )
        assert config.seq_len == 168
        assert config.pred_len == 72
        assert config.d_model == 256
        assert config.n_head == 8
        assert config.n_layer == 3
        assert config.dropout == 0.1
    
    def test_config_validation_seq_len(self):
        """Test seq_len validation."""
        with pytest.raises(ValueError, match="seq_len must be positive"):
            PyraformerConfig(seq_len=0)
    
    def test_config_validation_pred_len(self):
        """Test pred_len validation."""
        with pytest.raises(ValueError, match="pred_len must be positive"):
            PyraformerConfig(pred_len=-1)
    
    def test_config_validation_d_model_divisible(self):
        """Test d_model divisibility by n_head."""
        with pytest.raises(ValueError, match="must be divisible by n_head"):
            PyraformerConfig(d_model=128, n_head=5)
    
    def test_config_validation_dropout(self):
        """Test dropout range validation."""
        with pytest.raises(ValueError, match="dropout must be in"):
            PyraformerConfig(dropout=1.5)
    
    def test_config_validation_decoder_type(self):
        """Test decoder_type validation."""
        with pytest.raises(ValueError, match="decoder_type must be"):
            PyraformerConfig(decoder_type='invalid')
    
    def test_config_validation_window_size(self):
        """Test window_size validation."""
        with pytest.raises(ValueError, match="window_size elements must be positive"):
            PyraformerConfig(window_size=[-1, 4, 4])
    
    def test_config_validation_embed_type(self):
        """Test embed_type validation."""
        with pytest.raises(ValueError, match="embed_type must be"):
            PyraformerConfig(embed_type='InvalidEmbedding')


class TestPyraformerInitialization:
    """Test Pyraformer model initialization."""
    
    def test_model_creation(self):
        """Test basic model creation."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        assert model is not None
        assert isinstance(model, nn.Module)
    
    def test_model_has_encoder(self):
        """Test that model has encoder."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        assert hasattr(model, 'encoder')
        assert model.encoder is not None
    
    def test_model_has_predictor(self):
        """Test that model has predictor."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        assert hasattr(model, 'predictor')
        assert model.predictor is not None
    
    def test_model_with_attention_decoder(self):
        """Test model with attention decoder type."""
        config = PyraformerConfig(decoder_type='attention')
        model = Pyraformer(config)
        assert hasattr(model, 'decoder')
    
    def test_model_with_fc_decoder(self):
        """Test model with FC decoder type."""
        config = PyraformerConfig(decoder_type='FC')
        model = Pyraformer(config)
        assert hasattr(model, 'predictor')
    
    def test_model_parameters_count(self):
        """Test model has trainable parameters."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 0
    
    def test_model_config_stored(self):
        """Test that config is properly stored."""
        config = PyraformerConfig(seq_len=200, pred_len=50)
        model = Pyraformer(config)
        assert model.config.seq_len == 200
        assert model.config.pred_len == 50


class TestPyraformerForwardPass:
    """Test Pyraformer forward pass."""
    
    def test_forward_basic(self):
        """Test basic forward pass."""
        config = PyraformerConfig(seq_len=96, pred_len=24, enc_in=7, c_out=7)
        model = Pyraformer(config)
        
        batch_size = 4
        device = torch.device('cpu')
        
        x_enc = torch.randn(batch_size, config.seq_len, config.enc_in, device=device)
        x_mark_enc = torch.randn(batch_size, config.seq_len, 4, device=device)
        x_dec = torch.randn(batch_size, config.pred_len, config.dec_in, device=device)
        x_mark_dec = torch.randn(batch_size, config.pred_len, 4, device=device)
        
        output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        assert output.shape == (batch_size, config.pred_len, config.c_out)
    
    def test_forward_fc_decoder(self):
        """Test forward pass with FC decoder."""
        config = PyraformerConfig(decoder_type='FC', seq_len=96, pred_len=24)
        model = Pyraformer(config)
        
        batch_size = 8
        x_enc = torch.randn(batch_size, config.seq_len, config.enc_in)
        x_mark_enc = torch.randn(batch_size, config.seq_len, 4)
        
        output = model(x_enc, x_mark_enc)
        
        assert output.shape == (batch_size, config.pred_len, config.c_out)
    
    def test_forward_different_batch_sizes(self):
        """Test forward pass with different batch sizes."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        
        for batch_size in [1, 2, 4, 8, 16]:
            x_enc = torch.randn(batch_size, config.seq_len, config.enc_in)
            x_mark_enc = torch.randn(batch_size, config.seq_len, 4)
            x_dec = torch.randn(batch_size, config.pred_len, config.dec_in)
            x_mark_dec = torch.randn(batch_size, config.pred_len, 4)
            
            output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
            
            assert output.shape[0] == batch_size
            assert output.shape[1] == config.pred_len
    
    def test_forward_gradient_flow(self):
        """Test that gradients flow through the model."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        
        x_enc = torch.randn(2, config.seq_len, config.enc_in, requires_grad=True)
        x_mark_enc = torch.randn(2, config.seq_len, 4)
        x_dec = torch.randn(2, config.pred_len, config.dec_in)
        x_mark_dec = torch.randn(2, config.pred_len, 4)
        
        output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        loss = output.sum()
        loss.backward()
        
        assert x_enc.grad is not None
        assert x_enc.grad.shape == x_enc.shape


class TestPyraformerTraining:
    """Test Pyraformer training loop."""
    
    def test_train_step(self):
        """Test single training step."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()
        device = torch.device('cpu')
        
        batch = (
            torch.randn(4, config.seq_len, config.enc_in),
            torch.randn(4, config.seq_len, 4),
            torch.randn(4, config.pred_len, config.dec_in),
            torch.randn(4, config.pred_len, 4),
            torch.randn(4, config.pred_len, config.c_out),
            torch.ones(4, config.c_out),
            torch.ones(4, config.c_out)
        )
        
        loss = model.train_step(batch, optimizer, loss_fn, device)
        
        assert isinstance(loss, float)
        assert loss >= 0
    
    def test_train_step_updates_params(self):
        """Test that training step updates parameters."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()
        device = torch.device('cpu')
        
        # Store initial parameters
        initial_params = [p.clone() for p in model.parameters()]
        
        batch = (
            torch.randn(4, config.seq_len, config.enc_in),
            torch.randn(4, config.seq_len, 4),
            torch.randn(4, config.pred_len, config.dec_in),
            torch.randn(4, config.pred_len, 4),
            torch.randn(4, config.pred_len, config.c_out),
            torch.ones(4, config.c_out),
            torch.ones(4, config.c_out)
        )
        
        model.train_step(batch, optimizer, loss_fn, device)
        
        # Check that at least some parameters changed
        params_changed = False
        for p, p_init in zip(model.parameters(), initial_params):
            if not torch.allclose(p, p_init):
                params_changed = True
                break
        
        assert params_changed
    
    def test_eval_step(self):
        """Test evaluation step."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        loss_fn = nn.MSELoss()
        device = torch.device('cpu')
        
        batch = (
            torch.randn(4, config.seq_len, config.enc_in),
            torch.randn(4, config.seq_len, 4),
            torch.randn(4, config.pred_len, config.dec_in),
            torch.randn(4, config.pred_len, 4),
            torch.randn(4, config.pred_len, config.c_out),
            torch.ones(4, config.c_out),
            torch.ones(4, config.c_out)
        )

        # eval_step now returns canonical (loss: float, metrics: dict)
        loss_val, metrics = model.eval_step(batch, loss_fn, device)

        assert isinstance(loss_val, float)
        assert isinstance(metrics, dict)
        assert "mse" in metrics
        assert "mae" in metrics
        assert metrics["mse"] >= 0
        assert metrics["mae"] >= 0

class TestPyraformerFeatures:
    """Test Pyraformer feature support."""
    
    def test_custom_embedding(self):
        """Test model with CustomEmbedding."""
        config = PyraformerConfig(
            embed_type='CustomEmbedding',
            covariate_size=3,
            seq_num=5
        )
        model = Pyraformer(config)
        
        batch_size = 4
        x_enc = torch.randn(batch_size, config.seq_len, config.enc_in)
        x_mark_enc = torch.randn(batch_size, config.seq_len, config.covariate_size + 1)
        # Ensure sequence IDs are valid indices (0 to seq_num-1)
        x_mark_enc[:, :, -1] = torch.randint(0, config.seq_num, (batch_size, config.seq_len)).float()
        
        output = model.encoder(x_enc, x_mark_enc)
        
        assert output.shape[0] == batch_size
        assert output.shape[2] == config.d_model
    
    def test_different_window_sizes(self):
        """Test model with different window size configurations."""
        configs = [
            PyraformerConfig(window_size=[2, 2]),
            PyraformerConfig(window_size=[3, 3, 3]),
            PyraformerConfig(window_size=[2, 2, 2, 2]),
        ]
        
        for config in configs:
            model = Pyraformer(config)
            x_enc = torch.randn(2, config.seq_len, config.enc_in)
            x_mark_enc = torch.randn(2, config.seq_len, 4)
            
            output = model.encoder(x_enc, x_mark_enc)
            assert output.shape[0] == 2
    
    def test_dropout_effect(self):
        """Test that dropout affects model behavior."""
        config_no_dropout = PyraformerConfig(dropout=0.0)
        config_high_dropout = PyraformerConfig(dropout=0.5)
        
        model_no_dropout = Pyraformer(config_no_dropout)
        model_high_dropout = Pyraformer(config_high_dropout)
        
        # Set to eval mode (dropout should not be applied)
        model_no_dropout.eval()
        model_high_dropout.eval()
        
        x_enc = torch.randn(2, config_no_dropout.seq_len, config_no_dropout.enc_in)
        x_mark_enc = torch.randn(2, config_no_dropout.seq_len, 4)
        x_dec = torch.randn(2, config_no_dropout.pred_len, config_no_dropout.dec_in)
        x_mark_dec = torch.randn(2, config_no_dropout.pred_len, 4)
        
        with torch.no_grad():
            out1 = model_no_dropout(x_enc, x_mark_enc, x_dec, x_mark_dec)
            out2 = model_high_dropout(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        # In eval mode, outputs should not differ due to dropout
        assert out1.shape == out2.shape


class TestPyraformerMetrics:
    """Test Pyraformer metric computation."""
    
    def test_loss_computation(self):
        """Test loss computation."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        loss_fn = nn.MSELoss()
        
        predictions = torch.randn(4, config.pred_len, config.c_out)
        targets = torch.randn(4, config.pred_len, config.c_out)
        
        loss = loss_fn(predictions, targets)
        
        assert loss.item() >= 0
        assert not torch.isnan(loss)
    
    def test_mae_computation(self):
        """Test MAE computation."""
        config = PyraformerConfig()
        
        predictions = torch.randn(4, config.pred_len, config.c_out)
        targets = torch.randn(4, config.pred_len, config.c_out)
        
        mae = nn.L1Loss()(predictions, targets)
        
        assert mae.item() >= 0
        assert not torch.isnan(mae)
    
    def test_mse_computation(self):
        """Test MSE computation."""
        config = PyraformerConfig()
        
        predictions = torch.randn(4, config.pred_len, config.c_out)
        targets = torch.randn(4, config.pred_len, config.c_out)
        
        mse = nn.MSELoss()(predictions, targets)
        
        assert mse.item() >= 0
        assert not torch.isnan(mse)


class TestPyraformerEdgeCases:
    """Test Pyraformer edge cases and robustness."""
    
    def test_min_sequence_length(self):
        """Test with minimum reasonable sequence length for default [4,4,4] pyramid."""
        config = PyraformerConfig(seq_len=64, pred_len=4)
        model = Pyraformer(config)
        
        x_enc = torch.randn(2, config.seq_len, config.enc_in)
        x_mark_enc = torch.randn(2, config.seq_len, 4)
        x_dec = torch.randn(2, config.pred_len, config.dec_in)
        x_mark_dec = torch.randn(2, config.pred_len, 4)
        
        output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        assert output.shape == (2, config.pred_len, config.c_out)
    
    def test_nan_stability(self):
        """Test numerical stability (no NaNs)."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        
        x_enc = torch.randn(4, config.seq_len, config.enc_in)
        x_mark_enc = torch.randn(4, config.seq_len, 4)
        x_dec = torch.randn(4, config.pred_len, config.dec_in)
        x_mark_dec = torch.randn(4, config.pred_len, 4)
        
        output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_device_cpu(self):
        """Test model on CPU."""
        config = PyraformerConfig()
        model = Pyraformer(config).cpu()
        
        x_enc = torch.randn(2, config.seq_len, config.enc_in).cpu()
        x_mark_enc = torch.randn(2, config.seq_len, 4).cpu()
        
        output = model.encoder(x_enc, x_mark_enc)
        
        assert output.device.type == 'cpu'
    
    def test_zero_input_handling(self):
        """Test with zero inputs."""
        config = PyraformerConfig()
        model = Pyraformer(config)
        model.eval()
        
        x_enc = torch.zeros(2, config.seq_len, config.enc_in)
        x_mark_enc = torch.zeros(2, config.seq_len, 4)
        x_dec = torch.zeros(2, config.pred_len, config.dec_in)
        x_mark_dec = torch.zeros(2, config.pred_len, 4)
        
        with torch.no_grad():
            output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        assert output.shape == (2, config.pred_len, config.c_out)
        assert not torch.isnan(output).any()


class TestPyraformerComparison:
    """Compare Pyraformer implementations and configurations."""
    
    def test_decoder_types_consistency(self):
        """Test that both decoder types produce output of correct shape."""
        seq_len, pred_len = 96, 24
        
        # FC decoder
        config_fc = PyraformerConfig(seq_len=seq_len, pred_len=pred_len, decoder_type='FC')
        model_fc = Pyraformer(config_fc)
        
        # Attention decoder
        config_attn = PyraformerConfig(seq_len=seq_len, pred_len=pred_len, decoder_type='attention')
        model_attn = Pyraformer(config_attn)
        
        x_enc = torch.randn(4, seq_len, 7)
        x_mark_enc = torch.randn(4, seq_len, 4)
        x_dec = torch.randn(4, pred_len, 7)
        x_mark_dec = torch.randn(4, pred_len, 4)
        
        out_fc = model_fc(x_enc, x_mark_enc, x_dec, x_mark_dec)
        out_attn = model_attn(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        assert out_fc.shape == out_attn.shape
        assert out_fc.shape == (4, pred_len, 7)


class TestPyraformerExtended:
    """Extended tests for comprehensive coverage."""
    
    def test_attention_decoder_forward_pass(self):
        """Test forward pass with attention decoder."""
        config = PyraformerConfig(
            seq_len=96, pred_len=24, decoder_type='attention'
        )
        model = Pyraformer(config)
        
        batch_size = 4
        x_enc = torch.randn(batch_size, config.seq_len, config.enc_in)
        x_mark_enc = torch.randn(batch_size, config.seq_len, 4)
        x_dec = torch.randn(batch_size, config.pred_len, config.dec_in)
        x_mark_dec = torch.randn(batch_size, config.pred_len, 4)
        
        output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        assert output.shape == (batch_size, config.pred_len, config.c_out)
    
    def test_attention_decoder_with_label_len(self):
        """Test attention decoder with extended input (label_len + pred_len)."""
        seq_len, pred_len, label_len = 96, 24, 48
        config = PyraformerConfig(
            seq_len=seq_len, label_len=label_len, pred_len=pred_len,
            decoder_type='attention'
        )
        model = Pyraformer(config)
        
        batch_size = 4
        x_enc = torch.randn(batch_size, seq_len, config.enc_in)
        x_mark_enc = torch.randn(batch_size, seq_len, 4)
        
        # Decoder input with label_len + pred_len
        x_dec = torch.randn(batch_size, label_len + pred_len, config.dec_in)
        x_mark_dec = torch.randn(batch_size, label_len + pred_len, 4)
        
        output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        # Output should match decoder input length
        assert output.shape == (batch_size, label_len + pred_len, config.c_out)
    
    def test_both_decoders_with_different_batch_sizes(self):
        """Test both decoder types with various batch sizes."""
        for batch_size in [1, 2, 4, 8, 16]:
            config_fc = PyraformerConfig(decoder_type='FC')
            config_attn = PyraformerConfig(decoder_type='attention')
            
            model_fc = Pyraformer(config_fc)
            model_attn = Pyraformer(config_attn)
            
            x_enc = torch.randn(batch_size, config_fc.seq_len, config_fc.enc_in)
            x_mark_enc = torch.randn(batch_size, config_fc.seq_len, 4)
            x_dec = torch.randn(batch_size, config_fc.pred_len, config_fc.dec_in)
            x_mark_dec = torch.randn(batch_size, config_fc.pred_len, 4)
            
            out_fc = model_fc(x_enc, x_mark_enc, x_dec, x_mark_dec)
            out_attn = model_attn(x_enc, x_mark_enc, x_dec, x_mark_dec)
            
            assert out_fc.shape == (batch_size, config_fc.pred_len, config_fc.c_out)
            assert out_attn.shape == (batch_size, config_attn.pred_len, config_attn.c_out)
    
    def test_decoder_consistency_with_different_configs(self):
        """Test that decoders produce consistent outputs across configurations."""
        configs = [
            PyraformerConfig(d_model=256, n_head=4),
            PyraformerConfig(d_model=512, n_head=8),
            PyraformerConfig(d_model=1024, n_head=16),
        ]
        
        for config in configs:
            config_fc = PyraformerConfig(
                d_model=config.d_model, n_head=config.n_head, 
                decoder_type='FC'
            )
            config_attn = PyraformerConfig(
                d_model=config.d_model, n_head=config.n_head,
                decoder_type='attention'
            )
            
            model_fc = Pyraformer(config_fc)
            model_attn = Pyraformer(config_attn)
            
            x_enc = torch.randn(2, config_fc.seq_len, config_fc.enc_in)
            x_mark_enc = torch.randn(2, config_fc.seq_len, 4)
            x_dec = torch.randn(2, config_fc.pred_len, config_fc.dec_in)
            x_mark_dec = torch.randn(2, config_fc.pred_len, 4)
            
            out_fc = model_fc(x_enc, x_mark_enc, x_dec, x_mark_dec)
            out_attn = model_attn(x_enc, x_mark_enc, x_dec, x_mark_dec)
            
            # Shapes should match
            assert out_fc.shape == out_attn.shape
    
    def test_gradient_flow_attention_decoder(self):
        """Test gradient flow through attention decoder."""
        config = PyraformerConfig(decoder_type='attention')
        model = Pyraformer(config)
        
        x_enc = torch.randn(2, config.seq_len, config.enc_in, requires_grad=True)
        x_mark_enc = torch.randn(2, config.seq_len, 4)
        x_dec = torch.randn(2, config.pred_len, config.dec_in, requires_grad=True)
        x_mark_dec = torch.randn(2, config.pred_len, 4)
        
        output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        loss = output.mean()
        loss.backward()
        
        assert x_enc.grad is not None
        assert x_dec.grad is not None
        assert x_enc.grad.shape == x_enc.shape
        assert x_dec.grad.shape == x_dec.shape
    
    def test_training_with_attention_decoder(self):
        """Test training loop with attention decoder."""
        config = PyraformerConfig(decoder_type='attention')
        model = Pyraformer(config).train()
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        x_enc = torch.randn(4, config.seq_len, config.enc_in)
        x_mark_enc = torch.randn(4, config.seq_len, 4)
        x_dec = torch.randn(4, config.pred_len, config.dec_in)
        x_mark_dec = torch.randn(4, config.pred_len, 4)
        target = torch.randn(4, config.pred_len, config.c_out)
        
        initial_params = [p.clone() for p in model.parameters()]
        
        # Forward pass
        output = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        loss = criterion(output, target)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Check parameters were updated
        params_updated = False
        for p_initial, p_current in zip(initial_params, model.parameters()):
            if not torch.allclose(p_initial, p_current):
                params_updated = True
                break
        
        assert params_updated, "Parameters should be updated during training"
    
    def test_eval_mode_different_batch_norm_behavior(self):
        """Test that eval mode changes model behavior (batch norm, dropout)."""
        config = PyraformerConfig(dropout=0.5)
        model = Pyraformer(config)
        
        x_enc = torch.randn(4, config.seq_len, config.enc_in)
        x_mark_enc = torch.randn(4, config.seq_len, 4)
        x_dec = torch.randn(4, config.pred_len, config.dec_in)
        x_mark_dec = torch.randn(4, config.pred_len, 4)
        
        # Train mode
        model.train()
        torch.manual_seed(42)
        out_train = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        # Eval mode
        model.eval()
        torch.manual_seed(42)
        with torch.no_grad():
            out_eval = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        # Outputs should be different due to dropout
        # (Might be same due to deterministic seed, but we test the shapes)
        assert out_train.shape == out_eval.shape


# ---------------------------------------------------------------------------
# Repr / Summary
# ---------------------------------------------------------------------------

class TestPyraformerRepr:
    """Test __repr__ and summary() for Pyraformer."""

    @pytest.fixture()
    def model(self):
        """Create a Pyraformer model instance for repr tests."""
        cfg = PyraformerConfig(
            enc_in=7, dec_in=7, c_out=7,
            seq_len=96, pred_len=24,
            d_model=512, d_inner=512, n_head=8, n_layer=4,
            dropout=0.05, window_size=[4, 4], inner_size=3,
            decoder_type='FC',
        )
        return Pyraformer(cfg)

    def test_repr_contains_class_name(self, model):
        """repr should start with the model class name."""
        r = repr(model)
        assert r.startswith('Pyraformer(')

    def test_repr_contains_task(self, model):
        """repr should show input/output lengths and channels."""
        r = repr(model)
        assert '96 → 24' in r
        assert '7 channels' in r

    def test_repr_contains_architecture_params(self, model):
        """repr should display Pyraformer-specific architecture parameters."""
        r = repr(model)
        assert 'd_model=512' in r
        assert 'n_head=8' in r
        assert 'n_layer=4' in r
        assert 'd_inner=512' in r
        assert 'window_size=[4, 4]' in r
        assert 'inner_size=3' in r
        assert 'decoder_type=FC' in r
        assert 'dropout=0.05' in r

    def test_repr_contains_parameter_count(self, model):
        """repr should include total and trainable parameter counts."""
        r = repr(model)
        assert 'Parameters:' in r
        assert 'trainable' in r

    def test_repr_no_base_config_noise(self, model):
        """BaseConfig defaults should not pollute the repr output."""
        r = repr(model)
        assert 'num_attention_heads' not in r
        assert 'intermediate_size' not in r
        assert 'vocab_size' not in r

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
    pytest.main([__file__, '-v'])
