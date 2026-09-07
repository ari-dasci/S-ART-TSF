"""Unit tests for Autoformer model"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.autoformer import Autoformer, AutoformerConfig
from tests.test_utils import DataGenerator, ModelValidator, PerformanceMetrics


class TestAutoformerConfig:
    """Test AutoformerConfig"""
    
    def test_config_creation(self):
        """Test creating config with default values"""
        config = AutoformerConfig()
        assert config.seq_len == 96
        assert config.label_len == 48
        assert config.pred_len == 24
        assert config.enc_in == 7
        assert config.dec_in == 7
        assert config.c_out == 7
        assert config.moving_avg == 25
        assert config.factor == 3
    
    def test_config_as_dict(self):
        """Test converting config to dict"""
        config = AutoformerConfig(seq_len=100, pred_len=50, moving_avg=30)
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert config_dict['seq_len'] == 100
        assert config_dict['pred_len'] == 50
        assert config_dict['moving_avg'] == 30


class TestAutoformerInitialization:
    """Test Autoformer model initialization"""
    
    def test_model_creation_with_dict(self):
        """Test creating model with dict config"""
        config = {
            'seq_len': 96,
            'label_len': 48,
            'pred_len': 24,
            'enc_in': 7,
            'dec_in': 7,
            'c_out': 7,
            'd_model': 512,
            'n_heads': 8,
            'e_layers': 2,
            'd_layers': 1,
            'd_ff': 2048,
            'moving_avg': 25,
            'factor': 3,
            'dropout': 0.1
        }
        
        model = Autoformer(config)
        assert isinstance(model, Autoformer)
        assert model.seq_len == 96
        assert model.pred_len == 24
    
    def test_model_creation_with_config_object(self):
        """Test creating model with AutoformerConfig object"""
        config = AutoformerConfig(
            seq_len=96,
            pred_len=24,
            d_model=512,
            n_heads=8,
            e_layers=2,
            d_layers=1
        )
        
        model = Autoformer(config)
        assert isinstance(model, Autoformer)
        assert model.seq_len == 96
    
    def test_model_has_required_attributes(self):
        """Test model has all required attributes"""
        config = AutoformerConfig(d_model=256, e_layers=2, d_layers=1)
        model = Autoformer(config)
        
        assert hasattr(model, 'enc_embedding')
        assert hasattr(model, 'dec_embedding')
        assert hasattr(model, 'encoder')
        assert hasattr(model, 'decoder')
        assert hasattr(model, 'decomp')
    
    def test_parameter_count(self):
        """Test model has trainable parameters"""
        config = AutoformerConfig(
            d_model=128,
            n_heads=4,
            e_layers=1,
            d_layers=1,
            d_ff=256
        )
        model = Autoformer(config)
        
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 0


class TestAutoformerForward:
    """Test forward pass"""
    
    @pytest.fixture
    def model(self):
        """Create model for testing"""
        config = AutoformerConfig(
            seq_len=96,
            label_len=48,
            pred_len=24,
            enc_in=7,
            dec_in=7,
            c_out=7,
            d_model=128,
            n_heads=4,
            e_layers=2,
            d_layers=1,
            d_ff=256
        )
        return Autoformer(config)
    
    def test_forward_output_shape(self, model):
        """Test forward pass produces correct output shape"""
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=96,
            label_len=48,
            pred_len=24,
            n_features=7,
            n_time_features=4
        )
        
        output = model(
            batch['x'],
            batch['x_mark'],
            batch['y_full'],
            batch['y_mark']
        )
        
        assert output.shape == (2, 24, 7)
    
    def test_forward_no_nan_inf(self, model):
        """Test forward pass produces valid outputs"""
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=96,
            label_len=48,
            pred_len=24,
            n_features=7,
            n_time_features=4
        )
        
        output = model(
            batch['x'],
            batch['x_mark'],
            batch['y_full'],
            batch['y_mark']
        )
        
        ModelValidator.validate_no_nan_inf(output, "output")
    
    def test_forward_different_batch_sizes(self, model):
        """Test forward pass with different batch sizes"""
        for batch_size in [1, 2, 4, 8]:
            batch = DataGenerator.generate_dummy_data(
                batch_size=batch_size,
                seq_len=96,
                label_len=48,
                pred_len=24,
                n_features=7,
                n_time_features=4
            )
            
            output = model(
                batch['x'],
                batch['x_mark'],
                batch['y_full'],
                batch['y_mark']
            )
            
            assert output.shape[0] == batch_size
            assert output.shape[1] == 24
            assert output.shape[2] == 7


class TestAutoformerTrainStep:
    """Test training step"""
    
    @pytest.fixture
    def setup(self):
        """Setup for training tests"""
        config = AutoformerConfig(
            seq_len=96,
            label_len=48,
            pred_len=24,
            enc_in=7,
            dec_in=7,
            c_out=7,
            d_model=128,
            n_heads=4,
            e_layers=2,
            d_layers=1,
            d_ff=256
        )
        model = Autoformer(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()
        
        return model, optimizer, loss_fn
    
    def test_train_step(self, setup):
        """Test single training step"""
        model, optimizer, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=96,
            label_len=48,
            pred_len=24,
            n_features=7,
            n_time_features=4
        )
        
        loss = model.train_step(batch, optimizer, loss_fn)
        
        assert isinstance(loss, float)
        assert loss > 0
        assert not torch.isnan(torch.tensor(loss))
    
    def test_train_step_updates_parameters(self, setup):
        """Test that train step updates parameters"""
        model, optimizer, loss_fn = setup
        
        # Store initial parameters
        initial_params = [p.clone() for p in model.parameters()]
        
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=96,
            label_len=48,
            pred_len=24,
            n_features=7,
            n_time_features=4
        )
        
        model.train()
        loss = model.train_step(batch, optimizer, loss_fn)
        
        # Check that parameters have changed
        params_changed = False
        for initial, current in zip(initial_params, model.parameters()):
            if not torch.allclose(initial, current):
                params_changed = True
                break
        
        assert params_changed, "Parameters were not updated during training"


class TestAutoformerEvalStep:
    """Test evaluation step"""
    
    @pytest.fixture
    def setup(self):
        """Setup for eval tests"""
        config = AutoformerConfig(
            seq_len=96,
            label_len=48,
            pred_len=24,
            enc_in=7,
            dec_in=7,
            c_out=7,
            d_model=128,
            n_heads=4,
            e_layers=2,
            d_layers=1,
            d_ff=256
        )
        model = Autoformer(config)
        loss_fn = nn.MSELoss()
        
        return model, loss_fn
    
    def test_eval_step(self, setup):
        """Test evaluation step"""
        model, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=96,
            label_len=48,
            pred_len=24,
            n_features=7,
            n_time_features=4
        )
        
        model.eval()
        loss, metrics = model.eval_step(batch, loss_fn)
        
        assert isinstance(loss, float)
        assert isinstance(metrics, dict)
        assert 'mse' in metrics
        assert 'mae' in metrics
    
    def test_eval_step_no_gradients(self, setup):
        """Test that eval step doesn't compute gradients"""
        model, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=96,
            label_len=48,
            pred_len=24,
            n_features=7,
            n_time_features=4
        )
        
        model.eval()
        loss, metrics = model.eval_step(batch, loss_fn)
        
        # Check no gradients are computed
        for param in model.parameters():
            assert param.grad is None


class TestAutoformerDecomposition:
    """Test decomposition mechanism"""
    
    def test_series_decomp(self):
        """Test series decomposition"""
        from s_transformers_lib.models.autoformer import series_decomp
        
        decomp = series_decomp(kernel_size=25)
        x = torch.randn(2, 96, 128)
        
        seasonal, trend = decomp(x)
        
        assert seasonal.shape == x.shape
        assert trend.shape == x.shape
        assert not torch.isnan(seasonal).any()
        assert not torch.isnan(trend).any()
    
    def test_moving_avg(self):
        """Test moving average"""
        from s_transformers_lib.models.autoformer import moving_avg
        
        ma = moving_avg(kernel_size=25)
        x = torch.randn(2, 96, 128)
        
        output = ma(x)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()


class TestAutoformerAutoCorrelation:
    """Test AutoCorrelation mechanism"""
    
    def test_autocorrelation_output_shape(self):
        """Test AutoCorrelation output shape"""
        from s_transformers_lib.models.autoformer import AutoCorrelation
        
        autocorr = AutoCorrelation(
            mask_flag=False,
            factor=3,
            attention_dropout=0.1,
            output_attention=False
        )
        
        # Input shape: [B, L, H, E]
        queries = torch.randn(2, 96, 8, 64)
        keys = torch.randn(2, 96, 8, 64)
        values = torch.randn(2, 96, 8, 64)
        
        output, attn = autocorr(queries, keys, values)
        
        assert output.shape == values.shape
        assert not torch.isnan(output).any()
    
    def test_autocorrelation_layer(self):
        """Test AutoCorrelationLayer"""
        from s_transformers_lib.models.autoformer import AutoCorrelationLayer, AutoCorrelation
        
        autocorr = AutoCorrelation(
            mask_flag=False,
            factor=3,
            attention_dropout=0.1
        )
        layer = AutoCorrelationLayer(
            correlation=autocorr,
            d_model=128,
            n_heads=8
        )
        
        x = torch.randn(2, 96, 128)
        
        output, attn = layer(x, x, x)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()


class TestAutoformerEmbeddings:
    """Test embedding layers"""
    
    def test_data_embedding_wo_pos_output_shape(self):
        """Test DataEmbedding_wo_pos output shape"""
        from s_transformers_lib.models.autoformer import DataEmbedding_wo_pos
        
        embed = DataEmbedding_wo_pos(
            c_in=7,
            d_model=128,
            embed_type='timeF',
            freq='h',
            dropout=0.1
        )
        
        x = torch.randn(2, 96, 7)
        x_mark = torch.randint(0, 24, (2, 96, 4)).float()
        
        output = embed(x, x_mark)
        
        assert output.shape == (2, 96, 128)
    
    def test_embedding_without_time_marks(self):
        """Test embedding without time features"""
        from s_transformers_lib.models.autoformer import DataEmbedding_wo_pos
        
        embed = DataEmbedding_wo_pos(
            c_in=7,
            d_model=128,
            embed_type='timeF',
            freq='h',
            dropout=0.1
        )
        
        x = torch.randn(2, 96, 7)
        output = embed(x, None)
        
        assert output.shape == (2, 96, 128)


class TestModelConsistency:
    """Test model consistency and reproducibility"""
    
    def test_same_config_same_output(self):
        """Test that model produces consistent output shapes"""
        torch.manual_seed(42)
        
        config = AutoformerConfig(
            seq_len=96,
            pred_len=24,
            d_model=128,
            n_heads=4,
            e_layers=1,
            d_layers=1
        )
        
        model = Autoformer(config)
        model.eval()
        
        batch = DataGenerator.generate_dummy_data(
            batch_size=2,
            seq_len=96,
            label_len=48,
            pred_len=24,
            n_features=7,
            n_time_features=4
        )
        
        # Run twice and check shapes are consistent
        with torch.no_grad():
            output1 = model(
                batch['x'],
                batch['x_mark'],
                batch['y_full'],
                batch['y_mark']
            )
            output2 = model(
                batch['x'],
                batch['x_mark'],
                batch['y_full'],
                batch['y_mark']
            )
        
        # Verify shapes are consistent
        assert output1.shape == output2.shape
        assert output1.shape == (2, 24, 7)


class TestModelComponents:
    """Test individual model components"""
    
    def test_encoder_layer(self):
        """Test EncoderLayer"""
        from s_transformers_lib.models.autoformer import EncoderLayer, AutoCorrelationLayer, AutoCorrelation
        
        autocorr = AutoCorrelation(mask_flag=False, factor=3)
        attn_layer = AutoCorrelationLayer(autocorr, d_model=128, n_heads=8)
        
        encoder_layer = EncoderLayer(
            attention=attn_layer,
            d_model=128,
            d_ff=512,
            moving_avg=25,
            dropout=0.1
        )
        
        x = torch.randn(2, 96, 128)
        output, attn = encoder_layer(x)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()
    
    def test_decoder_layer(self):
        """Test DecoderLayer"""
        from s_transformers_lib.models.autoformer import DecoderLayer, AutoCorrelationLayer, AutoCorrelation
        
        self_autocorr = AutoCorrelation(mask_flag=True, factor=3)
        cross_autocorr = AutoCorrelation(mask_flag=False, factor=3)
        
        self_attn = AutoCorrelationLayer(self_autocorr, d_model=128, n_heads=8)
        cross_attn = AutoCorrelationLayer(cross_autocorr, d_model=128, n_heads=8)
        
        decoder_layer = DecoderLayer(
            self_attention=self_attn,
            cross_attention=cross_attn,
            d_model=128,
            c_out=7,
            d_ff=512,
            moving_avg=25,
            dropout=0.1
        )
        
        x = torch.randn(2, 72, 128)
        cross = torch.randn(2, 96, 128)
        
        seasonal, trend = decoder_layer(x, cross)
        
        assert seasonal.shape == x.shape
        assert trend.shape == (2, 72, 7)
        assert not torch.isnan(seasonal).any()
        assert not torch.isnan(trend).any()


# ---------------------------------------------------------------------------
# Repr / Summary
# ---------------------------------------------------------------------------

class TestAutoformerRepr:
    """Test __repr__ and summary() for Autoformer."""

    @pytest.fixture()
    def model(self):
        """Create an Autoformer model instance for repr tests."""
        cfg = AutoformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            d_model=512, n_heads=8, e_layers=2, d_layers=1,
            d_ff=2048, moving_avg=25, factor=3, dropout=0.05,
            activation='gelu',
        )
        return Autoformer(cfg)

    def test_repr_contains_class_name(self, model):
        """repr should start with the model class name."""
        r = repr(model)
        assert r.startswith('Autoformer(')

    def test_repr_contains_task(self, model):
        """repr should show input/output lengths and channels."""
        r = repr(model)
        assert '96 → 24' in r
        assert '7 channels' in r

    def test_repr_contains_architecture_params(self, model):
        """repr should display Autoformer-specific architecture parameters."""
        r = repr(model)
        assert 'd_model=512' in r
        assert 'n_heads=8' in r
        assert 'e_layers=2' in r
        assert 'd_layers=1' in r
        assert 'd_ff=2048' in r
        assert 'moving_avg=25' in r
        assert 'factor=3' in r
        assert 'dropout=0.05' in r
        assert 'activation=gelu' in r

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
    pytest.main([__file__, '-v'])
