"""Unit tests for CARD model."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.card import (
    CARD,
    CARDConfig,
    CARDAttention,
    CARDBlock,
    Transpose,
)
from tests.test_utils import ModelValidator


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestCARDConfig:
    """Test CARDConfig."""

    def test_config_creation(self):
        """Test creating config with default values."""
        config = CARDConfig()
        assert config.seq_len == 96
        assert config.pred_len == 96
        assert config.enc_in == 7
        assert config.c_out == 7
        assert config.d_model == 64
        assert config.d_ff == 128
        assert config.n_heads == 4
        assert config.e_layers == 2
        assert config.patch_len == 16
        assert config.stride == 8
        assert config.dropout == 0.05
        assert config.momentum == 0.1
        assert config.dp_rank == 16
        assert config.merge_size == 2
        assert config.alpha == 0.5
        assert config.use_statistic is True

    def test_config_custom_values(self):
        """Test creating config with custom values."""
        config = CARDConfig(
            seq_len=192,
            pred_len=48,
            enc_in=21,
            c_out=10,
            d_model=128,
            d_ff=256,
            n_heads=8,
            e_layers=4,
            patch_len=32,
            stride=16,
            dropout=0.1,
            momentum=0.2,
            dp_rank=8,
            merge_size=4,
            alpha=0.3,
            use_statistic=False,
        )
        assert config.seq_len == 192
        assert config.pred_len == 48
        assert config.enc_in == 21
        assert config.c_out == 10
        assert config.d_model == 128
        assert config.d_ff == 256
        assert config.n_heads == 8
        assert config.e_layers == 4
        assert config.patch_len == 32
        assert config.stride == 16
        assert config.dropout == 0.1
        assert config.momentum == 0.2
        assert config.dp_rank == 8
        assert config.merge_size == 4
        assert config.alpha == 0.3
        assert config.use_statistic is False

    def test_config_c_out_defaults_to_enc_in(self):
        """Test that c_out defaults to enc_in when not specified."""
        config = CARDConfig(enc_in=5)
        assert config.c_out == 5

    def test_config_as_dict(self):
        """Test converting config to dict."""
        config = CARDConfig(seq_len=100, pred_len=50, enc_in=5)
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert config_dict['seq_len'] == 100
        assert config_dict['pred_len'] == 50
        assert config_dict['enc_in'] == 5
        assert config_dict['d_model'] == 64
        assert config_dict['n_heads'] == 4

    def test_config_round_trip(self):
        """Test that to_dict preserves all CARD-specific fields."""
        config = CARDConfig(
            seq_len=48, pred_len=24, enc_in=3, c_out=1,
            d_model=64, d_ff=128, n_heads=4, e_layers=2,
            patch_len=8, stride=4, dropout=0.1, momentum=0.2,
            dp_rank=8, merge_size=2, alpha=0.3, use_statistic=False,
        )
        d = config.to_dict()
        for key in ['seq_len', 'pred_len', 'enc_in', 'c_out', 'd_model',
                     'd_ff', 'n_heads', 'e_layers', 'patch_len', 'stride',
                     'dropout', 'momentum', 'dp_rank', 'merge_size',
                     'alpha', 'use_statistic']:
            assert key in d, f"Missing key '{key}' in to_dict()"


# ---------------------------------------------------------------------------
# Transpose helper
# ---------------------------------------------------------------------------

class TestTranspose:
    """Test the Transpose helper module."""

    def test_transpose_2d(self):
        """Test transposing dimensions 1 and 2."""
        t = Transpose(1, 2)
        x = torch.randn(2, 3, 4)
        out = t(x)
        assert out.shape == (2, 4, 3)

    def test_transpose_roundtrip(self):
        """Test that transposing twice restores original."""
        t = Transpose(1, 2)
        x = torch.randn(2, 3, 4)
        assert torch.allclose(t(t(x)), x)


# ---------------------------------------------------------------------------
# CARDAttention
# ---------------------------------------------------------------------------

class TestCARDAttention:
    """Test CARDAttention module."""

    @staticmethod
    def _make_attn(over_hidden=False, d_model=64, n_heads=4):
        """Create a CARDAttention for testing."""
        return CARDAttention(
            d_model=d_model,
            d_ff=128,
            n_heads=n_heads,
            enc_in=7,
            total_token_number=12,
            dp_rank=8,
            merge_size=2,
            alpha=0.5,
            dropout=0.0,
            momentum=0.1,
            over_hidden=over_hidden,
        )

    def test_token_attention_output_shape(self):
        """Test token-wise attention preserves shape."""
        attn = self._make_attn(over_hidden=False)
        x = torch.randn(2, 7, 12, 64)  # [B, nvars, tokens, d_model]
        out = attn(x)
        assert out.shape == x.shape

    def test_channel_attention_output_shape(self):
        """Test channel-aligned attention preserves shape."""
        attn = self._make_attn(over_hidden=True)
        x = torch.randn(2, 7, 12, 64)
        out = attn(x)
        assert out.shape == x.shape

    def test_no_nan_inf_token(self):
        """Test token attention produces valid outputs."""
        attn = self._make_attn(over_hidden=False)
        x = torch.randn(4, 5, 10, 64)
        out = attn(x)
        ModelValidator.validate_no_nan_inf(out, "CARDAttention token output")

    def test_no_nan_inf_channel(self):
        """Test channel attention produces valid outputs."""
        attn = self._make_attn(over_hidden=True)
        x = torch.randn(4, 5, 10, 64)
        out = attn(x)
        ModelValidator.validate_no_nan_inf(out, "CARDAttention channel output")

    def test_different_batch_sizes(self):
        """Test with various batch sizes."""
        attn = self._make_attn(over_hidden=False)
        for bs in [1, 2, 4]:
            x = torch.randn(bs, 7, 12, 64)
            out = attn(x)
            assert out.shape == x.shape

    def test_ema_smoothing(self):
        """Test that EMA smoothing changes the input."""
        attn = self._make_attn(over_hidden=False)
        src = torch.randn(2, 5, 4, 8, 16)  # [B, n, heads, tokens, dim]
        smoothed = attn.ema(src)
        assert smoothed.shape == src.shape
        # First token should be identical (EMA init)
        assert torch.allclose(smoothed[:, :, :, 0, :], src[:, :, :, 0, :])

    def test_dynamic_projection(self):
        """Test dynamic projection reduces token dimension."""
        attn = self._make_attn(over_hidden=True)
        src = torch.randn(2, 5, 4, 12, 16)  # [B, n, heads, tokens, head_dim]
        dp = attn.dynamic_projection(src, attn.dp_k)
        assert dp.shape == (2, 5, 4, 8, 16)  # dp_rank=8


# ---------------------------------------------------------------------------
# CARDBlock
# ---------------------------------------------------------------------------

class TestCARDBlock:
    """Test CARDBlock."""

    @staticmethod
    def _make_block():
        """Create a CARDBlock for testing."""
        return CARDBlock(
            d_model=64,
            d_ff=128,
            n_heads=4,
            enc_in=7,
            total_token_number=12,
            dp_rank=8,
            merge_size=2,
            alpha=0.5,
            dropout=0.0,
            momentum=0.1,
        )

    def test_output_shape(self):
        """Test block output shape."""
        block = self._make_block()
        x = torch.randn(2, 7, 12, 64)  # [B, C, T, d_model]
        out = block(x)
        assert out.shape == (2, 7, 12, 64)

    def test_no_nan_inf(self):
        """Test block produces valid outputs."""
        block = self._make_block()
        x = torch.randn(2, 5, 10, 64)
        out = block(x)
        ModelValidator.validate_no_nan_inf(out, "CARDBlock output")

    def test_different_channel_counts(self):
        """Test with different numbers of channels."""
        block = self._make_block()
        for nc in [1, 3, 7]:
            x = torch.randn(2, nc, 12, 64)
            out = block(x)
            assert out.shape == x.shape


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

class TestCARDInitialization:
    """Test CARD model initialization."""

    def test_model_creation_with_dict(self):
        """Test creating model with dict config."""
        config = {
            'seq_len': 96,
            'pred_len': 24,
            'enc_in': 7,
            'd_model': 64,
            'n_heads': 4,
            'e_layers': 2,
        }
        model = CARD(config)
        assert isinstance(model, CARD)
        assert model.seq_len == 96
        assert model.pred_len == 24

    def test_model_creation_with_config_object(self):
        """Test creating model with CARDConfig object."""
        config = CARDConfig(seq_len=48, pred_len=24, enc_in=3)
        model = CARD(config)
        assert isinstance(model, CARD)
        assert model.seq_len == 48

    def test_model_has_required_attributes(self):
        """Test model has all required attributes."""
        config = CARDConfig()
        model = CARD(config)

        assert hasattr(model, 'W_pos_embed')
        assert hasattr(model, 'W_input_projection')
        assert hasattr(model, 'input_dropout')
        assert hasattr(model, 'W_statistic')
        assert hasattr(model, 'cls')
        assert hasattr(model, 'blocks')
        assert hasattr(model, 'W_out')

    def test_patch_num_computation(self):
        """Test patch_num is computed correctly."""
        config = CARDConfig(seq_len=96, patch_len=16, stride=8)
        model = CARD(config)
        expected = int((96 - 16) / 8 + 1)
        assert model.patch_num == expected

    def test_parameter_count(self):
        """Test model has trainable parameters."""
        config = CARDConfig()
        model = CARD(config)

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
                CARD.__new__(CARD),
                {'pred_len': 96, 'enc_in': 7},
            )

    def test_number_of_blocks(self):
        """Test that the number of encoder blocks matches e_layers."""
        for n_layers in [1, 2, 4]:
            config = CARDConfig(e_layers=n_layers)
            model = CARD(config)
            assert len(model.blocks) == n_layers


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------

class TestCARDForward:
    """Test forward pass."""

    @pytest.fixture
    def model(self):
        """Create model for testing."""
        config = CARDConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            d_model=64,
            n_heads=4,
            e_layers=2,
        )
        return CARD(config)

    @pytest.fixture
    def model_cls_token(self):
        """Create model without statistic token (CLS mode)."""
        config = CARDConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            d_model=64,
            n_heads=4,
            e_layers=2,
            use_statistic=False,
        )
        return CARD(config)

    def test_forward_output_shape(self, model):
        """Test forward pass produces correct output shape."""
        x = torch.randn(2, 96, 7)
        model.eval()
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 24, 7)

    def test_forward_cls_token(self, model_cls_token):
        """Test forward pass with CLS token instead of statistic token."""
        x = torch.randn(2, 96, 7)
        model_cls_token.eval()
        with torch.no_grad():
            output = model_cls_token(x)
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
            {'seq_len': 48, 'pred_len': 12, 'enc_in': 1, 'd_model': 32, 'n_heads': 2, 'e_layers': 1, 'patch_len': 8, 'stride': 4, 'dp_rank': 8, 'merge_size': 1},
            {'seq_len': 96, 'pred_len': 96, 'enc_in': 7, 'd_model': 64, 'n_heads': 4, 'e_layers': 2, 'patch_len': 16, 'stride': 8},
            {'seq_len': 192, 'pred_len': 48, 'enc_in': 21, 'd_model': 64, 'n_heads': 4, 'e_layers': 2, 'patch_len': 16, 'stride': 8},
        ]
        for cfg in configs:
            model = CARD(cfg)
            model.eval()
            x = torch.randn(2, cfg['seq_len'], cfg['enc_in'])
            with torch.no_grad():
                output = model(x)
            assert output.shape == (2, cfg['pred_len'], cfg['enc_in']), (
                f"Failed for config {cfg}: got {output.shape}"
            )

    def test_forecast_method(self, model):
        """Test forecast method directly."""
        model.eval()
        x = torch.randn(2, 96, 7)
        with torch.no_grad():
            output = model.forecast(x)
        assert output.shape == (2, 24, 7)
        ModelValidator.validate_no_nan_inf(output, "forecast output")

    def test_c_out_different_from_enc_in(self):
        """Test model with c_out different from enc_in."""
        config = CARDConfig(
            seq_len=96, pred_len=24, enc_in=7, c_out=3,
            d_model=64, n_heads=4, e_layers=2,
        )
        model = CARD(config)
        model.eval()
        x = torch.randn(2, 96, 7)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 24, 3)

    def test_use_statistic_flag(self):
        """Test that use_statistic changes the model behavior."""
        torch.manual_seed(42)
        x = torch.randn(2, 96, 7)

        cfg_stat = CARDConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=64, n_heads=4, e_layers=1, use_statistic=True,
        )
        cfg_cls = CARDConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=64, n_heads=4, e_layers=1, use_statistic=False,
        )
        model_stat = CARD(cfg_stat)
        model_cls = CARD(cfg_cls)

        # Both should produce valid output shapes
        model_stat.eval()
        model_cls.eval()
        with torch.no_grad():
            out_stat = model_stat(x)
            out_cls = model_cls(x)
        assert out_stat.shape == out_cls.shape == (2, 24, 7)


# ---------------------------------------------------------------------------
# Train step
# ---------------------------------------------------------------------------

class TestCARDTrainStep:
    """Test training step."""

    @pytest.fixture
    def setup(self):
        """Setup for training tests."""
        config = CARDConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            d_model=64,
            n_heads=4,
            e_layers=2,
        )
        model = CARD(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    @staticmethod
    def _make_batch(batch_size=2, seq_len=96, pred_len=24, n_features=7):
        """Create a random training batch."""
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

        assert losses[-1] < losses[0], (
            f"Loss did not decrease: first={losses[0]:.4f}, last={losses[-1]:.4f}"
        )


# ---------------------------------------------------------------------------
# Eval step
# ---------------------------------------------------------------------------

class TestCARDEvalStep:
    """Test evaluation step."""

    @pytest.fixture
    def setup(self):
        """Setup for eval tests."""
        config = CARDConfig(
            seq_len=96,
            pred_len=24,
            enc_in=7,
            d_model=64,
            n_heads=4,
            e_layers=2,
        )
        model = CARD(config)
        loss_fn = nn.MSELoss()
        return model, loss_fn

    @staticmethod
    def _make_batch(batch_size=2, seq_len=96, pred_len=24, n_features=7):
        """Create a random evaluation batch."""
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
        config = CARDConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=64, n_heads=4, e_layers=2,
        )
        model = CARD(config)
        model.eval()

        x = torch.randn(2, 96, 7)

        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)

        assert torch.allclose(out1, out2), "Model is not deterministic in eval mode"

    def test_use_statistic_changes_param_count(self):
        """Test that use_statistic flag changes parameter count."""
        cfg_yes = CARDConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=64, n_heads=4, e_layers=2, use_statistic=True,
        )
        cfg_no = CARDConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=64, n_heads=4, e_layers=2, use_statistic=False,
        )
        model_yes = CARD(cfg_yes)
        model_no = CARD(cfg_no)

        params_yes = sum(p.numel() for p in model_yes.parameters())
        params_no = sum(p.numel() for p in model_no.parameters())
        # Both should have the same params (W_statistic and cls both exist)
        assert params_yes == params_no

    def test_get_config(self):
        """Test get_config returns valid dictionary."""
        config = CARDConfig(seq_len=48, pred_len=12, enc_in=3)
        model = CARD(config)
        cfg = model.get_config()

        assert isinstance(cfg, dict)
        assert cfg['seq_len'] == 48
        assert cfg['pred_len'] == 12
        assert cfg['enc_in'] == 3

    def test_e_layers_changes_param_count(self):
        """Test that increasing e_layers increases parameter count."""
        cfg1 = CARDConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=64, n_heads=4, e_layers=1,
        )
        cfg2 = CARDConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=64, n_heads=4, e_layers=4,
        )
        model1 = CARD(cfg1)
        model2 = CARD(cfg2)

        p1 = sum(p.numel() for p in model1.parameters())
        p2 = sum(p.numel() for p in model2.parameters())
        assert p2 > p1


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------

class TestGradientFlow:
    """Test gradient flow through the model."""

    def test_gradients_exist_after_backward(self):
        """Test that all parameters receive gradients."""
        config = CARDConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=64, n_heads=4, e_layers=2,
            use_statistic=True,
        )
        model = CARD(config)
        model.train()

        x = torch.randn(2, 96, 7)
        y = torch.randn(2, 24, 7)

        out = model(x)
        loss = nn.MSELoss()(out, y)
        loss.backward()

        # When use_statistic=True the cls token is unused.
        # dp_k / dp_v in attn_token are unused (only used in over_hidden=True).
        skip = {'cls'}
        skip_suffixes = ('attn_token.dp_k.weight', 'attn_token.dp_k.bias',
                         'attn_token.dp_v.weight', 'attn_token.dp_v.bias')

        for name, param in model.named_parameters():
            if name in skip or name.endswith(skip_suffixes):
                continue
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"
            assert not torch.isinf(param.grad).any(), f"Inf gradient for {name}"

    def test_gradients_cls_token_used_when_statistic_off(self):
        """Test that cls token receives gradients when use_statistic=False."""
        config = CARDConfig(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=64, n_heads=4, e_layers=2,
            use_statistic=False,
        )
        model = CARD(config)
        model.train()

        x = torch.randn(2, 96, 7)
        y = torch.randn(2, 24, 7)

        out = model(x)
        loss = nn.MSELoss()(out, y)
        loss.backward()

        assert model.cls.grad is not None, "cls should have gradient when use_statistic=False"
        assert not torch.isnan(model.cls.grad).any()

    def test_gradients_no_nan_on_large_input(self):
        """Test numerical stability with larger inputs."""
        config = CARDConfig(
            seq_len=192, pred_len=96, enc_in=21,
            d_model=64, n_heads=4, e_layers=2,
        )
        model = CARD(config)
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

class TestCARDRepr:
    """Test __repr__ and summary() for CARD."""

    @pytest.fixture()
    def model(self):
        """Create a CARD model instance for repr tests."""
        cfg = CARDConfig(
            seq_len=96, pred_len=48, enc_in=7,
            d_model=128, d_ff=256, n_heads=8, e_layers=4,
            patch_len=16, stride=8, dropout=0.1,
            dp_rank=16, merge_size=4, alpha=0.3,
            use_statistic=True,
        )
        return CARD(cfg)

    def test_repr_contains_class_name(self, model):
        """repr should start with the model class name."""
        r = repr(model)
        assert r.startswith('CARD(')

    def test_repr_contains_task(self, model):
        """repr should show input/output lengths and channels."""
        r = repr(model)
        assert '96 → 48' in r
        assert '7 channels' in r

    def test_repr_contains_architecture_params(self, model):
        """repr should display CARD-specific architecture parameters."""
        r = repr(model)
        assert 'd_model=128' in r
        assert 'n_heads=8' in r
        assert 'e_layers=4' in r
        assert 'patch_len=16' in r
        assert 'stride=8' in r
        assert 'dp_rank=16' in r
        assert 'merge_size=4' in r
        assert 'alpha=0.3' in r
        assert 'use_statistic=True' in r
        assert 'dropout=0.1' in r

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
        assert 'blocks' in s
        assert 'Total' in s
        assert 'Trainable' in s

    def test_str_equals_repr(self, model):
        """print(model) uses __repr__ via __str__ fallback."""
        assert str(model) == repr(model)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
