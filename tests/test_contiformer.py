"""Unit tests for the ContiFormer base code.

The published ContiFormer is not registered (``contiformer`` resolves to
``contiformer_fast``), but its code is the base ``contiformer_fast`` builds on,
so its components keep their tests.
"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.contiformer import (
    ContiFormer,
    ContiFormerConfig,
    ConcatLinear,
    ConcatSquashLinear,
    TimeVariableODE,
    build_fc_odefunc,
    ODELinear,
    InterpLinear,
    MultiHeadAttention,
    ScaledDotProductAttention,
    PositionwiseFeedForward,
    Encoder,
    EncoderLayer,
)
from tests.test_utils import ModelValidator


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestContiFormerConfig:
    """Test ContiFormerConfig."""

    def test_config_creation(self):
        """Test creating config with default values."""
        config = ContiFormerConfig()
        assert config.seq_len == 96
        assert config.pred_len == 96
        assert config.enc_in == 7
        assert config.c_out == 7
        assert config.d_model == 64
        assert config.d_inner == 256
        assert config.n_layers == 4
        assert config.n_head == 4
        assert config.d_k == 16  # 64 // 4
        assert config.d_v == 16
        assert config.dropout == 0.1
        assert config.actfn_ode == "softplus"
        assert config.layer_type_ode == "concat"
        assert config.zero_init_ode is True
        assert config.atol_ode == pytest.approx(1e-2)
        assert config.rtol_ode == pytest.approx(1e-2)
        assert config.method_ode == "rk4"
        assert config.linear_type_ode == "inside"
        assert config.regularize is False
        assert config.approximate_method == "last"
        assert config.nlinspace == 1
        assert config.add_pe is False
        assert config.normalize_before is True

    def test_config_custom_values(self):
        """Test creating config with custom values."""
        config = ContiFormerConfig(
            seq_len=48, pred_len=24, enc_in=3, c_out=1,
            d_model=32, d_inner=128, n_layers=2, n_head=2,
            dropout=0.2, method_ode="euler",
            approximate_method="bilinear",
        )
        assert config.seq_len == 48
        assert config.pred_len == 24
        assert config.enc_in == 3
        assert config.c_out == 1
        assert config.d_model == 32
        assert config.d_inner == 128
        assert config.n_layers == 2
        assert config.n_head == 2
        assert config.d_k == 16  # 32 // 2
        assert config.method_ode == "euler"
        assert config.approximate_method == "bilinear"

    def test_config_c_out_defaults_to_enc_in(self):
        """Test that c_out defaults to enc_in when not specified."""
        config = ContiFormerConfig(enc_in=5)
        assert config.c_out == 5

    def test_config_d_k_d_v_auto(self):
        """Test d_k and d_v auto-computed from d_model and n_head."""
        config = ContiFormerConfig(d_model=64, n_head=8)
        assert config.d_k == 8
        assert config.d_v == 8

    def test_config_as_dict(self):
        """Test converting config to dict."""
        config = ContiFormerConfig(seq_len=48, pred_len=12, enc_in=3)
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert config_dict['seq_len'] == 48
        assert config_dict['pred_len'] == 12
        assert config_dict['enc_in'] == 3
        assert config_dict['d_model'] == 64
        assert config_dict['method_ode'] == 'rk4'

    def test_config_round_trip(self):
        """Test that to_dict preserves all ContiFormer-specific fields."""
        config = ContiFormerConfig(
            seq_len=48, pred_len=24, enc_in=3, c_out=1,
            d_model=32, d_inner=128, n_layers=2, n_head=2,
            dropout=0.2, actfn_ode="tanh", layer_type_ode="concatsquash",
            zero_init_ode=False, atol_ode=1e-3, rtol_ode=1e-3,
            method_ode="euler", linear_type_ode="before",
            regularize=True, approximate_method="gauss",
            nlinspace=3, add_pe=True, normalize_before=False,
        )
        d = config.to_dict()
        for key in ['seq_len', 'pred_len', 'enc_in', 'c_out', 'd_model',
                     'd_inner', 'n_layers', 'n_head', 'd_k', 'd_v',
                     'dropout', 'actfn_ode', 'layer_type_ode',
                     'zero_init_ode', 'atol_ode', 'rtol_ode', 'method_ode',
                     'linear_type_ode', 'regularize', 'approximate_method',
                     'nlinspace', 'add_pe', 'normalize_before']:
            assert key in d, f"Missing key '{key}' in to_dict()"


# ---------------------------------------------------------------------------
# ODE components
# ---------------------------------------------------------------------------

class TestConcatLinear:
    """Test ConcatLinear time-dependent layer."""

    def test_output_shape(self):
        """Test output shape is correct."""
        layer = ConcatLinear(16, 32)
        x = torch.randn(4, 16)
        t = torch.tensor([0.5])
        out = layer(t, x)
        assert out.shape == (4, 32)

    def test_time_changes_output(self):
        """Test different times produce different outputs after init."""
        layer = ConcatLinear(16, 16)
        # Zero-init bias means same output initially; set non-zero
        layer._hyper_bias.weight.data.fill_(0.1)
        x = torch.randn(2, 16)
        out1 = layer(torch.tensor([0.0]), x)
        out2 = layer(torch.tensor([1.0]), x)
        assert not torch.allclose(out1, out2, atol=1e-5)


class TestConcatSquashLinear:
    """Test ConcatSquashLinear time-dependent layer."""

    def test_output_shape(self):
        """Test output shape is correct."""
        layer = ConcatSquashLinear(16, 32)
        x = torch.randn(4, 16)
        t = torch.tensor([0.5])
        out = layer(t, x)
        assert out.shape == (4, 32)

    def test_time_changes_output(self):
        """Test different times produce different outputs."""
        layer = ConcatSquashLinear(16, 16)
        x = torch.randn(2, 16)
        out1 = layer(torch.tensor([0.0]), x)
        out2 = layer(torch.tensor([1.0]), x)
        assert not torch.allclose(out1, out2, atol=1e-5)


class TestBuildFcOdefunc:
    """Test build_fc_odefunc factory."""

    def test_default_build(self):
        """Test building an ODE func with defaults."""
        func = build_fc_odefunc(16, out_dim=16, actfn="softplus",
                                layer_type="concat", zero_init=True)
        assert isinstance(func, nn.Module)

    def test_with_hidden_dims(self):
        """Test building with hidden layers."""
        func = build_fc_odefunc(16, out_dim=16, actfn="tanh",
                                layer_type="concat", zero_init=False,
                                hidden_dims=[32])
        assert isinstance(func, nn.Module)

    def test_concatsquash_type(self):
        """Test building with concatsquash layer type."""
        func = build_fc_odefunc(16, out_dim=16, actfn="relu",
                                layer_type="concatsquash", zero_init=True)
        assert isinstance(func, nn.Module)

    def test_forward_through_odefunc(self):
        """Test that the built function can be called."""
        func = build_fc_odefunc(16, out_dim=16, actfn="softplus",
                                layer_type="concat", zero_init=True)
        t = torch.tensor(0.5)
        x = torch.randn(4, 16)
        out = func(t, x)
        assert out.shape == (4, 16)


class TestTimeVariableODE:
    """Test TimeVariableODE integrator."""

    @staticmethod
    def _make_ode(dim=16, method="euler"):
        """Create a TimeVariableODE for testing."""
        func = build_fc_odefunc(
            dim, out_dim=dim, actfn="softplus",
            layer_type="concat", zero_init=True,
        )
        return TimeVariableODE(func, atol=1e-2, rtol=1e-2, method=method)

    def test_integrate_shape(self):
        """Test output shape from integrate."""
        ode = self._make_ode(dim=16)
        N = 8
        t0 = torch.zeros(N)
        t1 = torch.ones(N)
        x0 = torch.randn(N, 16)
        y = ode.integrate(t0, t1, x0, nlinspace=1)
        # nlinspace=1 → linspace of 2 points (start + end)
        assert y.shape == (2, N, 16)  # [K, N, dim]

    def test_integrate_nlinspace(self):
        """Test output with multiple quadrature points."""
        ode = self._make_ode(dim=16)
        N = 4
        t0 = torch.zeros(N)
        t1 = torch.ones(N)
        x0 = torch.randn(N, 16)
        y = ode.integrate(t0, t1, x0, nlinspace=3)
        # nlinspace=3 → linspace of 4 points (start + 2 mid + end)
        assert y.shape[0] == 4  # K = nlinspace + 1

    def test_methods(self):
        """Test different ODE solver methods."""
        for method in ["euler", "rk4", "midpoint"]:
            ode = self._make_ode(dim=8, method=method)
            t0 = torch.zeros(4)
            t1 = torch.ones(4)
            x0 = torch.randn(4, 8)
            y = ode.integrate(t0, t1, x0, nlinspace=1)
            assert y.shape == (2, 4, 8)  # K = nlinspace + 1 = 2
            assert not torch.isnan(y).any()

    def test_gradient_checkpointing_matches_plain_backward(self):
        """Checkpointed solver steps must give the same output and gradients."""
        results = []
        for ckpt in (False, True):
            torch.manual_seed(0)
            # zero_init=False so every ODE layer receives a non-zero gradient
            func = build_fc_odefunc(
                8, out_dim=8, actfn="softplus",
                layer_type="concat", zero_init=False,
            )
            ode = TimeVariableODE(
                func, atol=0.1, rtol=0.1, method="rk4",
                gradient_checkpointing=ckpt,
            ).train()
            x0 = torch.randn(4, 8, requires_grad=True)
            y = ode.integrate(torch.zeros(4), torch.ones(4), x0, nlinspace=1)
            y.pow(2).sum().backward()
            grads = [p.grad.clone() for p in ode.parameters()] + [x0.grad.clone()]
            results.append((y.detach(), grads))
        (y_plain, g_plain), (y_ckpt, g_ckpt) = results
        assert torch.allclose(y_plain, y_ckpt, atol=1e-6)
        for a, b in zip(g_plain, g_ckpt):
            assert torch.allclose(a, b, atol=1e-6)

    def test_gradient_checkpointing_config_flag(self):
        """The config flag reaches every ODE solver of the model."""
        model = ContiFormer(dict(
            seq_len=8, pred_len=4, enc_in=2, d_model=16, n_layers=1, n_head=2,
            use_gradient_checkpointing=True,
        ))
        odes = [m for m in model.modules() if isinstance(m, TimeVariableODE)]
        assert odes and all(o.gradient_checkpointing for o in odes)


# ---------------------------------------------------------------------------
# Attention components
# ---------------------------------------------------------------------------

class TestPositionwiseFeedForward:
    """Test PositionwiseFeedForward module."""

    def test_output_shape(self):
        """Test output shape matches input shape."""
        ffn = PositionwiseFeedForward(d_in=32, d_hid=64, dropout=0.0)
        x = torch.randn(2, 8, 32)
        out = ffn(x)
        assert out.shape == (2, 8, 32)

    def test_pre_norm(self):
        """Test pre-norm mode."""
        ffn = PositionwiseFeedForward(d_in=32, d_hid=64, normalize_before=True)
        x = torch.randn(2, 8, 32)
        out = ffn(x)
        assert out.shape == x.shape

    def test_post_norm(self):
        """Test post-norm mode."""
        ffn = PositionwiseFeedForward(d_in=32, d_hid=64, normalize_before=False)
        x = torch.randn(2, 8, 32)
        out = ffn(x)
        assert out.shape == x.shape

    def test_no_nan_inf(self):
        """Test produces valid outputs."""
        ffn = PositionwiseFeedForward(d_in=32, d_hid=64, dropout=0.0)
        x = torch.randn(4, 10, 32)
        out = ffn(x)
        ModelValidator.validate_no_nan_inf(out, "FFN output")


class TestScaledDotProductAttention:
    """Test ScaledDotProductAttention."""

    def test_output_shape(self):
        """Test output shape."""
        attn = ScaledDotProductAttention(temperature=4.0, attn_dropout=0.0)
        B, n_head, T, K, d_k = 2, 2, 4, 1, 8
        q = torch.randn(B, n_head, T, T, K, d_k)
        k = torch.randn(B, n_head, T, T, K, d_k)
        v = torch.randn(B, n_head, T, T, K, d_k)
        out, attn_w = attn(q, k, v)
        assert out.shape == (B, n_head, T, d_k)
        assert attn_w.shape == (B, n_head, T, T)

    def test_no_nan_inf(self):
        """Test valid outputs."""
        attn = ScaledDotProductAttention(temperature=4.0, attn_dropout=0.0)
        B, n_head, T, K, d_k = 2, 2, 4, 1, 8
        q = torch.randn(B, n_head, T, T, K, d_k)
        k = torch.randn(B, n_head, T, T, K, d_k)
        v = torch.randn(B, n_head, T, T, K, d_k)
        out, _ = attn(q, k, v)
        ModelValidator.validate_no_nan_inf(out, "SDPA output")

    def test_with_mask(self):
        """Test attention with mask."""
        attn = ScaledDotProductAttention(temperature=4.0, attn_dropout=0.0)
        B, n_head, T, K, d_k = 2, 2, 4, 1, 8
        q = torch.randn(B, n_head, T, T, K, d_k)
        k = torch.randn(B, n_head, T, T, K, d_k)
        v = torch.randn(B, n_head, T, T, K, d_k)
        mask = torch.zeros(B, 1, T, T, dtype=torch.bool)
        out, _ = attn(q, k, v, mask=mask)
        assert out.shape == (B, n_head, T, d_k)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class TestEncoderLayer:
    """Test EncoderLayer."""

    @staticmethod
    def _make_args():
        """Create ODE args dict."""
        from s_transformers_lib.models.contiformer.model import _AttrDict
        return _AttrDict(
            actfn="softplus", layer_type="concat", zero_init=True,
            atol=1e-2, rtol=1e-2, method="euler",
            linear_type="inside", regularize=False,
            approximate_method="last", nlinspace=1, itol=1e-2,
        )

    def test_output_shape(self):
        """Test encoder layer output shape."""
        args = self._make_args()
        layer = EncoderLayer(
            d_model=16, d_inner=32, n_head=2, d_k=8, d_v=8,
            dropout=0.0, normalize_before=True, args_ode=args,
        )
        B, T = 2, 4
        x = torch.randn(B, T, 16)
        t = torch.linspace(0, 1, T).unsqueeze(0).expand(B, -1)
        out, attn = layer(x, t)
        assert out.shape == (B, T, 16)
        assert attn.shape[0] == B

    def test_no_nan_inf(self):
        """Test produces valid outputs."""
        args = self._make_args()
        layer = EncoderLayer(
            d_model=16, d_inner=32, n_head=2, d_k=8, d_v=8,
            dropout=0.0, args_ode=args,
        )
        B, T = 2, 4
        x = torch.randn(B, T, 16)
        t = torch.linspace(0, 1, T).unsqueeze(0).expand(B, -1)
        out, _ = layer(x, t)
        ModelValidator.validate_no_nan_inf(out, "EncoderLayer output")


class TestEncoder:
    """Test full Encoder."""

    @staticmethod
    def _make_args():
        """Create ODE args dict."""
        from s_transformers_lib.models.contiformer.model import _AttrDict
        return _AttrDict(
            actfn="softplus", layer_type="concat", zero_init=True,
            atol=1e-2, rtol=1e-2, method="euler",
            linear_type="inside", regularize=False,
            approximate_method="last", nlinspace=1, itol=1e-2,
        )

    def test_output_shape(self):
        """Test encoder output shape."""
        args = self._make_args()
        enc = Encoder(
            d_model=16, d_inner=32, n_layers=2, n_head=2,
            d_k=8, d_v=8, dropout=0.0, args_ode=args,
        )
        B, T = 2, 4
        x = torch.randn(B, T, 16)
        t = torch.linspace(0, 1, T).unsqueeze(0).expand(B, -1)
        out, attns = enc(x, t)
        assert out.shape == (B, T, 16)
        assert len(attns) == 2

    def test_single_layer(self):
        """Test encoder with single layer."""
        args = self._make_args()
        enc = Encoder(
            d_model=16, d_inner=32, n_layers=1, n_head=2,
            d_k=8, d_v=8, dropout=0.0, args_ode=args,
        )
        B, T = 2, 4
        x = torch.randn(B, T, 16)
        t = torch.linspace(0, 1, T).unsqueeze(0).expand(B, -1)
        out, attns = enc(x, t)
        assert out.shape == (B, T, 16)
        assert len(attns) == 1


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

class TestContiFormerInitialization:
    """Test ContiFormer model initialization."""

    def test_model_creation_with_dict(self):
        """Test creating model with dict config."""
        config = {
            'seq_len': 8, 'pred_len': 4, 'enc_in': 3,
            'd_model': 16, 'd_inner': 32, 'n_layers': 1,
            'n_head': 2, 'method_ode': 'euler',
        }
        model = ContiFormer(config)
        assert isinstance(model, ContiFormer)
        assert model.seq_len == 8
        assert model.pred_len == 4

    def test_model_creation_with_config_object(self):
        """Test creating model with ContiFormerConfig object."""
        config = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, n_layers=1, n_head=2,
            method_ode='euler',
        )
        model = ContiFormer(config)
        assert isinstance(model, ContiFormer)
        assert model.seq_len == 8

    def test_model_has_required_attributes(self):
        """Test model has all required attributes."""
        config = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, n_layers=1, n_head=2,
        )
        model = ContiFormer(config)
        assert hasattr(model, 'input_proj')
        assert hasattr(model, 'encoder')
        assert hasattr(model, 'output_proj')
        assert hasattr(model, 'config_obj')

    def test_parameter_count(self):
        """Test model has trainable parameters."""
        config = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, n_layers=1, n_head=2,
        )
        model = ContiFormer(config)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert total > 0
        assert total == trainable

    def test_missing_required_config_key(self):
        """Test that _validate_config raises ValueError for missing keys."""
        from s_transformers_lib.interfaces.base_model import BaseTransformerModel
        with pytest.raises(ValueError, match="Missing required parameter"):
            BaseTransformerModel.__init__(
                ContiFormer.__new__(ContiFormer),
                {'pred_len': 4, 'enc_in': 3},
            )

    def test_invalid_d_model_n_head_combination(self):
        """Test that mismatched d_model and n_head*d_k raises ValueError."""
        with pytest.raises(ValueError, match="d_model"):
            ContiFormerConfig(d_model=65, n_head=4, d_k=16)
            model = ContiFormer(ContiFormerConfig(d_model=64, n_head=4, d_k=15))

    def test_n_layers_changes_param_count(self):
        """Test that increasing n_layers increases parameter count."""
        cfg1 = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, n_layers=1, n_head=2, method_ode='euler',
        )
        cfg2 = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, n_layers=3, n_head=2, method_ode='euler',
        )
        p1 = sum(p.numel() for p in ContiFormer(cfg1).parameters())
        p2 = sum(p.numel() for p in ContiFormer(cfg2).parameters())
        assert p2 > p1


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------

class TestContiFormerForward:
    """Test forward pass."""

    @pytest.fixture
    def model(self):
        """Create a small model for testing."""
        config = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, d_inner=32, n_layers=1, n_head=2,
            dropout=0.0, method_ode='euler',
        )
        return ContiFormer(config)

    def test_forward_output_shape(self, model):
        """Test forward pass produces correct output shape."""
        x = torch.randn(2, 8, 3)
        model.eval()
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 4, 3)

    def test_forward_no_nan_inf(self, model):
        """Test forward pass produces valid outputs."""
        x = torch.randn(2, 8, 3)
        model.eval()
        with torch.no_grad():
            output = model(x)
        ModelValidator.validate_no_nan_inf(output, "forward output")

    def test_forward_different_batch_sizes(self, model):
        """Test forward pass with different batch sizes."""
        model.eval()
        for batch_size in [1, 2, 4]:
            x = torch.randn(batch_size, 8, 3)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (batch_size, 4, 3)

    def test_forward_with_timestamps(self, model):
        """Test forward pass with explicit timestamps."""
        x = torch.randn(2, 8, 3)
        t = torch.linspace(0, 1, 8).unsqueeze(0).expand(2, -1)
        model.eval()
        with torch.no_grad():
            output = model(x, t=t)
        assert output.shape == (2, 4, 3)

    def test_forward_without_timestamps(self, model):
        """Test forward pass creates default timestamps."""
        x = torch.randn(2, 8, 3)
        model.eval()
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 4, 3)

    def test_forward_different_configurations(self):
        """Test forward with various seq_len / pred_len / enc_in."""
        configs = [
            {'seq_len': 4, 'pred_len': 2, 'enc_in': 1,
             'd_model': 8, 'd_inner': 16, 'n_layers': 1, 'n_head': 2,
             'method_ode': 'euler'},
            {'seq_len': 8, 'pred_len': 4, 'enc_in': 3,
             'd_model': 16, 'd_inner': 32, 'n_layers': 1, 'n_head': 2,
             'method_ode': 'euler'},
            {'seq_len': 12, 'pred_len': 6, 'enc_in': 5,
             'd_model': 20, 'd_inner': 40, 'n_layers': 1, 'n_head': 2,
             'd_k': 10, 'd_v': 10, 'method_ode': 'euler'},
        ]
        for cfg in configs:
            model = ContiFormer(cfg)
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
        x = torch.randn(2, 8, 3)
        with torch.no_grad():
            output = model.forecast(x)
        assert output.shape == (2, 4, 3)
        ModelValidator.validate_no_nan_inf(output, "forecast output")

    def test_c_out_different_from_enc_in(self):
        """Test model with c_out different from enc_in."""
        config = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=5, c_out=2,
            d_model=16, d_inner=32, n_layers=1, n_head=2,
            method_ode='euler',
        )
        model = ContiFormer(config)
        model.eval()
        x = torch.randn(2, 8, 5)
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 4, 2)

    def test_different_ode_methods(self):
        """Test model with different ODE solver methods."""
        for method in ["euler", "rk4", "midpoint"]:
            config = ContiFormerConfig(
                seq_len=8, pred_len=4, enc_in=3,
                d_model=16, d_inner=32, n_layers=1, n_head=2,
                method_ode=method,
            )
            model = ContiFormer(config)
            model.eval()
            x = torch.randn(2, 8, 3)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (2, 4, 3)
            ModelValidator.validate_no_nan_inf(output, f"forward {method}")


# ---------------------------------------------------------------------------
# Train step
# ---------------------------------------------------------------------------

class TestContiFormerTrainStep:
    """Test training step."""

    @pytest.fixture
    def setup(self):
        """Setup for training tests."""
        config = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, d_inner=32, n_layers=1, n_head=2,
            dropout=0.0, method_ode='euler',
        )
        model = ContiFormer(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    @staticmethod
    def _make_batch(batch_size=2, seq_len=8, pred_len=4, n_features=3):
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
        for _ in range(30):
            loss = model.train_step(batch, optimizer, loss_fn)
            losses.append(loss)
        assert losses[-1] < losses[0], (
            f"Loss did not decrease: first={losses[0]:.4f}, last={losses[-1]:.4f}"
        )

    def test_train_step_with_timestamps(self, setup):
        """Test train step with explicit timestamps."""
        model, optimizer, loss_fn = setup
        batch = self._make_batch()
        batch['t'] = torch.linspace(0, 1, 8).unsqueeze(0).expand(2, -1)
        loss = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0


# ---------------------------------------------------------------------------
# Eval step
# ---------------------------------------------------------------------------

class TestContiFormerEvalStep:
    """Test evaluation step."""

    @pytest.fixture
    def setup(self):
        """Setup for eval tests."""
        config = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, d_inner=32, n_layers=1, n_head=2,
            dropout=0.0, method_ode='euler',
        )
        model = ContiFormer(config)
        loss_fn = nn.MSELoss()
        return model, loss_fn

    @staticmethod
    def _make_batch(batch_size=2, seq_len=8, pred_len=4, n_features=3):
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
        config = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, d_inner=32, n_layers=1, n_head=2,
            dropout=0.0, method_ode='euler',
        )
        model = ContiFormer(config)
        model.eval()
        x = torch.randn(2, 8, 3)
        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)
        assert torch.allclose(out1, out2), "Model is not deterministic in eval mode"

    def test_get_config(self):
        """Test get_config returns valid dictionary."""
        config = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, n_layers=1, n_head=2,
        )
        model = ContiFormer(config)
        cfg = model.get_config()
        assert isinstance(cfg, dict)
        assert cfg['seq_len'] == 8
        assert cfg['pred_len'] == 4
        assert cfg['enc_in'] == 3
        assert cfg['d_model'] == 16

    def test_not_exposed_at_top_level(self):
        """The published ContiFormer is not exported; its name resolves to ContiFormer-fast."""
        import s_transformers_lib.models as models
        from s_transformers_lib.models.contiformer_fast import ContiFormerFast

        assert not hasattr(models, "ContiFormer")
        assert models.get_model_class("contiformer") is ContiFormerFast


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------

class TestGradientFlow:
    """Test gradient flow through the model."""

    def test_gradients_exist_after_backward(self):
        """Test that parameters receive gradients."""
        config = ContiFormerConfig(
            seq_len=8, pred_len=4, enc_in=3,
            d_model=16, d_inner=32, n_layers=1, n_head=2,
            dropout=0.0, method_ode='euler',
        )
        model = ContiFormer(config)
        model.train()

        x = torch.randn(2, 8, 3)
        y = torch.randn(2, 4, 3)

        out = model(x)
        loss = nn.MSELoss()(out, y)
        loss.backward()

        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                has_grad = True
                assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"
                assert not torch.isinf(param.grad).any(), f"Inf gradient for {name}"

        assert has_grad, "No parameter received gradients"

    def test_gradients_no_nan_on_larger_input(self):
        """Test numerical stability with slightly larger inputs."""
        config = ContiFormerConfig(
            seq_len=12, pred_len=6, enc_in=5,
            d_model=20, d_inner=40, n_layers=1, n_head=2,
            d_k=10, d_v=10, dropout=0.0, method_ode='euler',
        )
        model = ContiFormer(config)
        model.train()

        x = torch.randn(3, 12, 5)
        y = torch.randn(3, 6, 5)

        out = model(x)
        loss = nn.MSELoss()(out, y)
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None:
                assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"


# ---------------------------------------------------------------------------
# Repr / Summary
# ---------------------------------------------------------------------------

class TestContiFormerRepr:
    """Test __repr__ and summary() for ContiFormer."""

    @pytest.fixture()
    def model(self):
        """Create a ContiFormer model for repr tests."""
        cfg = ContiFormerConfig(
            seq_len=96, pred_len=48, enc_in=7,
            d_model=64, d_inner=256, n_layers=4, n_head=4,
            dropout=0.1, method_ode='rk4',
            linear_type_ode='inside',
            approximate_method='last',
        )
        return ContiFormer(cfg)

    def test_repr_contains_class_name(self, model):
        """repr should start with the model class name."""
        r = repr(model)
        assert r.startswith('ContiFormer(')

    def test_repr_contains_task(self, model):
        """repr should show input/output lengths and channels."""
        r = repr(model)
        assert '96 → 48' in r
        assert '7 channels' in r

    def test_repr_contains_architecture_params(self, model):
        """repr should display ContiFormer-specific architecture parameters."""
        r = repr(model)
        assert 'd_model=64' in r
        assert 'n_layers=4' in r
        assert 'n_head=4' in r
        assert "method_ode='rk4'" in r or 'method_ode=rk4' in r
        assert 'dropout=0.1' in r

    def test_repr_contains_parameter_count(self, model):
        """repr should include total and trainable parameter counts."""
        r = repr(model)
        assert 'Parameters:' in r
        assert 'trainable' in r

    def test_repr_no_base_config_noise(self, model):
        """BaseConfig defaults should not appear."""
        r = repr(model)
        assert 'num_attention_heads' not in r
        assert 'intermediate_size' not in r

    def test_summary_contains_module_breakdown(self, model):
        """summary() should contain per-module parameter breakdown."""
        s = model.summary()
        assert 'Module' in s
        assert 'encoder' in s
        assert 'Total' in s
        assert 'Trainable' in s

    def test_str_equals_repr(self, model):
        """print(model) uses __repr__ via __str__ fallback."""
        assert str(model) == repr(model)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
