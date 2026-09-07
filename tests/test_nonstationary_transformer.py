"""Unit tests for Non-stationary Transformer model."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.nonstationary_transformer import (
    NonstationaryTransformer,
    NonstationaryTransformerConfig,
    DSAttention,
    AttentionLayer,
    DataEmbedding,
    Projector,
    Encoder,
    EncoderLayer,
    Decoder,
    DecoderLayer,
)
from tests.test_utils import DataGenerator, ModelValidator


class _DummyNSTBackbone(nn.Module):
    """Simple custom backbone used for dependency-injection tests."""

    def __init__(self, d_model: int, c_out: int):
        super().__init__()
        self.proj = nn.Linear(d_model, c_out)

    def forward(self, enc_emb, dec_emb, tau, delta, **kwargs):
        del enc_emb, tau, delta
        return self.proj(dec_emb), []


# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------

class TestNonstationaryTransformerConfig:

    def test_default_values(self):
        cfg = NonstationaryTransformerConfig()
        assert cfg.seq_len == 96
        assert cfg.label_len == 48
        assert cfg.pred_len == 24
        assert cfg.enc_in == 7
        assert cfg.d_model == 512
        assert cfg.n_heads == 8
        assert cfg.e_layers == 2
        assert cfg.d_layers == 1
        assert cfg.p_hidden_dims == (256, 256)
        assert cfg.p_hidden_layers == 2

    def test_to_dict(self):
        cfg = NonstationaryTransformerConfig(seq_len=48, pred_len=12)
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert d["seq_len"] == 48
        assert d["pred_len"] == 12

    def test_from_dict(self):
        d = {"seq_len": 192, "pred_len": 96, "d_model": 256}
        cfg = NonstationaryTransformerConfig(**d)
        assert cfg.seq_len == 192
        assert cfg.d_model == 256


# -----------------------------------------------------------------------
# Embeddings
# -----------------------------------------------------------------------

class TestDataEmbedding:

    def test_output_shape(self):
        embed = DataEmbedding(c_in=7, d_model=64, freq="h", dropout=0.0)
        x = torch.randn(2, 96, 7)
        x_mark = torch.randn(2, 96, 4)
        out = embed(x, x_mark)
        assert out.shape == (2, 96, 64)

    def test_different_freq(self):
        embed = DataEmbedding(c_in=5, d_model=32, freq="t", dropout=0.0)
        x = torch.randn(2, 48, 5)
        x_mark = torch.randn(2, 48, 5)  # freq='t' → 5 time features
        out = embed(x, x_mark)
        assert out.shape == (2, 48, 32)


# -----------------------------------------------------------------------
# DSAttention
# -----------------------------------------------------------------------

class TestDSAttention:

    def test_output_shape_no_mask(self):
        attn = DSAttention(mask_flag=False, attention_dropout=0.0)
        B, L, S, H, D = 2, 96, 96, 8, 64
        q = torch.randn(B, L, H, D)
        k = torch.randn(B, S, H, D)
        v = torch.randn(B, S, H, D)
        tau = torch.ones(B, 1)
        delta = torch.zeros(B, S)
        out, _ = attn(q, k, v, tau=tau, delta=delta)
        assert out.shape == (B, L, H, D)

    def test_output_shape_with_mask(self):
        attn = DSAttention(mask_flag=True, attention_dropout=0.0)
        B, L, H, D = 2, 72, 4, 32
        q = torch.randn(B, L, H, D)
        k = torch.randn(B, L, H, D)
        v = torch.randn(B, L, H, D)
        tau = torch.rand(B, 1) + 0.5
        out, _ = attn(q, k, v, tau=tau, delta=None)
        assert out.shape == (B, L, H, D)

    def test_no_nan_inf(self):
        attn = DSAttention(mask_flag=False, attention_dropout=0.0)
        B, L, H, D = 2, 32, 4, 16
        q = torch.randn(B, L, H, D)
        k = torch.randn(B, L, H, D)
        v = torch.randn(B, L, H, D)
        tau = torch.ones(B, 1) * 2.0
        delta = torch.randn(B, L) * 0.1
        out, _ = attn(q, k, v, tau=tau, delta=delta)
        ModelValidator.validate_no_nan_inf(out, "DSAttention output")

    def test_tau_none_delta_none(self):
        attn = DSAttention(mask_flag=False, attention_dropout=0.0)
        B, L, H, D = 2, 32, 4, 16
        q = torch.randn(B, L, H, D)
        k = torch.randn(B, L, H, D)
        v = torch.randn(B, L, H, D)
        out, _ = attn(q, k, v, tau=None, delta=None)
        assert out.shape == (B, L, H, D)

    def test_causal_mask_with_delta(self):
        """Test combined causal mask + delta (edge case)."""
        attn = DSAttention(mask_flag=True, attention_dropout=0.0)
        B, L, H, D = 2, 16, 2, 8
        q = torch.randn(B, L, H, D)
        k = torch.randn(B, L, H, D)
        v = torch.randn(B, L, H, D)
        tau = torch.ones(B, 1)
        delta = torch.randn(B, L) * 0.1
        out, _ = attn(q, k, v, tau=tau, delta=delta)
        assert out.shape == (B, L, H, D)
        ModelValidator.validate_no_nan_inf(out, "causal+delta output")


class TestAttentionLayer:

    def test_output_shape(self):
        inner = DSAttention(mask_flag=False, attention_dropout=0.0)
        layer = AttentionLayer(inner, d_model=128, n_heads=4)
        B, L, S = 2, 96, 96
        q = torch.randn(B, L, 128)
        k = torch.randn(B, S, 128)
        v = torch.randn(B, S, 128)
        tau = torch.ones(B, 1)
        delta = torch.zeros(B, S)
        out, _ = layer(q, k, v, tau=tau, delta=delta)
        assert out.shape == (B, L, 128)


# -----------------------------------------------------------------------
# Projector
# -----------------------------------------------------------------------

class TestProjector:

    def test_tau_learner_shape(self):
        proj = Projector(enc_in=7, seq_len=96, hidden_dims=(64, 64),
                         hidden_layers=2, output_dim=1)
        x = torch.randn(4, 96, 7)
        stats = torch.randn(4, 1, 7)
        out = proj(x, stats)
        assert out.shape == (4, 1)

    def test_delta_learner_shape(self):
        proj = Projector(enc_in=7, seq_len=96, hidden_dims=(64, 64),
                         hidden_layers=2, output_dim=96)
        x = torch.randn(4, 96, 7)
        stats = torch.randn(4, 1, 7)
        out = proj(x, stats)
        assert out.shape == (4, 96)

    def test_no_nan_inf(self):
        proj = Projector(enc_in=5, seq_len=48, hidden_dims=(32,),
                         hidden_layers=1, output_dim=48)
        x = torch.randn(2, 48, 5)
        stats = torch.randn(2, 1, 5)
        out = proj(x, stats)
        ModelValidator.validate_no_nan_inf(out, "Projector output")


# -----------------------------------------------------------------------
# Encoder / Decoder
# -----------------------------------------------------------------------

class TestEncoder:

    def test_encoder_layer_shape(self):
        inner = DSAttention(mask_flag=False, attention_dropout=0.0)
        attn = AttentionLayer(inner, d_model=64, n_heads=4)
        layer = EncoderLayer(attn, d_model=64, d_ff=128, dropout=0.0)
        x = torch.randn(2, 96, 64)
        tau = torch.ones(2, 1)
        delta = torch.zeros(2, 96)
        out, _ = layer(x, tau=tau, delta=delta)
        assert out.shape == (2, 96, 64)

    def test_encoder_stack_shape(self):
        layers = []
        for _ in range(2):
            inner = DSAttention(mask_flag=False, attention_dropout=0.0)
            attn = AttentionLayer(inner, d_model=64, n_heads=4)
            layers.append(EncoderLayer(attn, d_model=64, d_ff=128, dropout=0.0))
        enc = Encoder(layers, norm_layer=nn.LayerNorm(64))
        x = torch.randn(2, 96, 64)
        tau = torch.ones(2, 1)
        delta = torch.zeros(2, 96)
        out, attns = enc(x, tau=tau, delta=delta)
        assert out.shape == (2, 96, 64)
        assert len(attns) == 2


class TestDecoder:

    def test_decoder_layer_shape(self):
        self_inner = DSAttention(mask_flag=True, attention_dropout=0.0)
        cross_inner = DSAttention(mask_flag=False, attention_dropout=0.0)
        self_attn = AttentionLayer(self_inner, d_model=64, n_heads=4)
        cross_attn = AttentionLayer(cross_inner, d_model=64, n_heads=4)
        layer = DecoderLayer(self_attn, cross_attn, d_model=64, d_ff=128, dropout=0.0)
        x = torch.randn(2, 72, 64)   # label_len + pred_len
        cross = torch.randn(2, 96, 64)
        tau = torch.ones(2, 1)
        delta = torch.zeros(2, 96)
        out = layer(x, cross, tau=tau, delta=delta)
        assert out.shape == (2, 72, 64)

    def test_decoder_stack_shape(self):
        layers = []
        for _ in range(1):
            si = DSAttention(mask_flag=True, attention_dropout=0.0)
            ci = DSAttention(mask_flag=False, attention_dropout=0.0)
            sa = AttentionLayer(si, d_model=64, n_heads=4)
            ca = AttentionLayer(ci, d_model=64, n_heads=4)
            layers.append(DecoderLayer(sa, ca, d_model=64, d_ff=128, dropout=0.0))
        dec = Decoder(layers, norm_layer=nn.LayerNorm(64),
                      projection=nn.Linear(64, 7))
        x = torch.randn(2, 72, 64)
        cross = torch.randn(2, 96, 64)
        tau = torch.ones(2, 1)
        delta = torch.zeros(2, 96)
        out = dec(x, cross, tau=tau, delta=delta)
        assert out.shape == (2, 72, 7)


# -----------------------------------------------------------------------
# Model initialization
# -----------------------------------------------------------------------

class TestNonstationaryTransformerInit:

    def test_from_config_object(self):
        cfg = NonstationaryTransformerConfig(d_model=64, n_heads=4,
                                             e_layers=1, d_layers=1, d_ff=128)
        model = NonstationaryTransformer(cfg)
        assert isinstance(model, NonstationaryTransformer)
        assert model.seq_len == 96
        assert model.pred_len == 24

    def test_from_dict(self):
        d = {"seq_len": 96, "label_len": 48, "pred_len": 24,
             "enc_in": 7, "dec_in": 7, "c_out": 7,
             "d_model": 64, "n_heads": 4, "e_layers": 1,
             "d_layers": 1, "d_ff": 128}
        model = NonstationaryTransformer(d)
        assert model.seq_len == 96

    def test_has_required_attributes(self):
        cfg = NonstationaryTransformerConfig(d_model=64, n_heads=4,
                                             e_layers=1, d_layers=1, d_ff=128)
        model = NonstationaryTransformer(cfg)
        assert hasattr(model, "enc_embedding")
        assert hasattr(model, "dec_embedding")
        assert hasattr(model, "encoder")
        assert hasattr(model, "decoder")
        assert hasattr(model, "tau_learner")
        assert hasattr(model, "delta_learner")

    def test_parameter_count_positive(self):
        cfg = NonstationaryTransformerConfig(d_model=64, n_heads=4,
                                             e_layers=1, d_layers=1, d_ff=128)
        model = NonstationaryTransformer(cfg)
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_custom_backbone_injection(self):
        cfg = NonstationaryTransformerConfig(
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        backbone = _DummyNSTBackbone(cfg.d_model, cfg.c_out)
        model = NonstationaryTransformer(cfg, backbone=backbone)
        assert model.backbone is backbone

    def test_validate_config_raises(self):
        """Passing a raw dict missing required keys should raise."""
        # Bypass NonstationaryTransformerConfig so defaults aren't filled
        incomplete = {"seq_len": 96, "label_len": 48}
        with pytest.raises((ValueError, TypeError)):
            # TypeError from config dataclass or ValueError from _validate_config
            model = NonstationaryTransformer.__new__(NonstationaryTransformer)
            nn.Module.__init__(model)
            model.config = incomplete
            model._validate_config()


# -----------------------------------------------------------------------
# Forward pass
# -----------------------------------------------------------------------

class TestNonstationaryTransformerForward:

    @pytest.fixture
    def model(self):
        cfg = NonstationaryTransformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            dropout=0.0, p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        return NonstationaryTransformer(cfg)

    def test_output_shape(self, model):
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert out.shape == (2, 24, 7)

    def test_no_nan_inf(self, model):
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        ModelValidator.validate_no_nan_inf(out, "forward output")

    @pytest.mark.parametrize("bs", [1, 2, 4, 8])
    def test_different_batch_sizes(self, model, bs):
        batch = DataGenerator.generate_dummy_data(
            batch_size=bs, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert out.shape == (bs, 24, 7)

    def test_output_attention_flag(self):
        cfg = NonstationaryTransformerConfig(
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            dropout=0.0, output_attention=True,
            p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        model = NonstationaryTransformer(cfg)
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        result = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert isinstance(result, tuple)
        assert result[0].shape == (2, 24, 7)

    def test_eval_mode_deterministic(self, model):
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        with torch.no_grad():
            o1 = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
            o2 = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert torch.allclose(o1, o2)

    def test_custom_backbone_forward_shape(self):
        cfg = NonstationaryTransformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            dropout=0.0, p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        model = NonstationaryTransformer(
            cfg,
            backbone=_DummyNSTBackbone(cfg.d_model, cfg.c_out),
        )
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert out.shape == (2, 24, 7)

    def test_custom_backbone_output_attention(self):
        cfg = NonstationaryTransformerConfig(
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            dropout=0.0, output_attention=True,
            p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        model = NonstationaryTransformer(
            cfg,
            backbone=_DummyNSTBackbone(cfg.d_model, cfg.c_out),
        )
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        result = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert isinstance(result, tuple)
        assert result[0].shape == (2, 24, 7)


# -----------------------------------------------------------------------
# Different configurations
# -----------------------------------------------------------------------

class TestNonstationaryTransformerConfigurations:

    @pytest.mark.parametrize("pred_len", [12, 24, 48, 96])
    def test_different_pred_lens(self, pred_len):
        cfg = NonstationaryTransformerConfig(
            seq_len=96, label_len=48, pred_len=pred_len,
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            dropout=0.0, p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        model = NonstationaryTransformer(cfg)
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=pred_len,
            n_features=7, n_time_features=4,
        )
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert out.shape == (2, pred_len, 7)

    @pytest.mark.parametrize("act", ["relu", "gelu"])
    def test_activation_types(self, act):
        cfg = NonstationaryTransformerConfig(
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            dropout=0.0, activation=act,
            p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        model = NonstationaryTransformer(cfg)
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert out.shape == (2, 24, 7)

    def test_deeper_model(self):
        cfg = NonstationaryTransformerConfig(
            d_model=64, n_heads=4, e_layers=3, d_layers=2, d_ff=128,
            dropout=0.0, p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        model = NonstationaryTransformer(cfg)
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert out.shape == (2, 24, 7)

    def test_different_channels(self):
        cfg = NonstationaryTransformerConfig(
            enc_in=3, dec_in=3, c_out=3,
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            dropout=0.0, p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        model = NonstationaryTransformer(cfg)
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=3, n_time_features=4,
        )
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert out.shape == (2, 24, 3)


# -----------------------------------------------------------------------
# Training step
# -----------------------------------------------------------------------

class TestNonstationaryTransformerTrainStep:

    @pytest.fixture
    def setup(self):
        cfg = NonstationaryTransformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            dropout=0.0, p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        model = NonstationaryTransformer(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    def test_train_step_returns_float(self, setup):
        model, opt, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        loss = model.train_step(batch, opt, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0

    def test_train_step_updates_params(self, setup):
        model, opt, loss_fn = setup
        initial = [p.clone() for p in model.parameters()]
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        model.train()
        model.train_step(batch, opt, loss_fn)
        changed = any(
            not torch.allclose(i, c)
            for i, c in zip(initial, model.parameters())
        )
        assert changed, "Parameters not updated"

    def test_loss_decreases_over_steps(self, setup):
        model, opt, loss_fn = setup
        model.train()
        batch = DataGenerator.generate_dummy_data(
            batch_size=4, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        losses = []
        for _ in range(5):
            losses.append(model.train_step(batch, opt, loss_fn))
        assert losses[-1] < losses[0], "Loss did not decrease"


# -----------------------------------------------------------------------
# Eval step
# -----------------------------------------------------------------------

class TestNonstationaryTransformerEvalStep:

    @pytest.fixture
    def setup(self):
        cfg = NonstationaryTransformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            dropout=0.0, p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        model = NonstationaryTransformer(cfg)
        loss_fn = nn.MSELoss()
        return model, loss_fn

    def test_eval_step_returns_loss_and_metrics(self, setup):
        model, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        model.eval()
        loss, metrics = model.eval_step(batch, loss_fn)
        assert isinstance(loss, float)
        assert "mse" in metrics
        assert "mae" in metrics

    def test_eval_no_gradients(self, setup):
        model, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, label_len=48, pred_len=24,
            n_features=7, n_time_features=4,
        )
        model.eval()
        model.eval_step(batch, loss_fn)
        for p in model.parameters():
            assert p.grad is None


# -----------------------------------------------------------------------
# Numerical stability
# -----------------------------------------------------------------------

class TestNumericalStability:

    @pytest.fixture
    def model(self):
        cfg = NonstationaryTransformerConfig(
            d_model=64, n_heads=4, e_layers=1, d_layers=1, d_ff=128,
            dropout=0.0, p_hidden_dims=(32, 32), p_hidden_layers=2,
        )
        return NonstationaryTransformer(cfg)

    def test_constant_input(self, model):
        """Constant input → zero var → model should still work."""
        model.eval()
        x = torch.ones(2, 96, 7)
        x_mark = torch.randn(2, 96, 4)
        y_full = torch.ones(2, 72, 7)
        y_mark = torch.randn(2, 72, 4)
        out = model(x, x_mark, y_full, y_mark)
        ModelValidator.validate_no_nan_inf(out, "constant input")

    def test_large_values(self, model):
        model.eval()
        x = torch.randn(2, 96, 7) * 1000
        x_mark = torch.randn(2, 96, 4)
        y_full = torch.randn(2, 72, 7) * 1000
        y_mark = torch.randn(2, 72, 4)
        out = model(x, x_mark, y_full, y_mark)
        ModelValidator.validate_no_nan_inf(out, "large values")

    def test_small_values(self, model):
        model.eval()
        x = torch.randn(2, 96, 7) * 1e-6
        x_mark = torch.randn(2, 96, 4)
        y_full = torch.randn(2, 72, 7) * 1e-6
        y_mark = torch.randn(2, 72, 4)
        out = model(x, x_mark, y_full, y_mark)
        ModelValidator.validate_no_nan_inf(out, "small values")


# -----------------------------------------------------------------------
# Repr / Summary
# -----------------------------------------------------------------------

class TestNonstationaryTransformerRepr:

    @pytest.fixture
    def model(self):
        cfg = NonstationaryTransformerConfig(
            seq_len=96, label_len=48, pred_len=24,
            enc_in=7, dec_in=7, c_out=7,
            d_model=512, n_heads=8, e_layers=2, d_layers=1, d_ff=2048,
            dropout=0.1, p_hidden_dims=(256, 256), p_hidden_layers=2,
        )
        return NonstationaryTransformer(cfg)

    def test_repr_class_name(self, model):
        assert repr(model).startswith("NonstationaryTransformer(")

    def test_repr_task(self, model):
        r = repr(model)
        assert "96 → 24" in r
        assert "7 channels" in r

    def test_repr_architecture(self, model):
        r = repr(model)
        assert "d_model=512" in r
        assert "n_heads=8" in r
        assert "e_layers=2" in r
        assert "d_layers=1" in r

    def test_repr_parameters(self, model):
        r = repr(model)
        assert "Parameters:" in r
        assert "trainable" in r

    def test_summary(self, model):
        s = model.summary()
        assert "Module" in s
        assert "Total" in s
        assert "Trainable" in s

    def test_str_equals_repr(self, model):
        assert str(model) == repr(model)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
