"""
Comprehensive test suite for the Temporal Fusion Transformer (TFT) model.

Tests cover configuration validation, sub-modules (GRN, GLU, GateAddNorm),
attention, variable selection, static encoder, the full model forward /
train / eval, numerical stability, and architecture variations.
"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.tft.config import TFTConfig
from s_transformers_lib.models.tft.model import TemporalFusionTransformer as TFT
from s_transformers_lib.models.tft.embed import GatedLinearUnit, GateAddNorm, GatedResidualNetwork
from s_transformers_lib.models.tft.attention import InterpretableMultiHeadAttention
from s_transformers_lib.models.tft.encoder import VariableSelectionNetwork, StaticCovariateEncoder


# =====================================================================
#  Helpers
# =====================================================================

B = 2
SEQ_LEN = 16
LABEL_LEN = 8
PRED_LEN = 8
ENC_IN = 4
D_MARK = 3
D_MODEL = 16
N_HEADS = 2


def _cfg(**overrides) -> TFTConfig:
    defaults = dict(
        seq_len=SEQ_LEN,
        label_len=LABEL_LEN,
        pred_len=PRED_LEN,
        enc_in=ENC_IN,
        dec_in=ENC_IN,
        c_out=ENC_IN,
        d_mark=D_MARK,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        e_layers=1,
        n_static=0,
        dropout=0.0,
    )
    defaults.update(overrides)
    return TFTConfig(**defaults)


def _batch(config: TFTConfig, device: str = "cpu"):
    """Return a standard enc-dec batch dict."""
    c = config
    x = torch.randn(B, c.seq_len, c.enc_in, device=device)
    x_mark = torch.randn(B, c.seq_len, c.d_mark, device=device)
    y = torch.randn(B, c.pred_len, c.c_out, device=device)
    # y_full uses enc_in channels (same as x), not c_out
    y_full = torch.cat(
        [x[:, -c.label_len:, :],
         torch.randn(B, c.pred_len, c.enc_in, device=device)],
        dim=1,
    )
    y_mark = torch.randn(B, c.label_len + c.pred_len, c.d_mark, device=device)
    return {
        "x": x,
        "x_mark": x_mark,
        "y": y,
        "y_full": y_full,
        "y_mark": y_mark,
    }


def _forward(model, batch):
    """Run a forward pass from a batch dict."""
    c = model.config
    x = batch["x"]
    x_mark = batch["x_mark"]
    y_mark = batch["y_mark"]
    y_full = batch["y_full"]
    b = x.shape[0]
    dec_inp = torch.zeros(b, c.pred_len, y_full.size(-1), device=x.device)
    dec_inp = torch.cat([y_full[:, :c.label_len, :], dec_inp], dim=1)
    return model(x, x_mark, dec_inp, y_mark)


# =====================================================================
#  Config
# =====================================================================


class TestTFTConfig:

    def test_default_config(self):
        cfg = TFTConfig()
        assert cfg.seq_len == 96
        assert cfg.d_model == 64
        assert cfg.n_heads == 4

    def test_custom_config(self):
        cfg = TFTConfig(seq_len=32, d_model=32, n_heads=4)
        assert cfg.seq_len == 32

    def test_validate_passes(self):
        cfg = _cfg()
        assert cfg.validate() is cfg

    def test_validate_seq_len(self):
        with pytest.raises(AssertionError):
            _cfg(seq_len=0).validate()

    def test_validate_pred_len(self):
        with pytest.raises(AssertionError):
            _cfg(pred_len=0).validate()

    def test_validate_enc_in(self):
        with pytest.raises(AssertionError):
            _cfg(enc_in=0).validate()

    def test_validate_dec_in(self):
        with pytest.raises(AssertionError):
            _cfg(dec_in=0).validate()

    def test_validate_c_out(self):
        with pytest.raises(AssertionError):
            _cfg(c_out=0).validate()

    def test_validate_d_mark(self):
        with pytest.raises(AssertionError):
            _cfg(d_mark=0).validate()

    def test_validate_d_model(self):
        with pytest.raises(AssertionError):
            _cfg(d_model=0).validate()

    def test_validate_n_heads(self):
        with pytest.raises(AssertionError):
            _cfg(n_heads=0).validate()

    def test_validate_d_model_divisible(self):
        with pytest.raises(AssertionError):
            _cfg(d_model=16, n_heads=3).validate()

    def test_validate_e_layers(self):
        with pytest.raises(AssertionError):
            _cfg(e_layers=0).validate()

    def test_validate_n_static(self):
        with pytest.raises(AssertionError):
            _cfg(n_static=-1).validate()

    def test_validate_dropout(self):
        with pytest.raises(AssertionError):
            _cfg(dropout=1.0).validate()

    def test_validate_label_len(self):
        with pytest.raises(AssertionError):
            _cfg(label_len=-1).validate()


# =====================================================================
#  Embeddings (GRN / GLU / GateAddNorm)
# =====================================================================


class TestEmbeddings:

    def test_glu_shape(self):
        glu = GatedLinearUnit(D_MODEL, D_MODEL)
        x = torch.randn(B, SEQ_LEN, D_MODEL)
        out = glu(x)
        assert out.shape == (B, SEQ_LEN, D_MODEL)

    def test_glu_grad(self):
        glu = GatedLinearUnit(D_MODEL, D_MODEL)
        x = torch.randn(B, SEQ_LEN, D_MODEL, requires_grad=True)
        glu(x).sum().backward()
        assert x.grad is not None

    def test_gate_add_norm_shape(self):
        gan = GateAddNorm(D_MODEL)
        x = torch.randn(B, SEQ_LEN, D_MODEL)
        skip = torch.randn(B, SEQ_LEN, D_MODEL)
        out = gan(x, skip)
        assert out.shape == (B, SEQ_LEN, D_MODEL)

    def test_gate_add_norm_skip_connection(self):
        gan = GateAddNorm(D_MODEL)
        x = torch.zeros(B, SEQ_LEN, D_MODEL)
        skip = torch.randn(B, SEQ_LEN, D_MODEL)
        out = gan(x, skip)
        assert torch.isfinite(out).all()

    def test_grn_shape(self):
        grn = GatedResidualNetwork(D_MODEL, D_MODEL)
        x = torch.randn(B, SEQ_LEN, D_MODEL)
        out = grn(x)
        assert out.shape == (B, SEQ_LEN, D_MODEL)

    def test_grn_with_context(self):
        grn = GatedResidualNetwork(D_MODEL, D_MODEL, context_dim=D_MODEL)
        x = torch.randn(B, SEQ_LEN, D_MODEL)
        ctx = torch.randn(B, 1, D_MODEL)
        out = grn(x, ctx)
        assert out.shape == (B, SEQ_LEN, D_MODEL)

    def test_grn_different_input_output(self):
        grn = GatedResidualNetwork(8, D_MODEL, d_output=D_MODEL)
        x = torch.randn(B, SEQ_LEN, 8)
        out = grn(x)
        assert out.shape == (B, SEQ_LEN, D_MODEL)

    def test_grn_grad(self):
        grn = GatedResidualNetwork(D_MODEL, D_MODEL)
        x = torch.randn(B, SEQ_LEN, D_MODEL, requires_grad=True)
        grn(x).sum().backward()
        assert x.grad is not None


# =====================================================================
#  Attention
# =====================================================================


class TestAttention:

    def test_output_shape(self):
        attn = InterpretableMultiHeadAttention(D_MODEL, N_HEADS)
        x = torch.randn(B, SEQ_LEN, D_MODEL)
        out = attn(x, x, x)
        assert out.shape == (B, SEQ_LEN, D_MODEL)

    def test_grad_flow(self):
        attn = InterpretableMultiHeadAttention(D_MODEL, N_HEADS)
        x = torch.randn(B, SEQ_LEN, D_MODEL, requires_grad=True)
        out = attn(x, x, x)
        out.sum().backward()
        assert x.grad is not None

    def test_causal_masking(self):
        """First token's output should not change when we alter later tokens."""
        attn = InterpretableMultiHeadAttention(D_MODEL, N_HEADS, dropout=0.0)
        attn.eval()
        x1 = torch.randn(1, 4, D_MODEL)
        x2 = x1.clone()
        x2[:, 2:, :] += 10.0  # perturb later tokens
        out1 = attn(x1, x1, x1)
        out2 = attn(x2, x2, x2)
        # Tokens 0 and 1 should be unaffected (causal: can only attend to past)
        assert torch.allclose(out1[:, 0, :], out2[:, 0, :], atol=1e-5)
        assert torch.allclose(out1[:, 1, :], out2[:, 1, :], atol=1e-5)

    def test_different_n_heads(self):
        attn = InterpretableMultiHeadAttention(D_MODEL, 4)
        x = torch.randn(B, SEQ_LEN, D_MODEL)
        out = attn(x, x, x)
        assert out.shape == (B, SEQ_LEN, D_MODEL)


# =====================================================================
#  Encoder (VSN + Static Covariate Encoder)
# =====================================================================


class TestEncoder:

    def test_vsn_shape(self):
        num_vars = 5
        vsn = VariableSelectionNetwork(D_MODEL, num_vars)
        x = torch.randn(B, SEQ_LEN, D_MODEL, num_vars)
        out = vsn(x)
        assert out.shape == (B, SEQ_LEN, D_MODEL)

    def test_vsn_with_context(self):
        num_vars = 5
        vsn = VariableSelectionNetwork(D_MODEL, num_vars, context_dim=D_MODEL)
        x = torch.randn(B, SEQ_LEN, D_MODEL, num_vars)
        ctx = torch.randn(B, 1, D_MODEL)
        out = vsn(x, ctx)
        assert out.shape == (B, SEQ_LEN, D_MODEL)

    def test_vsn_grad(self):
        num_vars = 3
        vsn = VariableSelectionNetwork(D_MODEL, num_vars)
        x = torch.randn(B, SEQ_LEN, D_MODEL, num_vars, requires_grad=True)
        out = vsn(x)
        out.sum().backward()
        assert x.grad is not None

    def test_static_encoder_no_static(self):
        enc = StaticCovariateEncoder(D_MODEL, n_static=0)
        cs = enc(static=None, batch_size=B)
        assert len(cs) == 4
        for c in cs:
            assert c.shape == (B, D_MODEL)

    def test_static_encoder_with_static(self):
        n_s = 3
        enc = StaticCovariateEncoder(D_MODEL, n_static=n_s)
        static = torch.randn(B, n_s)
        cs = enc(static, batch_size=B)
        assert len(cs) == 4
        for c in cs:
            assert c.shape == (B, D_MODEL)

    def test_static_encoder_grad(self):
        n_s = 2
        enc = StaticCovariateEncoder(D_MODEL, n_static=n_s)
        static = torch.randn(B, n_s, requires_grad=True)
        cs = enc(static, batch_size=B)
        sum(c.sum() for c in cs).backward()
        assert static.grad is not None


# =====================================================================
#  Full Model
# =====================================================================


class TestModel:

    def test_forward_shape(self):
        cfg = _cfg()
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_forward_batch_independence(self):
        cfg = _cfg()
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out_full = _forward(model, batch)
        # Single-sample batch
        single = {k: v[:1] for k, v in batch.items()}
        out_single = _forward(model, single)
        assert torch.allclose(out_full[0], out_single[0], atol=1e-5)

    def test_forward_c_out_different(self):
        cfg = _cfg(c_out=2)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, 2)

    def test_train_step(self):
        cfg = _cfg()
        model = TFT(cfg)
        batch = _batch(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = model.train_step(batch, optimizer, nn.MSELoss())
        assert isinstance(loss, float)
        assert loss >= 0

    def test_eval_step(self):
        cfg = _cfg()
        model = TFT(cfg)
        batch = _batch(cfg)
        loss, metrics = model.eval_step(batch, nn.MSELoss())
        assert isinstance(loss, float)
        assert "mse" in metrics
        assert "mae" in metrics

    def test_repr(self):
        cfg = _cfg()
        model = TFT(cfg)
        r = repr(model)
        assert "TemporalFusionTransformer" in r
        assert "d_model" in r

    def test_summary(self):
        cfg = _cfg()
        model = TFT(cfg)
        s = model.summary()
        assert "TemporalFusionTransformer" in s
        assert "Total" in s

    def test_get_config(self):
        cfg = _cfg()
        model = TFT(cfg)
        assert model.get_config() is cfg

    def test_invalid_config_type(self):
        with pytest.raises(TypeError):
            TFT({"d_model": 64})

    def test_save_load(self, tmp_path):
        cfg = _cfg()
        model = TFT(cfg)
        path = str(tmp_path / "model.pt")
        model.save_pretrained(path)
        model2 = TFT(cfg)
        model2.load_pretrained(path)
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2)

    def test_device_transfer(self):
        cfg = _cfg()
        model = TFT(cfg).to("cpu")
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.device.type == "cpu"


# =====================================================================
#  Numerical Stability
# =====================================================================


class TestNumericalStability:

    def test_zero_input(self):
        cfg = _cfg()
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        batch["x"] = torch.zeros_like(batch["x"])
        batch["x_mark"] = torch.zeros_like(batch["x_mark"])
        out = _forward(model, batch)
        assert torch.isfinite(out).all()

    def test_large_input(self):
        cfg = _cfg()
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        batch["x"] = batch["x"] * 100
        out = _forward(model, batch)
        assert torch.isfinite(out).all()

    def test_single_timestep_prediction(self):
        cfg = _cfg(pred_len=1, label_len=1)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, 1, ENC_IN)
        assert torch.isfinite(out).all()


# =====================================================================
#  Variations
# =====================================================================


class TestVariations:

    def test_multi_layer(self):
        cfg = _cfg(e_layers=3)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_with_static(self):
        n_s = 3
        cfg = _cfg(n_static=n_s)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        # Add static inputs
        static = torch.randn(B, n_s)
        c = cfg
        x_mark = batch["x_mark"]
        y_mark = batch["y_mark"]
        y_full = batch["y_full"]
        dec_inp = torch.zeros(B, c.pred_len, y_full.size(-1))
        dec_inp = torch.cat([y_full[:, :c.label_len, :], dec_inp], dim=1)
        out = model(batch["x"], x_mark, dec_inp, y_mark, static=static)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_larger_d_model(self):
        cfg = _cfg(d_model=32, n_heads=4)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_more_heads(self):
        cfg = _cfg(d_model=16, n_heads=4)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_single_variable(self):
        cfg = _cfg(enc_in=1, dec_in=1, c_out=1)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, 1)

    def test_many_variables(self):
        cfg = _cfg(enc_in=12, dec_in=12, c_out=12)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, 12)

    def test_longer_prediction(self):
        cfg = _cfg(pred_len=32, label_len=16)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, 32, ENC_IN)

    def test_gradient_checkpointing(self):
        cfg = _cfg(use_gradient_checkpointing=True, e_layers=2)
        model = TFT(cfg)
        model.train()
        batch = _batch(cfg)
        out = _forward(model, batch)
        out.sum().backward()
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None

    def test_different_d_mark(self):
        cfg = _cfg(d_mark=6)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_no_label_overlap(self):
        cfg = _cfg(label_len=0)
        model = TFT(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)
