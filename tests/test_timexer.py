"""
Comprehensive test suite for the TimeXer model.

Tests cover configuration validation, sub-modules (embeddings, attention,
encoder), the full model forward / train / eval, numerical stability, and
architecture variations (M / MS modes, different patch sizes, etc.).
"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.timexer.config import TimeXerConfig
from s_transformers_lib.models.timexer.model import TimeXer
from s_transformers_lib.models.timexer.embed import (
    PositionalEmbedding, EnEmbedding, ExEmbedding, FlattenHead,
)
from s_transformers_lib.models.timexer.attention import FullAttention, AttentionLayer
from s_transformers_lib.models.timexer.encoder import TimeXerEncoderLayer, TimeXerEncoder


# =====================================================================
#  Helpers
# =====================================================================

B = 2
SEQ_LEN = 32
PRED_LEN = 8
ENC_IN = 4
D_MARK = 3
D_MODEL = 16
N_HEADS = 2
PATCH_LEN = 8
D_FF = 32
E_LAYERS = 1


def _cfg(**overrides) -> TimeXerConfig:
    defaults = dict(
        seq_len=SEQ_LEN,
        pred_len=PRED_LEN,
        enc_in=ENC_IN,
        c_out=ENC_IN,
        d_mark=D_MARK,
        d_model=D_MODEL,
        d_ff=D_FF,
        n_heads=N_HEADS,
        e_layers=E_LAYERS,
        patch_len=PATCH_LEN,
        dropout=0.0,
        activation="relu",
        features="M",
        use_norm=True,
    )
    defaults.update(overrides)
    return TimeXerConfig(**defaults)


def _batch(config: TimeXerConfig, device: str = "cpu"):
    c = config
    n_out = 1 if c.features == "MS" else c.c_out
    x = torch.randn(B, c.seq_len, c.enc_in, device=device)
    x_mark = torch.randn(B, c.seq_len, c.d_mark, device=device)
    y = torch.randn(B, c.pred_len, n_out, device=device)
    return {"x": x, "x_mark": x_mark, "y": y}


def _forward(model, batch):
    return model(batch["x"], batch.get("x_mark"))


# =====================================================================
#  Config
# =====================================================================


class TestTimeXerConfig:

    def test_default_config(self):
        cfg = TimeXerConfig()
        assert cfg.seq_len == 96
        assert cfg.d_model == 512

    def test_custom_config(self):
        cfg = TimeXerConfig(seq_len=32, d_model=64)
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

    def test_validate_c_out(self):
        with pytest.raises(AssertionError):
            _cfg(c_out=0).validate()

    def test_validate_d_model(self):
        with pytest.raises(AssertionError):
            _cfg(d_model=0).validate()

    def test_validate_d_model_divisible(self):
        with pytest.raises(AssertionError):
            _cfg(d_model=16, n_heads=3).validate()

    def test_validate_n_heads(self):
        with pytest.raises(AssertionError):
            _cfg(n_heads=0).validate()

    def test_validate_e_layers(self):
        with pytest.raises(AssertionError):
            _cfg(e_layers=0).validate()

    def test_validate_patch_len(self):
        with pytest.raises(AssertionError):
            _cfg(patch_len=0).validate()

    def test_validate_patch_len_divides(self):
        with pytest.raises(AssertionError):
            _cfg(seq_len=32, patch_len=7).validate()

    def test_validate_patch_len_le_seq_len(self):
        with pytest.raises(AssertionError):
            _cfg(seq_len=8, patch_len=16).validate()

    def test_validate_dropout(self):
        with pytest.raises(AssertionError):
            _cfg(dropout=1.0).validate()

    def test_validate_activation(self):
        with pytest.raises(AssertionError):
            _cfg(activation="tanh").validate()

    def test_validate_features(self):
        with pytest.raises(AssertionError):
            _cfg(features="S").validate()

    def test_validate_d_mark(self):
        with pytest.raises(AssertionError):
            _cfg(d_mark=-1).validate()

    def test_validate_d_ff(self):
        with pytest.raises(AssertionError):
            _cfg(d_ff=0).validate()


# =====================================================================
#  Embeddings
# =====================================================================


class TestEmbeddings:

    def test_positional_shape(self):
        pe = PositionalEmbedding(D_MODEL)
        x = torch.randn(B, SEQ_LEN, D_MODEL)
        out = pe(x)
        assert out.shape == (1, SEQ_LEN, D_MODEL)

    def test_positional_no_grad(self):
        pe = PositionalEmbedding(D_MODEL)
        assert not pe.pe.requires_grad

    def test_en_embedding_shape(self):
        n_vars = 3
        patch_num = SEQ_LEN // PATCH_LEN
        emb = EnEmbedding(n_vars, D_MODEL, PATCH_LEN)
        x = torch.randn(B, n_vars, SEQ_LEN)
        out, nv = emb(x)
        assert nv == n_vars
        assert out.shape == (B * n_vars, patch_num + 1, D_MODEL)

    def test_en_embedding_grad(self):
        emb = EnEmbedding(2, D_MODEL, PATCH_LEN)
        x = torch.randn(B, 2, SEQ_LEN, requires_grad=True)
        out, _ = emb(x)
        out.sum().backward()
        assert x.grad is not None

    def test_ex_embedding_shape(self):
        n_ex = 5
        emb = ExEmbedding(SEQ_LEN, D_MODEL)
        x = torch.randn(B, SEQ_LEN, n_ex)
        x_mark = torch.randn(B, SEQ_LEN, D_MARK)
        out = emb(x, x_mark)
        assert out.shape == (B, n_ex + D_MARK, D_MODEL)

    def test_ex_embedding_no_mark(self):
        n_ex = 5
        emb = ExEmbedding(SEQ_LEN, D_MODEL)
        x = torch.randn(B, SEQ_LEN, n_ex)
        out = emb(x, None)
        assert out.shape == (B, n_ex, D_MODEL)

    def test_flatten_head_shape(self):
        n_vars = 3
        patch_num = SEQ_LEN // PATCH_LEN
        nf = D_MODEL * (patch_num + 1)
        head = FlattenHead(n_vars, nf, PRED_LEN)
        x = torch.randn(B, n_vars, D_MODEL, patch_num + 1)
        out = head(x)
        assert out.shape == (B, n_vars, PRED_LEN)


# =====================================================================
#  Attention
# =====================================================================


class TestAttention:

    def test_full_attention_shape(self):
        attn = FullAttention()
        q = torch.randn(B, N_HEADS, 10, D_MODEL // N_HEADS)
        k = torch.randn(B, N_HEADS, 10, D_MODEL // N_HEADS)
        v = torch.randn(B, N_HEADS, 10, D_MODEL // N_HEADS)
        out = attn(q, k, v)
        assert out.shape == q.shape

    def test_attention_layer_self(self):
        layer = AttentionLayer(D_MODEL, N_HEADS)
        x = torch.randn(B, 10, D_MODEL)
        out = layer(x, x, x)
        assert out.shape == (B, 10, D_MODEL)

    def test_attention_layer_cross(self):
        layer = AttentionLayer(D_MODEL, N_HEADS)
        q = torch.randn(B, 5, D_MODEL)
        kv = torch.randn(B, 10, D_MODEL)
        out = layer(q, kv, kv)
        assert out.shape == (B, 5, D_MODEL)

    def test_attention_grad(self):
        layer = AttentionLayer(D_MODEL, N_HEADS)
        x = torch.randn(B, 10, D_MODEL, requires_grad=True)
        out = layer(x, x, x)
        out.sum().backward()
        assert x.grad is not None


# =====================================================================
#  Encoder
# =====================================================================


class TestEncoder:

    def test_single_layer(self):
        patch_num = SEQ_LEN // PATCH_LEN
        layer = TimeXerEncoderLayer(D_MODEL, N_HEADS, D_FF)
        n_vars = ENC_IN
        x = torch.randn(B * n_vars, patch_num + 1, D_MODEL)
        cross = torch.randn(B, ENC_IN + D_MARK, D_MODEL)
        out = layer(x, cross)
        assert out.shape == x.shape

    def test_encoder_stack(self):
        patch_num = SEQ_LEN // PATCH_LEN
        layers = [TimeXerEncoderLayer(D_MODEL, N_HEADS, D_FF) for _ in range(2)]
        encoder = TimeXerEncoder(layers, D_MODEL)
        n_vars = ENC_IN
        x = torch.randn(B * n_vars, patch_num + 1, D_MODEL)
        cross = torch.randn(B, ENC_IN + D_MARK, D_MODEL)
        out = encoder(x, cross)
        assert out.shape == x.shape

    def test_encoder_grad(self):
        patch_num = SEQ_LEN // PATCH_LEN
        layers = [TimeXerEncoderLayer(D_MODEL, N_HEADS, D_FF)]
        encoder = TimeXerEncoder(layers, D_MODEL)
        n_vars = ENC_IN
        x = torch.randn(B * n_vars, patch_num + 1, D_MODEL, requires_grad=True)
        cross = torch.randn(B, ENC_IN + D_MARK, D_MODEL)
        out = encoder(x, cross)
        out.sum().backward()
        assert x.grad is not None


# =====================================================================
#  Full Model – M mode
# =====================================================================


class TestModelM:

    def test_forward_shape(self):
        cfg = _cfg(features="M")
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_forward_batch_independence(self):
        cfg = _cfg(features="M")
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out_full = _forward(model, batch)
        single = {k: v[:1] for k, v in batch.items()}
        out_single = _forward(model, single)
        assert torch.allclose(out_full[0], out_single[0], atol=1e-5)

    def test_forward_no_mark(self):
        cfg = _cfg(features="M")
        model = TimeXer(cfg)
        model.eval()
        x = torch.randn(B, SEQ_LEN, ENC_IN)
        out = model(x, None)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_train_step(self):
        cfg = _cfg(features="M")
        model = TimeXer(cfg)
        batch = _batch(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = model.train_step(batch, optimizer, nn.MSELoss())
        assert isinstance(loss, float)
        assert loss >= 0

    def test_eval_step(self):
        cfg = _cfg(features="M")
        model = TimeXer(cfg)
        batch = _batch(cfg)
        loss, metrics = model.eval_step(batch, nn.MSELoss())
        assert isinstance(loss, float)
        assert "mse" in metrics
        assert "mae" in metrics


# =====================================================================
#  Full Model – MS mode
# =====================================================================


class TestModelMS:

    def test_forward_shape(self):
        cfg = _cfg(features="MS", enc_in=5, c_out=1)
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, 1)

    def test_train_step(self):
        cfg = _cfg(features="MS", enc_in=5, c_out=1)
        model = TimeXer(cfg)
        batch = _batch(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = model.train_step(batch, optimizer, nn.MSELoss())
        assert isinstance(loss, float)
        assert loss >= 0

    def test_eval_step(self):
        cfg = _cfg(features="MS", enc_in=5, c_out=1)
        model = TimeXer(cfg)
        batch = _batch(cfg)
        loss, metrics = model.eval_step(batch, nn.MSELoss())
        assert isinstance(loss, float)


# =====================================================================
#  Full Model – General
# =====================================================================


class TestModelGeneral:

    def test_repr(self):
        cfg = _cfg()
        model = TimeXer(cfg)
        r = repr(model)
        assert "TimeXer" in r
        assert "d_model" in r

    def test_summary(self):
        cfg = _cfg()
        model = TimeXer(cfg)
        s = model.summary()
        assert "TimeXer" in s
        assert "Total" in s

    def test_get_config(self):
        cfg = _cfg()
        model = TimeXer(cfg)
        assert model.get_config() is cfg

    def test_invalid_config_type(self):
        with pytest.raises(TypeError):
            TimeXer({"d_model": 64})

    def test_save_load(self, tmp_path):
        cfg = _cfg()
        model = TimeXer(cfg)
        path = str(tmp_path / "model.pt")
        model.save_pretrained(path)
        model2 = TimeXer(cfg)
        model2.load_pretrained(path)
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2)

    def test_device_transfer(self):
        cfg = _cfg()
        model = TimeXer(cfg).to("cpu")
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.device.type == "cpu"


# =====================================================================
#  Numerical Stability
# =====================================================================


class TestNumericalStability:

    def test_zero_input(self):
        cfg = _cfg(use_norm=False)
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        batch["x"] = torch.zeros_like(batch["x"])
        out = _forward(model, batch)
        assert torch.isfinite(out).all()

    def test_large_input(self):
        cfg = _cfg()
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        batch["x"] = batch["x"] * 100
        out = _forward(model, batch)
        assert torch.isfinite(out).all()

    def test_single_timestep_pred(self):
        cfg = _cfg(pred_len=1)
        model = TimeXer(cfg)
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
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_larger_d_model(self):
        cfg = _cfg(d_model=32, n_heads=4, d_ff=64)
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_gelu_activation(self):
        cfg = _cfg(activation="gelu")
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_no_norm(self):
        cfg = _cfg(use_norm=False)
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_single_variable_M(self):
        cfg = _cfg(features="M", enc_in=1, c_out=1, d_mark=2)
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, 1)

    def test_many_variables(self):
        cfg = _cfg(enc_in=12, c_out=12)
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, 12)

    def test_longer_prediction(self):
        cfg = _cfg(pred_len=32)
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, 32, ENC_IN)

    def test_different_patch_len(self):
        cfg = _cfg(seq_len=32, patch_len=4)
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_gradient_checkpointing(self):
        cfg = _cfg(use_gradient_checkpointing=True, e_layers=2)
        model = TimeXer(cfg)
        model.train()
        batch = _batch(cfg)
        out = _forward(model, batch)
        out.sum().backward()
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None

    def test_no_mark_dim(self):
        cfg = _cfg(d_mark=0)
        model = TimeXer(cfg)
        model.eval()
        x = torch.randn(B, SEQ_LEN, ENC_IN)
        out = model(x, None)
        assert out.shape == (B, PRED_LEN, ENC_IN)

    def test_ms_many_exogenous(self):
        cfg = _cfg(features="MS", enc_in=10, c_out=1)
        model = TimeXer(cfg)
        model.eval()
        batch = _batch(cfg)
        out = _forward(model, batch)
        assert out.shape == (B, PRED_LEN, 1)
