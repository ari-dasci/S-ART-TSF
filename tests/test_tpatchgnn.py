"""
Comprehensive test suite for the t-PatchGNN model.

Tests cover configuration validation, sub-modules (embeddings, TTCN,
graph components, encoder), the full model forward / train / eval,
numerical stability, and architecture variations.
"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.tpatchgnn.config import tPatchGNNConfig
from s_transformers_lib.models.tpatchgnn.model import tPatchGNN
from s_transformers_lib.models.tpatchgnn.embed import LearnableTimeEncoding, PositionalEncoding
from s_transformers_lib.models.tpatchgnn.attention import NConv, GraphConv, TimeAdaptiveGSLLayer
from s_transformers_lib.models.tpatchgnn.encoder import TTCN, tPatchGNNEncoder


# =====================================================================
#  Helpers
# =====================================================================

B, M, L, N = 2, 3, 16, 5
PRED_LEN = 8
D_MODEL = 16
TE_DIM = 6
NODE_DIM = 4
N_HEADS = 2


def _make_config(**overrides) -> tPatchGNNConfig:
    defaults = dict(
        seq_len=L,
        pred_len=PRED_LEN,
        enc_in=N,
        c_out=N,
        n_patches=M,
        d_model=D_MODEL,
        te_dim=TE_DIM,
        node_dim=NODE_DIM,
        n_heads=N_HEADS,
        tf_layers=1,
        n_layers=1,
        hop=1,
        outlayer="Linear",
        dropout=0.0,
    )
    defaults.update(overrides)
    return tPatchGNNConfig(**defaults)


def _make_batch(config: tPatchGNNConfig, device: str = "cpu"):
    """Return a batch dict for the model."""
    c = config
    x = torch.randn(B, c.n_patches, c.seq_len, c.enc_in, device=device)
    x_time = torch.rand(B, c.n_patches, c.seq_len, c.enc_in, device=device)
    x_mask = (torch.rand(B, c.n_patches, c.seq_len, c.enc_in, device=device) > 0.3).float()
    pred_time = torch.rand(B, c.pred_len, device=device)
    y = torch.randn(B, c.pred_len, c.c_out, device=device)
    return {
        "x": x,
        "x_time": x_time,
        "x_mask": x_mask,
        "pred_time": pred_time,
        "y": y,
    }


# =====================================================================
#  Config
# =====================================================================


class TesttPatchGNNConfig:

    def test_default_config(self):
        cfg = tPatchGNNConfig()
        assert cfg.seq_len == 48
        assert cfg.d_model == 64
        assert cfg.n_heads == 1
        assert cfg.outlayer == "Linear"

    def test_custom_config(self):
        cfg = tPatchGNNConfig(seq_len=32, d_model=32, n_heads=2)
        assert cfg.seq_len == 32
        assert cfg.d_model == 32

    def test_validate_passes(self):
        cfg = _make_config()
        assert cfg.validate() is cfg

    def test_validate_seq_len(self):
        with pytest.raises(AssertionError):
            _make_config(seq_len=-1).validate()

    def test_validate_pred_len(self):
        with pytest.raises(AssertionError):
            _make_config(pred_len=0).validate()

    def test_validate_d_model(self):
        with pytest.raises(AssertionError):
            _make_config(d_model=1).validate()

    def test_validate_te_dim(self):
        with pytest.raises(AssertionError):
            _make_config(te_dim=1).validate()

    def test_validate_node_dim(self):
        with pytest.raises(AssertionError):
            _make_config(node_dim=0).validate()

    def test_validate_n_heads(self):
        with pytest.raises(AssertionError):
            _make_config(n_heads=0).validate()

    def test_validate_d_model_divisible_n_heads(self):
        with pytest.raises(AssertionError):
            _make_config(d_model=16, n_heads=3).validate()

    def test_validate_outlayer(self):
        with pytest.raises(AssertionError):
            _make_config(outlayer="MLP").validate()

    def test_validate_hop(self):
        with pytest.raises(AssertionError):
            _make_config(hop=0).validate()

    def test_validate_dropout(self):
        with pytest.raises(AssertionError):
            _make_config(dropout=1.0).validate()

    def test_validate_tf_layers(self):
        with pytest.raises(AssertionError):
            _make_config(tf_layers=0).validate()

    def test_validate_n_layers(self):
        with pytest.raises(AssertionError):
            _make_config(n_layers=0).validate()

    def test_validate_n_patches(self):
        with pytest.raises(AssertionError):
            _make_config(n_patches=0).validate()

    def test_validate_enc_in(self):
        with pytest.raises(AssertionError):
            _make_config(enc_in=0).validate()

    def test_validate_c_out(self):
        with pytest.raises(AssertionError):
            _make_config(c_out=0).validate()


# =====================================================================
#  Embeddings
# =====================================================================


class TestEmbeddings:

    def test_learnable_te_shape(self):
        te = LearnableTimeEncoding(TE_DIM)
        t = torch.rand(B, L, 1)
        out = te(t)
        assert out.shape == (B, L, TE_DIM)

    def test_learnable_te_batched(self):
        te = LearnableTimeEncoding(TE_DIM)
        t = torch.rand(B * N * M, L, 1)
        out = te(t)
        assert out.shape == (B * N * M, L, TE_DIM)

    def test_learnable_te_grad(self):
        te = LearnableTimeEncoding(TE_DIM)
        t = torch.rand(4, 10, 1, requires_grad=True)
        out = te(t)
        out.sum().backward()
        assert t.grad is not None

    def test_positional_encoding_shape(self):
        pe = PositionalEncoding(D_MODEL)
        x = torch.randn(B, L, D_MODEL)
        out = pe(x)
        assert out.shape == (B, L, D_MODEL)

    def test_positional_encoding_no_grad(self):
        pe = PositionalEncoding(D_MODEL)
        # Buffer should have no grad
        assert not pe.pe.requires_grad

    def test_positional_encoding_deterministic(self):
        pe = PositionalEncoding(D_MODEL)
        x = torch.zeros(1, 5, D_MODEL)
        out1 = pe(x)
        out2 = pe(x)
        assert torch.allclose(out1, out2)


# =====================================================================
#  TTCN
# =====================================================================


class TestTTCN:

    def test_output_shape(self):
        input_dim = 1 + TE_DIM
        ttcn_dim = D_MODEL - 1
        ttcn = TTCN(input_dim, ttcn_dim)
        x = torch.randn(B * N * M, L, input_dim)
        mask = torch.ones(B * N * M, L, 1)
        out = ttcn(x, mask)
        assert out.shape == (B * N * M, ttcn_dim)

    def test_masked_output(self):
        input_dim = 1 + TE_DIM
        ttcn_dim = D_MODEL - 1
        ttcn = TTCN(input_dim, ttcn_dim)
        x = torch.randn(4, L, input_dim)
        mask_full = torch.ones(4, L, 1)
        mask_partial = torch.zeros(4, L, 1)
        mask_partial[:, :L // 2, :] = 1.0
        out_full = ttcn(x, mask_full)
        out_partial = ttcn(x, mask_partial)
        # Outputs should differ
        assert not torch.allclose(out_full, out_partial, atol=1e-3)

    def test_grad_flow(self):
        input_dim = 1 + TE_DIM
        ttcn_dim = D_MODEL - 1
        ttcn = TTCN(input_dim, ttcn_dim)
        x = torch.randn(4, L, input_dim, requires_grad=True)
        mask = torch.ones(4, L, 1)
        out = ttcn(x, mask)
        out.sum().backward()
        assert x.grad is not None

    def test_all_masked(self):
        input_dim = 1 + TE_DIM
        ttcn_dim = D_MODEL - 1
        ttcn = TTCN(input_dim, ttcn_dim)
        x = torch.randn(4, L, input_dim)
        mask = torch.zeros(4, L, 1)
        out = ttcn(x, mask)
        assert out.shape == (4, ttcn_dim)
        assert torch.isfinite(out).all()


# =====================================================================
#  Graph Components
# =====================================================================


class TestGraphComponents:

    def test_nconv_shape(self):
        nconv = NConv()
        x = torch.randn(B, D_MODEL, N, M)
        A = torch.randn(B, M, N, N).softmax(dim=-1)
        out = nconv(x, A)
        assert out.shape == (B, D_MODEL, N, M)

    def test_graph_conv_shape(self):
        gc = GraphConv(D_MODEL, D_MODEL, dropout=0.0, support_len=1, order=1)
        x = torch.randn(B, D_MODEL, N, M)
        A = torch.randn(B, M, N, N).softmax(dim=-1)
        out = gc(x, [A])
        assert out.shape == (B, D_MODEL, N, M)

    def test_graph_conv_higher_order(self):
        gc = GraphConv(D_MODEL, D_MODEL, dropout=0.0, support_len=1, order=2)
        x = torch.randn(B, D_MODEL, N, M)
        A = torch.randn(B, M, N, N).softmax(dim=-1)
        out = gc(x, [A])
        assert out.shape == (B, D_MODEL, N, M)

    def test_gsl_shape(self):
        gsl = TimeAdaptiveGSLLayer(NODE_DIM, D_MODEL)
        x = torch.randn(B, N, M, D_MODEL)
        nv1 = torch.randn(N, NODE_DIM)
        nv2 = torch.randn(NODE_DIM, N)
        adp = gsl(x, nv1, nv2)
        assert adp.shape == (B, M, N, N)

    def test_gsl_adjacency_valid(self):
        gsl = TimeAdaptiveGSLLayer(NODE_DIM, D_MODEL)
        x = torch.randn(B, N, M, D_MODEL)
        nv1 = torch.randn(N, NODE_DIM)
        nv2 = torch.randn(NODE_DIM, N)
        adp = gsl(x, nv1, nv2)
        # Rows should sum to ~1 (softmax output)
        row_sums = adp.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    def test_gsl_grad_flow(self):
        gsl = TimeAdaptiveGSLLayer(NODE_DIM, D_MODEL)
        x = torch.randn(B, N, M, D_MODEL, requires_grad=True)
        nv1 = torch.randn(N, NODE_DIM, requires_grad=True)
        nv2 = torch.randn(NODE_DIM, N, requires_grad=True)
        adp = gsl(x, nv1, nv2)
        adp.sum().backward()
        assert x.grad is not None
        assert nv1.grad is not None


# =====================================================================
#  Encoder
# =====================================================================


class TestEncoder:

    def test_output_shape_linear(self):
        cfg = _make_config(outlayer="Linear")
        enc = tPatchGNNEncoder(
            enc_in=cfg.enc_in, n_patches=cfg.n_patches,
            d_model=cfg.d_model, te_dim=cfg.te_dim, node_dim=cfg.node_dim,
            n_heads=cfg.n_heads, tf_layers=cfg.tf_layers,
            n_layers=cfg.n_layers, hop=cfg.hop, outlayer=cfg.outlayer,
            dropout=cfg.dropout,
        )
        x = torch.randn(B, M, L, N)
        x_time = torch.rand(B, M, L, N)
        x_mask = torch.ones(B, M, L, N)
        out = enc(x, x_time, x_mask)
        assert out.shape == (B, N, D_MODEL)

    def test_output_shape_cnn(self):
        cfg = _make_config(outlayer="CNN")
        enc = tPatchGNNEncoder(
            enc_in=cfg.enc_in, n_patches=cfg.n_patches,
            d_model=cfg.d_model, te_dim=cfg.te_dim, node_dim=cfg.node_dim,
            n_heads=cfg.n_heads, tf_layers=cfg.tf_layers,
            n_layers=cfg.n_layers, hop=cfg.hop, outlayer=cfg.outlayer,
            dropout=cfg.dropout,
        )
        x = torch.randn(B, M, L, N)
        x_time = torch.rand(B, M, L, N)
        x_mask = torch.ones(B, M, L, N)
        out = enc(x, x_time, x_mask)
        assert out.shape == (B, N, D_MODEL)

    def test_gradient_flow(self):
        cfg = _make_config()
        enc = tPatchGNNEncoder(
            enc_in=cfg.enc_in, n_patches=cfg.n_patches,
            d_model=cfg.d_model, te_dim=cfg.te_dim, node_dim=cfg.node_dim,
            n_heads=cfg.n_heads, tf_layers=cfg.tf_layers,
            n_layers=cfg.n_layers, hop=cfg.hop, outlayer=cfg.outlayer,
            dropout=cfg.dropout,
        )
        x = torch.randn(B, M, L, N, requires_grad=True)
        x_time = torch.rand(B, M, L, N)
        x_mask = torch.ones(B, M, L, N)
        out = enc(x, x_time, x_mask)
        out.sum().backward()
        assert x.grad is not None

    def test_multi_layer(self):
        cfg = _make_config(n_layers=3)
        enc = tPatchGNNEncoder(
            enc_in=cfg.enc_in, n_patches=cfg.n_patches,
            d_model=cfg.d_model, te_dim=cfg.te_dim, node_dim=cfg.node_dim,
            n_heads=cfg.n_heads, tf_layers=cfg.tf_layers,
            n_layers=cfg.n_layers, hop=cfg.hop, outlayer=cfg.outlayer,
            dropout=cfg.dropout,
        )
        x = torch.randn(B, M, L, N)
        x_time = torch.rand(B, M, L, N)
        x_mask = torch.ones(B, M, L, N)
        out = enc(x, x_time, x_mask)
        assert out.shape == (B, N, D_MODEL)


# =====================================================================
#  Full Model
# =====================================================================


class TestModel:

    def test_forward_shape(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)

    def test_forward_batch_independence(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        model.eval()
        batch = _make_batch(cfg)
        out_full = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        out_single = model(
            batch["x"][:1], batch["x_time"][:1],
            batch["x_mask"][:1], batch["pred_time"][:1],
        )
        assert torch.allclose(out_full[0], out_single[0], atol=1e-5)

    def test_forward_c_out_different(self):
        cfg = _make_config(c_out=3)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, 3)

    def test_train_step(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = model.train_step(batch, optimizer, nn.MSELoss())
        assert isinstance(loss, float)
        assert loss >= 0

    def test_eval_step(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        loss, metrics = model.eval_step(batch, nn.MSELoss())
        assert isinstance(loss, float)
        assert "mse" in metrics
        assert "mae" in metrics

    def test_repr(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        r = repr(model)
        assert "tPatchGNN" in r
        assert "d_model" in r

    def test_summary(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        s = model.summary()
        assert "tPatchGNN" in s
        assert "Total" in s

    def test_get_config(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        assert model.get_config() is cfg

    def test_invalid_config_type(self):
        with pytest.raises(TypeError):
            tPatchGNN({"d_model": 64})

    def test_save_load(self, tmp_path):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        path = str(tmp_path / "model.pt")
        model.save_pretrained(path)
        model2 = tPatchGNN(cfg)
        model2.load_pretrained(path)
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2)

    def test_device_transfer(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        model = model.to("cpu")
        batch = _make_batch(cfg, device="cpu")
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.device.type == "cpu"


# =====================================================================
#  Numerical Stability
# =====================================================================


class TestNumericalStability:

    def test_zero_input(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        model.eval()
        x = torch.zeros(B, M, L, N)
        x_time = torch.zeros(B, M, L, N)
        x_mask = torch.ones(B, M, L, N)
        pred_time = torch.zeros(B, PRED_LEN)
        out = model(x, x_time, x_mask, pred_time)
        assert torch.isfinite(out).all()

    def test_large_input(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        model.eval()
        x = torch.randn(B, M, L, N) * 100
        x_time = torch.rand(B, M, L, N)
        x_mask = torch.ones(B, M, L, N)
        pred_time = torch.rand(B, PRED_LEN)
        out = model(x, x_time, x_mask, pred_time)
        assert torch.isfinite(out).all()

    def test_all_masked(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        model.eval()
        x = torch.randn(B, M, L, N)
        x_time = torch.rand(B, M, L, N)
        x_mask = torch.zeros(B, M, L, N)
        pred_time = torch.rand(B, PRED_LEN)
        out = model(x, x_time, x_mask, pred_time)
        assert torch.isfinite(out).all()

    def test_partial_mask(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        model.eval()
        x = torch.randn(B, M, L, N)
        x_time = torch.rand(B, M, L, N)
        x_mask = (torch.rand(B, M, L, N) > 0.5).float()
        pred_time = torch.rand(B, PRED_LEN)
        out = model(x, x_time, x_mask, pred_time)
        assert torch.isfinite(out).all()

    def test_single_observation_per_patch(self):
        cfg = _make_config()
        model = tPatchGNN(cfg)
        model.eval()
        x = torch.randn(B, M, L, N)
        x_time = torch.rand(B, M, L, N)
        x_mask = torch.zeros(B, M, L, N)
        x_mask[:, :, 0, :] = 1.0  # Only first obs in each patch
        pred_time = torch.rand(B, PRED_LEN)
        out = model(x, x_time, x_mask, pred_time)
        assert torch.isfinite(out).all()


# =====================================================================
#  Variations
# =====================================================================


class TestVariations:

    def test_outlayer_cnn(self):
        cfg = _make_config(outlayer="CNN")
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)

    def test_outlayer_linear(self):
        cfg = _make_config(outlayer="Linear")
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)

    def test_multiple_layers(self):
        cfg = _make_config(n_layers=3)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)

    def test_multiple_tf_layers(self):
        cfg = _make_config(tf_layers=2)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)

    def test_multiple_patches(self):
        cfg = _make_config(n_patches=6)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)

    def test_more_variables(self):
        cfg = _make_config(enc_in=12, c_out=12)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, 12)

    def test_single_variable(self):
        cfg = _make_config(enc_in=1, c_out=1)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, 1)

    def test_higher_hop(self):
        cfg = _make_config(hop=2)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)

    def test_multi_head_attention(self):
        cfg = _make_config(n_heads=4, d_model=16)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)

    def test_gradient_checkpointing(self):
        cfg = _make_config(use_gradient_checkpointing=True)
        model = tPatchGNN(cfg)
        model.train()
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        out.sum().backward()
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None

    def test_larger_d_model(self):
        cfg = _make_config(d_model=32, n_heads=4)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)

    def test_single_patch(self):
        cfg = _make_config(n_patches=1)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)

    def test_longer_pred_len(self):
        cfg = _make_config(pred_len=32)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, 32, N)

    def test_with_dropout(self):
        cfg = _make_config(dropout=0.1)
        model = tPatchGNN(cfg)
        batch = _make_batch(cfg)
        out = model(batch["x"], batch["x_time"], batch["x_mask"], batch["pred_time"])
        assert out.shape == (B, PRED_LEN, N)
