"""Unit tests for the Triformer model"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.triformer import Triformer, TriformerConfig
from s_transformers_lib.models.triformer.attention import (
    CustomLinear,
    WeightGenerator,
    TemporalAttention,
)
from s_transformers_lib.models.triformer.encoder import TriformerLayer
from tests.test_utils import ModelValidator


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #

B = 2  # batch size
N = 7  # num variables / nodes
C = 64  # channels
K = 8  # attention heads


def _small_config(**overrides) -> TriformerConfig:
    defaults = dict(
        seq_len=96,
        pred_len=24,
        enc_in=N,
        c_out=N,
        hidden_size=C,
        num_attention_heads=K,
        patch_sizes=(2, 4, 3),
        mem_dim=5,
        factorized=True,
        hidden_dropout_prob=0.1,
        skip_dim=128,
    )
    defaults.update(overrides)
    return TriformerConfig(**defaults)


def _make_batch(batch_size=B, config: TriformerConfig | None = None):
    c = config or _small_config()
    x = torch.randn(batch_size, c.seq_len, c.enc_in)
    y = torch.randn(batch_size, c.pred_len, c.c_out)
    return {"x": x, "y": y}


# =========================================================================== #
#  Config
# =========================================================================== #


class TestTriformerConfig:
    def test_default_values(self):
        cfg = TriformerConfig()
        assert cfg.seq_len == 96
        assert cfg.pred_len == 24
        assert cfg.enc_in == 7
        assert cfg.c_out == 7
        assert cfg.hidden_size == 64
        assert cfg.num_attention_heads == 8
        assert cfg.patch_sizes == (2, 4, 3)
        assert cfg.mem_dim == 5
        assert cfg.factorized is True
        assert cfg.skip_dim == 256

    def test_custom_values(self):
        cfg = TriformerConfig(seq_len=192, pred_len=48, hidden_size=128)
        assert cfg.seq_len == 192
        assert cfg.pred_len == 48
        assert cfg.hidden_size == 128

    def test_to_dict(self):
        cfg = TriformerConfig(seq_len=100)
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert d["seq_len"] == 100


# =========================================================================== #
#  CustomLinear
# =========================================================================== #


class TestCustomLinear:
    def test_shared_linear(self):
        cl = CustomLinear(factorized=False)
        x = torch.randn(B, 10, N, C)
        w = torch.randn(C, 32)
        b = torch.randn(1, 32)
        out = cl(x, w, b)
        assert out.shape == (B, 10, N, 32)

    def test_factorized_per_node(self):
        cl = CustomLinear(factorized=True)
        x = torch.randn(B, 10, N, C)
        w = torch.randn(N, C, 32)  # per-node
        b = torch.randn(N, 32)
        out = cl(x, w, b)
        assert out.shape == (B, 10, N, 32)

    def test_factorized_with_shared_weights(self):
        """factorized=True still works with shared (non per-node) weights."""
        cl = CustomLinear(factorized=True)
        x = torch.randn(B, 10, N, C)
        w = torch.randn(C, 32)  # shared — broadcasting
        b = torch.randn(1, 32)
        out = cl(x, w, b)
        assert out.shape == (B, 10, N, 32)


# =========================================================================== #
#  WeightGenerator
# =========================================================================== #


class TestWeightGenerator:
    def test_shared_forward(self):
        wg = WeightGenerator(
            in_dim=C, out_dim=C, mem_dim=None,
            num_nodes=N, factorized=False, number_of_weights=2,
        )
        weights, biases = wg()
        assert len(weights) == 2
        assert len(biases) == 2
        assert weights[0].shape == (C, C)
        assert biases[0].shape == (1, C)

    def test_factorized_forward(self):
        wg = WeightGenerator(
            in_dim=C, out_dim=C, mem_dim=5,
            num_nodes=N, factorized=True, number_of_weights=2,
        )
        weights, biases = wg()
        assert len(weights) == 2
        assert len(biases) == 2
        assert weights[0].shape == (N, C, C)
        assert biases[0].shape == (N, C)

    def test_single_weight(self):
        wg = WeightGenerator(
            in_dim=48 * C, out_dim=128, mem_dim=None,
            num_nodes=N, factorized=False, number_of_weights=1,
        )
        weights, biases = wg()
        assert len(weights) == 1
        assert weights[0].shape == (48 * C, 128)


# =========================================================================== #
#  TemporalAttention
# =========================================================================== #


class TestTemporalAttention:
    def test_output_shape(self):
        attn = TemporalAttention(in_dim=C, num_heads=K, factorized=True)
        q = torch.randn(B, 1, N, C)
        kv = torch.randn(B, 5, N, C)  # cut_size + 1

        wg_d = WeightGenerator(C, C, mem_dim=5, num_nodes=N, factorized=True, number_of_weights=2)
        wg_s = WeightGenerator(C, C, mem_dim=None, num_nodes=N, factorized=False, number_of_weights=2)
        w_d, b_d = wg_d()
        w_s, b_s = wg_s()

        out = attn(q, kv, kv, w_d, b_d, w_s, b_s)
        assert out.shape == (B, 1, N, C)

    def test_no_nan(self):
        attn = TemporalAttention(in_dim=C, num_heads=K, factorized=False)
        q = torch.randn(B, 1, N, C)
        kv = torch.randn(B, 5, N, C)

        wg_d = WeightGenerator(C, C, mem_dim=None, num_nodes=N, factorized=False, number_of_weights=2)
        wg_s = WeightGenerator(C, C, mem_dim=None, num_nodes=N, factorized=False, number_of_weights=2)
        w_d, b_d = wg_d()
        w_s, b_s = wg_s()

        out = attn(q, kv, kv, w_d, b_d, w_s, b_s)
        ModelValidator.validate_no_nan_inf(out, "attn output")

    def test_invalid_heads_raises(self):
        with pytest.raises(ValueError, match="divisible"):
            TemporalAttention(in_dim=63, num_heads=8, factorized=False)


# =========================================================================== #
#  TriformerLayer (Encoder)
# =========================================================================== #


class TestTriformerLayer:
    def test_output_shape_factorized(self):
        layer = TriformerLayer(
            channels=C, num_nodes=N, cuts=48, cut_size=2,
            num_heads=K, mem_dim=5, factorized=True,
        )
        x = torch.randn(B, 96, N, C)
        out = layer(x)
        assert out.shape == (B, 48, N, C)

    def test_output_shape_shared(self):
        layer = TriformerLayer(
            channels=C, num_nodes=N, cuts=12, cut_size=4,
            num_heads=K, mem_dim=5, factorized=False,
        )
        x = torch.randn(B, 48, N, C)
        out = layer(x)
        assert out.shape == (B, 12, N, C)

    def test_no_nan(self):
        layer = TriformerLayer(
            channels=C, num_nodes=N, cuts=48, cut_size=2,
            num_heads=K, mem_dim=5, factorized=True,
        )
        x = torch.randn(B, 96, N, C)
        out = layer(x)
        ModelValidator.validate_no_nan_inf(out, "layer output")


# =========================================================================== #
#  Model initialisation
# =========================================================================== #


class TestTriformerInit:
    def test_creation_with_config(self):
        model = Triformer(_small_config())
        assert isinstance(model, Triformer)

    def test_creation_with_dict(self):
        d = _small_config().to_dict()
        model = Triformer(d)
        assert isinstance(model, Triformer)

    def test_has_required_attributes(self):
        model = Triformer(_small_config())
        assert hasattr(model, "start_fc")
        assert hasattr(model, "layers")
        assert hasattr(model, "skip_generators")
        assert hasattr(model, "projections")

    def test_num_layers_matches_patch_sizes(self):
        cfg = _small_config(patch_sizes=(2, 4, 3))
        model = Triformer(cfg)
        assert len(model.layers) == 3
        assert len(model.skip_generators) == 3

    def test_parameter_count_positive(self):
        model = Triformer(_small_config())
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_invalid_patch_sizes_raises(self):
        cfg = _small_config(seq_len=96, patch_sizes=(7,))
        with pytest.raises(ValueError):
            Triformer(cfg)

    def test_invalid_heads_raises(self):
        cfg = _small_config(hidden_size=63, num_attention_heads=8)
        with pytest.raises(ValueError):
            Triformer(cfg)

    def test_out_proj_when_c_out_differs(self):
        cfg = _small_config(c_out=3)
        model = Triformer(cfg)
        assert model.out_proj is not None

    def test_no_out_proj_when_c_out_same(self):
        cfg = _small_config(c_out=N)
        model = Triformer(cfg)
        assert model.out_proj is None


# =========================================================================== #
#  Forward pass
# =========================================================================== #


class TestTriformerForward:
    @pytest.fixture
    def model(self):
        return Triformer(_small_config())

    def test_output_shape(self, model):
        batch = _make_batch()
        out = model(batch["x"])
        assert out.shape == (B, 24, N)

    def test_no_nan_inf(self, model):
        batch = _make_batch()
        out = model(batch["x"])
        ModelValidator.validate_no_nan_inf(out, "model output")

    def test_variable_batch_sizes(self, model):
        for bs in [1, 2, 4]:
            batch = _make_batch(batch_size=bs)
            out = model(batch["x"])
            assert out.shape == (bs, 24, N)

    def test_different_pred_len(self):
        for p in [12, 48, 96]:
            cfg = _small_config(pred_len=p)
            m = Triformer(cfg)
            out = m(torch.randn(B, 96, N))
            assert out.shape == (B, p, N)

    def test_different_enc_in(self):
        for n in [1, 3, 14]:
            cfg = _small_config(enc_in=n, c_out=n)
            m = Triformer(cfg)
            out = m(torch.randn(B, 96, n))
            assert out.shape == (B, 24, n)

    def test_c_out_different_from_enc_in(self):
        cfg = _small_config(enc_in=7, c_out=3)
        m = Triformer(cfg)
        out = m(torch.randn(B, 96, 7))
        assert out.shape == (B, 24, 3)

    def test_factorized_false(self):
        cfg = _small_config(factorized=False)
        m = Triformer(cfg)
        out = m(torch.randn(B, 96, N))
        assert out.shape == (B, 24, N)

    def test_gradient_checkpointing(self):
        cfg = _small_config(use_gradient_checkpointing=True)
        m = Triformer(cfg)
        m.train()
        x = torch.randn(B, 96, N)
        out = m(x)
        assert out.shape == (B, 24, N)
        out.sum().backward()

    def test_different_patch_sizes(self):
        # 96 / 4 = 24, 24 / 6 = 4
        cfg = _small_config(patch_sizes=(4, 6))
        m = Triformer(cfg)
        out = m(torch.randn(B, 96, N))
        assert out.shape == (B, 24, N)


# =========================================================================== #
#  Train step
# =========================================================================== #


class TestTriformerTrainStep:
    @pytest.fixture
    def setup(self):
        cfg = _small_config()
        model = Triformer(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    def test_train_step_returns_float(self, setup):
        model, opt, loss_fn = setup
        loss = model.train_step(_make_batch(), opt, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0

    def test_train_step_updates_params(self, setup):
        model, opt, loss_fn = setup
        before = [p.clone() for p in model.parameters()]
        model.train()
        model.train_step(_make_batch(), opt, loss_fn)
        changed = any(
            not torch.allclose(b, a) for b, a in zip(before, model.parameters())
        )
        assert changed

    def test_multiple_train_steps(self, setup):
        model, opt, loss_fn = setup
        model.train()
        losses = [model.train_step(_make_batch(), opt, loss_fn) for _ in range(3)]
        assert all(isinstance(l, float) for l in losses)


# =========================================================================== #
#  Eval step
# =========================================================================== #


class TestTriformerEvalStep:
    @pytest.fixture
    def setup(self):
        return Triformer(_small_config()), nn.MSELoss()

    def test_eval_returns_loss_and_metrics(self, setup):
        model, loss_fn = setup
        model.eval()
        loss, metrics = model.eval_step(_make_batch(), loss_fn)
        assert isinstance(loss, float)
        assert "mse" in metrics
        assert "mae" in metrics

    def test_eval_no_grad(self, setup):
        model, loss_fn = setup
        model.eval()
        model.eval_step(_make_batch(), loss_fn)
        for p in model.parameters():
            assert p.grad is None


# =========================================================================== #
#  Consistency
# =========================================================================== #


class TestConsistency:
    def test_deterministic_eval(self):
        torch.manual_seed(42)
        m = Triformer(_small_config())
        m.eval()
        x = torch.randn(B, 96, N)
        with torch.no_grad():
            o1 = m(x)
            o2 = m(x)
        assert torch.allclose(o1, o2)


# =========================================================================== #
#  Repr / summary
# =========================================================================== #


class TestTriformerRepr:
    @pytest.fixture
    def model(self):
        return Triformer(_small_config())

    def test_repr_starts_with_class(self, model):
        assert repr(model).startswith("Triformer(")

    def test_repr_contains_task(self, model):
        r = repr(model)
        assert "96 → 24" in r
        assert "7 channels" in r

    def test_repr_contains_arch_params(self, model):
        r = repr(model)
        assert "hidden_size=64" in r
        assert "patch_sizes=(2, 4, 3)" in r

    def test_repr_contains_param_count(self, model):
        assert "Parameters:" in repr(model)

    def test_summary_module_list(self, model):
        s = model.summary()
        assert "Module" in s
        assert "Total" in s

    def test_str_equals_repr(self, model):
        assert str(model) == repr(model)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
