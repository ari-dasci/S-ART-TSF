"""Unit tests for ContiFormer-fast (shared ODE trajectories)."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models import create_model
from s_transformers_lib.models.contiformer import ContiFormer, ODELinear
from s_transformers_lib.models.contiformer.attention import SharedTrajectoryODELinear
from s_transformers_lib.models.contiformer.model import _AttrDict
from s_transformers_lib.models.contiformer_fast import (
    ContiFormerFast,
    ContiFormerFastConfig,
)


def _small_config(**overrides):
    """Small ContiFormer-fast configuration for fast tests."""
    cfg = dict(
        seq_len=8, pred_len=4, enc_in=3,
        d_model=16, d_inner=32, n_layers=1, n_head=2, dropout=0.0,
    )
    cfg.update(overrides)
    return cfg


def _ode_args(**overrides):
    """ODE argument object as built by ContiFormer for its sub-modules."""
    args = _AttrDict(
        actfn="softplus", layer_type="concat", zero_init=False,
        atol=1e-2, rtol=1e-2, method="rk4", linear_type="inside",
        regularize=False, approximate_method="last", nlinspace=1,
        itol=1e-2, gradient_checkpointing=False,
        trajectory_mode="shared", steps_per_interval=1, use_cuda_graphs=False,
    )
    args.update(overrides)
    return args


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestContiFormerFastConfig:
    """Test ContiFormerFastConfig."""

    def test_config_default_trajectory_mode(self):
        """The fast config defaults to shared trajectories."""
        config = ContiFormerFastConfig()
        assert config.trajectory_mode == "shared"
        assert config.steps_per_interval == 1
        assert config.use_gradient_checkpointing is True
        assert config.use_cuda_graphs is True

    def test_config_to_dict_round_trip(self):
        """Config survives a to_dict round trip."""
        config = ContiFormerFastConfig(seq_len=12, steps_per_interval=3)
        d = config.to_dict()
        assert d["trajectory_mode"] == "shared"
        assert d["steps_per_interval"] == 3
        assert ContiFormerFastConfig(**{
            k: v for k, v in d.items() if k in ("seq_len", "steps_per_interval")
        }).seq_len == 12

    def test_registry_creates_fast_model(self):
        """create_model resolves the canonical name and its alias."""
        for name in ("contiformer_fast", "contiformer-fast"):
            model = create_model(name, _small_config())
            assert isinstance(model, ContiFormerFast)

    def test_model_uses_shared_projection(self):
        """Keys and values use SharedTrajectoryODELinear."""
        model = ContiFormerFast(_small_config())
        kv = [m for m in model.modules() if isinstance(m, ODELinear)]
        assert kv and all(isinstance(m, SharedTrajectoryODELinear) for m in kv)

    def test_invalid_trajectory_mode_raises(self):
        """An unknown trajectory mode is rejected."""
        with pytest.raises(ValueError):
            ContiFormerFast(_small_config(trajectory_mode="bogus"))

    def test_unsupported_approximation_raises(self):
        """Shared mode only supports the 'last' approximation."""
        with pytest.raises(ValueError):
            ContiFormerFast(_small_config(approximate_method="gauss"))

    def test_invalid_steps_per_interval_raises(self):
        """steps_per_interval must be positive."""
        with pytest.raises(ValueError):
            ContiFormerFast(_small_config(steps_per_interval=0))


# ---------------------------------------------------------------------------
# Equivalence with the pairwise ODE projection
# ---------------------------------------------------------------------------

class TestSharedTrajectoryEquivalence:
    """Shared trajectories must reproduce the pairwise ODE projections."""

    @pytest.mark.parametrize("linear_type", ["inside", "before", "after"])
    def test_shared_matches_pairwise_projection(self, linear_type):
        """Same parameters → same K/V up to the ODE discretisation error."""
        torch.manual_seed(0)
        pairwise = ODELinear(8, 8, _ode_args(linear_type=linear_type, trajectory_mode="pairwise"))
        shared = SharedTrajectoryODELinear(8, 8, _ode_args(linear_type=linear_type, steps_per_interval=8))
        shared.load_state_dict(pairwise.state_dict())
        pairwise.eval()
        shared.eval()

        x = torch.randn(2, 6, 8)
        t = torch.linspace(0, 1, 6).unsqueeze(0).expand(2, -1)
        y_pair = pairwise(x, t)
        y_shared = shared(x, t)
        assert y_shared.shape == y_pair.shape == (2, 6, 6, 1, 8)
        assert torch.allclose(y_shared, y_pair, atol=1e-4, rtol=1e-4)

    def test_diagonal_is_start_state(self):
        """Pair (j, j) has zero length: the projection is the start state."""
        shared = SharedTrajectoryODELinear(8, 8, _ode_args()).eval()
        x = torch.randn(1, 5, 8)
        t = torch.linspace(0, 1, 5).unsqueeze(0)
        y = shared(x, t)[0, :, :, 0, :]
        for j in range(5):
            assert torch.allclose(y[j, j], x[0, j])

    def test_irregular_times_match_pairwise(self):
        """Per-sample irregular grids are handled like the pairwise solver."""
        torch.manual_seed(1)
        pairwise = ODELinear(8, 8, _ode_args(trajectory_mode="pairwise"))
        shared = SharedTrajectoryODELinear(8, 8, _ode_args(steps_per_interval=8))
        shared.load_state_dict(pairwise.state_dict())
        pairwise.eval()
        shared.eval()
        t = torch.sort(torch.rand(2, 5), dim=1).values
        x = torch.randn(2, 5, 8)
        assert torch.allclose(shared(x, t), pairwise(x, t), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Forward / shape
# ---------------------------------------------------------------------------

class TestContiFormerFastForward:
    """Forward pass and output shape."""

    def test_forward_output_shape(self):
        """Output is [B, pred_len, c_out]."""
        model = ContiFormerFast(_small_config())
        y = model(torch.randn(2, 8, 3))
        assert y.shape == (2, 4, 3)

    def test_forward_no_nan_inf(self):
        """Forward output is finite."""
        model = ContiFormerFast(_small_config())
        y = model(torch.randn(2, 8, 3))
        assert torch.isfinite(y).all()

    def test_forward_matches_contiformer_with_same_weights(self):
        """Whole-model output matches ContiFormer with shared weights."""
        torch.manual_seed(0)
        cfg = _small_config(zero_init_ode=False)
        slow = ContiFormer(cfg).eval()
        fast = ContiFormerFast(dict(cfg, steps_per_interval=8)).eval()
        fast.load_state_dict(slow.state_dict())
        x = torch.randn(2, 8, 3)
        assert torch.allclose(fast(x), slow(x), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------

class TestContiFormerFastTrainEval:
    """train_step / eval_step behaviour."""

    @staticmethod
    def _make_batch():
        """Random training batch."""
        return {"x": torch.randn(2, 8, 3), "y": torch.randn(2, 4, 3)}

    def test_train_step_updates_parameters(self):
        """A training step returns a finite loss and changes parameters."""
        torch.manual_seed(0)
        model = ContiFormerFast(_small_config(zero_init_ode=False))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        before = [p.clone() for p in model.parameters()]
        loss = model.train_step(self._make_batch(), optimizer, nn.MSELoss())
        assert isinstance(loss, float) and loss == loss
        assert any(not torch.allclose(a, b) for a, b in zip(before, model.parameters()))

    def test_train_gradient_checkpointing_matches_plain(self):
        """Checkpointed and plain backward give the same gradients."""
        grads = []
        for ckpt in (False, True):
            torch.manual_seed(0)
            model = ContiFormerFast(_small_config(
                zero_init_ode=False, use_gradient_checkpointing=ckpt,
            )).train()
            torch.manual_seed(1)
            model(torch.randn(2, 8, 3)).pow(2).mean().backward()
            grads.append(torch.cat([p.grad.flatten() for p in model.parameters()
                                    if p.grad is not None]))
        assert torch.allclose(grads[0], grads[1], atol=1e-6)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_cuda_graphs_match_eager_train_and_eval(self):
        """CUDA-graph sweeps give the same outputs and gradients as eager ones."""
        results = []
        for graphs in (False, True):
            torch.manual_seed(0)
            model = ContiFormerFast(_small_config(
                zero_init_ode=False, use_cuda_graphs=graphs,
            )).cuda()
            torch.manual_seed(1)
            x = torch.randn(2, 8, 3, device="cuda")
            model.train()
            # Two steps: the second replays the graphs captured by the first.
            for _ in range(2):
                model.zero_grad(set_to_none=True)
                y = model(x)
                y.pow(2).mean().backward()
            grads = torch.cat([p.grad.flatten() for p in model.parameters()
                               if p.grad is not None])
            model.eval()
            with torch.no_grad():
                y_eval = model(x)
                # A smaller batch reuses the captured graph with padded rows.
                y_small = model(x[:1])
            results.append((y.detach(), grads, y_eval, y_small))
        (y0, g0, e0, s0), (y1, g1, e1, s1) = results
        assert torch.allclose(y0, y1, atol=1e-5)
        assert torch.allclose(g0, g1, atol=1e-5)
        assert torch.allclose(e0, e1, atol=1e-5)
        assert torch.allclose(s0, s1, atol=1e-5)
        assert torch.allclose(s1, e1[:1], atol=1e-5)

    def test_eval_step_no_gradients(self):
        """eval_step does not populate gradients."""
        model = ContiFormerFast(_small_config())
        model.eval_step(self._make_batch(), nn.MSELoss())
        assert all(p.grad is None for p in model.parameters())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
