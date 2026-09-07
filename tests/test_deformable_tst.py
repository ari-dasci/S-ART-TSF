"""Unit tests for DeformableTST model."""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.deformable_tst import (
    DeformableTST,
    DeformableTSTConfig,
    DAttentionBaseline,
    LayerNormProxy,
    LayerScale,
    LPU,
    TransformerMLPWithConv,
    Stem,
    FlattenHead,
    Stage,
)
from tests.test_utils import DataGenerator, ModelValidator


# ------------------------------------------------------------------ #
#  Config
# ------------------------------------------------------------------ #

class TestDeformableTSTConfig:
    """Test DeformableTSTConfig dataclass."""

    def test_default_values(self):
        config = DeformableTSTConfig()
        assert config.seq_len == 96
        assert config.pred_len == 24
        assert config.enc_in == 7
        assert config.dims == [64]
        assert config.depths == [6]
        assert config.heads == [8]
        assert config.stem_ratio == 1

    def test_custom_values(self):
        config = DeformableTSTConfig(
            seq_len=192, pred_len=48, dims=[32, 64], depths=[3, 3],
        )
        assert config.seq_len == 192
        assert len(config.dims) == 2

    def test_to_dict(self):
        config = DeformableTSTConfig()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["stem_ratio"] == 1


# ------------------------------------------------------------------ #
#  Subcomponents
# ------------------------------------------------------------------ #

class TestLayerNormProxy:
    """Test LayerNormProxy for channel-first tensors."""

    def test_output_shape(self):
        B, C, L = 2, 64, 96
        norm = LayerNormProxy(C)
        x = torch.randn(B, C, L)
        out = norm(x)
        assert out.shape == (B, C, L)
        ModelValidator.validate_no_nan_inf(out)


class TestLayerScale:
    """Test learnable per-channel scaling."""

    def test_output_shape(self):
        B, C, L = 2, 64, 96
        ls = LayerScale(C, init_values=1e-5)
        x = torch.randn(B, C, L)
        out = ls(x)
        assert out.shape == (B, C, L)


class TestLPU:
    """Test Local Perception Unit."""

    def test_output_shape(self):
        B, C, L = 2, 64, 96
        lpu = LPU(C, kernel_size=3)
        x = torch.randn(B, C, L)
        out = lpu(x)
        assert out.shape == (B, C, L)
        ModelValidator.validate_no_nan_inf(out)


class TestTransformerMLPWithConv:
    """Test depth-wise convolution MLP."""

    def test_output_shape(self):
        B, C, L = 2, 64, 96
        mlp = TransformerMLPWithConv(C, expansion=4, drop=0.0, local_kernel_size=3)
        x = torch.randn(B, C, L)
        out = mlp(x)
        assert out.shape == (B, C, L)
        ModelValidator.validate_no_nan_inf(out)


class TestStem:
    """Test input stem."""

    def test_stem_ratio_1(self):
        B, L = 2, 96
        stem = Stem(dim=64, stem_ratio=1)
        x = torch.randn(B, 1, L)
        out = stem(x)
        assert out.shape[0] == B
        assert out.shape[1] == 64
        assert out.shape[2] == L

    def test_stem_ratio_2(self):
        B, L = 2, 96
        stem = Stem(dim=64, stem_ratio=2)
        x = torch.randn(B, 1, L)
        out = stem(x)
        assert out.shape[0] == B
        assert out.shape[1] == 64


class TestDAttentionBaseline:
    """Test deformable attention."""

    def test_output_shape(self):
        B, C, L = 2, 64, 96
        attn = DAttentionBaseline(
            q_size=L, kv_size=L,
            n_heads=4, n_head_channels=16,
            n_groups=4, attn_drop=0.0, proj_drop=0.0,
            stride=1, offset_range_factor=0.5,
            use_pe=True, dwc_pe=False, no_off=False,
            fixed_pe=False, ksize=3, log_cpb=False,
        )
        x = torch.randn(B, C, L)
        y, pos, ref = attn(x)
        assert y.shape == (B, C, L)
        ModelValidator.validate_no_nan_inf(y)

    def test_no_offset_mode(self):
        B, C, L = 2, 64, 96
        attn = DAttentionBaseline(
            q_size=L, kv_size=L,
            n_heads=4, n_head_channels=16,
            n_groups=4, attn_drop=0.0, proj_drop=0.0,
            stride=1, offset_range_factor=0.5,
            use_pe=False, dwc_pe=False, no_off=True,
            fixed_pe=False, ksize=3, log_cpb=False,
        )
        x = torch.randn(B, C, L)
        y, pos, ref = attn(x)
        assert y.shape == (B, C, L)


class TestFlattenHead:
    """Test the flatten prediction head."""

    def test_output_shape(self):
        B, M, D, N = 2, 7, 64, 96
        head = FlattenHead(n_vars=M, nf=D * N, target_window=24)
        x = torch.randn(B, M, D, N)
        out = head(x)
        assert out.shape == (B, M, 24)


class TestStage:
    """Test a single processing stage."""

    def test_output_shape(self):
        B, C, L = 2, 64, 96
        stage = Stage(
            fmap_size=L, dim_embed=C, depths=2,
            drop_path_rate=[0.0, 0.0],
            layer_scale_value=1e-5,
            use_pe=True, use_lpu=True, local_kernel_size=3,
            expansion=4, drop=0.0, use_dwc_mlp=True,
            heads=4, attn_drop=0.0, proj_drop=0.0,
            stage_spec="DD", window_size=0, nat_ksize=0,
            ksize=3, stride=1, n_groups=4,
            offset_range_factor=0.5, no_off=False,
            dwc_pe=False, fixed_pe=False, log_cpb=False,
        )
        x = torch.randn(B, C, L)
        out = stage(x)
        assert out.shape == (B, C, L)
        ModelValidator.validate_no_nan_inf(out)


# ------------------------------------------------------------------ #
#  Full model
# ------------------------------------------------------------------ #

class TestDeformableTSTModel:
    """Test DeformableTST end-to-end."""

    @pytest.fixture
    def config(self):
        return DeformableTSTConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            dims=[32], depths=[2], heads=[4],
            stem_ratio=1, expansion=4,
            n_groups=[4], offset_range_factor=[0.5],
            ksize=[3], stride=[1],
            use_pe=[True], dwc_pe=[False], fixed_pe=[False],
            no_off=[False], log_cpb=[False],
            stage_spec=["DD"], window_size=[0], nat_ksize=[0],
            use_lpu=[True], local_kernel_size=[3],
            use_dwc_mlp=[True],
            layer_scale_value=[1e-5],
            drop_path_rate=0.0, dropout=0.0, head_dropout=0.0,
        )

    @pytest.fixture
    def model(self, config):
        return DeformableTST(config)

    def test_init(self, model):
        assert isinstance(model, DeformableTST)
        assert hasattr(model, "stages")
        assert hasattr(model, "head")

    def test_forward_shape(self, model):
        B, L, C = 2, 96, 7
        x = torch.randn(B, L, C)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (B, 24, C)
        ModelValidator.validate_no_nan_inf(out)

    def test_forward_different_batch_sizes(self, model):
        model.eval()
        for bs in [1, 2, 4]:
            x = torch.randn(bs, 96, 7)
            with torch.no_grad():
                out = model(x)
            assert out.shape == (bs, 24, 7)

    def test_parameter_count(self, model):
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_revin_toggle(self):
        config = DeformableTSTConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            dims=[32], depths=[2], heads=[4],
            n_groups=[4], offset_range_factor=[0.5],
            ksize=[3], stride=[1],
            use_pe=[True], dwc_pe=[False], fixed_pe=[False],
            no_off=[False], log_cpb=[False],
            stage_spec=["DD"], window_size=[0], nat_ksize=[0],
            use_lpu=[True], local_kernel_size=[3],
            use_dwc_mlp=[True], layer_scale_value=[1e-5],
            revin=False,
        )
        model = DeformableTST(config)
        model.eval()
        x = torch.randn(2, 96, 7)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 24, 7)

    def test_state_dict_roundtrip(self, config):
        model = DeformableTST(config)
        model.eval()
        x = torch.randn(2, 96, 7)
        with torch.no_grad():
            out_before = model(x)

        reloaded = DeformableTST(config)
        reloaded.load_state_dict(model.state_dict())
        reloaded.eval()
        with torch.no_grad():
            out_after = reloaded(x)

        assert torch.allclose(out_before, out_after, atol=1e-6, rtol=1e-5)


class TestDeformableTSTTrainStep:
    """Test training step."""

    @pytest.fixture
    def setup(self):
        config = DeformableTSTConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            dims=[32], depths=[2], heads=[4],
            stem_ratio=1, expansion=4,
            n_groups=[4], offset_range_factor=[0.5],
            ksize=[3], stride=[1],
            use_pe=[True], dwc_pe=[False], fixed_pe=[False],
            no_off=[False], log_cpb=[False],
            stage_spec=["DD"], window_size=[0], nat_ksize=[0],
            use_lpu=[True], local_kernel_size=[3],
            use_dwc_mlp=[True], layer_scale_value=[1e-5],
            drop_path_rate=0.0, dropout=0.0, head_dropout=0.0,
        )
        model = DeformableTST(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    def test_train_step(self, setup):
        model, optimizer, loss_fn = setup
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, pred_len=24, n_features=7,
        )
        loss = model.train_step(batch, optimizer, loss_fn, device="cpu")
        assert isinstance(loss, float)
        assert loss > 0

    def test_train_step_updates_params(self, setup):
        model, optimizer, loss_fn = setup
        initial = [p.clone() for p in model.parameters()]
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, pred_len=24, n_features=7,
        )
        model.train_step(batch, optimizer, loss_fn, device="cpu")
        changed = any(
            not torch.allclose(i, c)
            for i, c in zip(initial, model.parameters())
        )
        assert changed


class TestDeformableTSTEvalStep:
    """Test evaluation step."""

    @pytest.fixture
    def setup(self):
        config = DeformableTSTConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            dims=[32], depths=[2], heads=[4],
            stem_ratio=1, expansion=4,
            n_groups=[4], offset_range_factor=[0.5],
            ksize=[3], stride=[1],
            use_pe=[True], dwc_pe=[False], fixed_pe=[False],
            no_off=[False], log_cpb=[False],
            stage_spec=["DD"], window_size=[0], nat_ksize=[0],
            use_lpu=[True], local_kernel_size=[3],
            use_dwc_mlp=[True], layer_scale_value=[1e-5],
            drop_path_rate=0.0, dropout=0.0, head_dropout=0.0,
        )
        model = DeformableTST(config)
        loss_fn = nn.MSELoss()
        return model, loss_fn

    def test_eval_step(self, setup):
        model, loss_fn = setup
        model.eval()
        batch = DataGenerator.generate_dummy_data(
            batch_size=2, seq_len=96, pred_len=24, n_features=7,
        )
        loss, metrics = model.eval_step(batch, loss_fn, device="cpu")
        assert isinstance(loss, float)
        assert "mse" in metrics
        assert "mae" in metrics


class TestDeformableTSTNumericalStability:
    """Test numerical stability."""

    @pytest.fixture
    def model(self):
        config = DeformableTSTConfig(
            seq_len=96, pred_len=24,
            enc_in=7, c_out=7,
            dims=[32], depths=[2], heads=[4],
            stem_ratio=1, expansion=4,
            n_groups=[4], offset_range_factor=[0.5],
            ksize=[3], stride=[1],
            use_pe=[True], dwc_pe=[False], fixed_pe=[False],
            no_off=[False], log_cpb=[False],
            stage_spec=["DD"], window_size=[0], nat_ksize=[0],
            use_lpu=[True], local_kernel_size=[3],
            use_dwc_mlp=[True], layer_scale_value=[1e-5],
            drop_path_rate=0.0, dropout=0.0, head_dropout=0.0,
        )
        return DeformableTST(config)

    def test_no_nan_output(self, model):
        model.eval()
        x = torch.randn(2, 96, 7)
        with torch.no_grad():
            out = model(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_extreme_values(self, model):
        model.eval()
        x = torch.randn(2, 96, 7) * 100.0
        with torch.no_grad():
            out = model(x)
        assert not torch.isnan(out).any()
