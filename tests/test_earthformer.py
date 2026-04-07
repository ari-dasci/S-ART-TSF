"""Unit tests for Earthformer model (dual 1D / 3D mode)."""

import pytest
import torch
import torch.nn as nn

from src.models.earthformer import (
    Earthformer,
    EarthformerConfig,
    # 3D modules
    PosEmbed,
    PatchMerging3D,
    Upsample3DLayer,
    InitialEncoder,
    FinalDecoder,
    CuboidSelfAttentionLayer,
    CuboidCrossAttentionLayer,
    cuboid_reorder,
    cuboid_reorder_reverse,
    StackCuboidSelfAttentionBlock,
    CuboidTransformerEncoder,
    StackCuboidCrossAttentionBlock,
    CuboidTransformerDecoder,
    # 1D modules
    PosEmbed1D,
    PatchMerging1D,
    Upsample1DLayer,
    InitialEncoder1D,
    FinalDecoder1D,
    WindowSelfAttentionLayer,
    WindowCrossAttentionLayer,
    window_reorder,
    window_reorder_reverse,
    StackWindowSelfAttentionBlock,
    WindowTransformerEncoder,
    StackWindowCrossAttentionBlock,
    WindowTransformerDecoder,
    # Shared
    PositionwiseFFN,
)
from tests.test_utils import ModelValidator


# ====================================================================
# Config
# ====================================================================

class TestEarthformerConfig:
    """Test EarthformerConfig."""

    def test_config_defaults(self):
        """Test default config values."""
        cfg = EarthformerConfig()
        assert cfg.seq_len == 96
        assert cfg.pred_len == 96
        assert cfg.enc_in == 7
        assert cfg.c_out == 7
        assert cfg.data_mode == "auto"
        assert cfg.input_height == 1
        assert cfg.input_width == 1
        assert cfg.base_units == 64
        assert cfg.num_blocks == 2
        assert cfg.num_heads == 4
        assert cfg.window_size == 4
        assert cfg.attn_drop == pytest.approx(0.0)
        assert cfg.proj_drop == pytest.approx(0.0)
        assert cfg.ffn_drop == pytest.approx(0.0)
        assert cfg.activation == "leaky"
        assert cfg.padding_type == "nearest"
        assert cfg.pos_embed_type == "t+h+w"

    def test_config_custom(self):
        """Test custom config values."""
        cfg = EarthformerConfig(
            seq_len=48,
            pred_len=12,
            enc_in=3,
            c_out=1,
            base_units=32,
            num_heads=2,
            num_blocks=3,
            data_mode="1d",
        )
        assert cfg.seq_len == 48
        assert cfg.pred_len == 12
        assert cfg.enc_in == 3
        assert cfg.c_out == 1
        assert cfg.base_units == 32
        assert cfg.num_blocks == 3
        assert cfg.data_mode == "1d"

    def test_to_dict(self):
        """Test to_dict returns all keys."""
        cfg = EarthformerConfig(seq_len=32, pred_len=16, enc_in=5, c_out=5)
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert d["seq_len"] == 32
        assert d["pred_len"] == 16
        assert d["enc_in"] == 5
        for key in [
            "seq_len", "pred_len", "enc_in", "c_out",
            "data_mode", "base_units", "num_heads",
            "window_size", "cuboid_size", "num_blocks",
        ]:
            assert key in d, f"Missing '{key}'"

    def test_from_dict(self):
        """Test creating config from dict."""
        d = dict(seq_len=24, pred_len=12, enc_in=3, c_out=3)
        cfg = EarthformerConfig(**d)
        assert cfg.seq_len == 24
        assert cfg.enc_in == 3

    def test_auto_mode_1d(self):
        """Test auto mode resolves to 1d when H=W=1."""
        cfg = EarthformerConfig(input_height=1, input_width=1)
        assert cfg.data_mode == "auto"
        # The model decides at build time

    def test_auto_mode_3d(self):
        """Test auto mode resolves to 3d when H,W > 1."""
        cfg = EarthformerConfig(input_height=8, input_width=8)
        assert cfg.data_mode == "auto"


# ====================================================================
# 3D Embed modules
# ====================================================================

class TestPosEmbed:
    """Test PosEmbed (3D)."""

    def test_t_h_w_shape(self):
        embed = PosEmbed(embed_dim=16, maxT=4, maxH=8, maxW=8, typ="t+h+w")
        x = torch.randn(2, 4, 8, 8, 16)
        assert embed(x).shape == x.shape

    def test_t_hw_shape(self):
        embed = PosEmbed(embed_dim=16, maxT=4, maxH=8, maxW=8, typ="t+hw")
        x = torch.randn(2, 4, 8, 8, 16)
        assert embed(x).shape == x.shape

    def test_gradient_flows(self):
        embed = PosEmbed(embed_dim=16, maxT=4, maxH=4, maxW=4, typ="t+h+w")
        x = torch.randn(1, 4, 4, 4, 16, requires_grad=True)
        embed(x).sum().backward()
        assert x.grad is not None


class TestPatchMerging3D:
    """Test PatchMerging3D."""

    def test_output_shape(self):
        pm = PatchMerging3D(dim=8, downsample=(1, 2, 2), out_dim=16)
        x = torch.randn(2, 4, 8, 8, 8)
        assert pm(x).shape == (2, 4, 4, 4, 16)

    def test_get_out_shape(self):
        pm = PatchMerging3D(dim=8, downsample=(1, 2, 2), out_dim=16)
        assert pm.get_out_shape((4, 8, 8, 8)) == (4, 4, 4, 16)

    def test_padding(self):
        pm = PatchMerging3D(dim=8, downsample=(1, 2, 2), out_dim=16)
        x = torch.randn(2, 4, 7, 7, 8)
        y = pm(x)
        assert y.shape[0] == 2 and y.shape[-1] == 16

    def test_temporal_downsample(self):
        pm = PatchMerging3D(dim=8, downsample=(2, 2, 2), out_dim=32)
        x = torch.randn(2, 4, 8, 8, 8)
        assert pm(x).shape == (2, 2, 4, 4, 32)


class TestUpsample3DLayer:
    """Test Upsample3DLayer."""

    def test_spatial_upsample(self):
        up = Upsample3DLayer(dim=16, out_dim=8, target_size=(4, 8, 8))
        x = torch.randn(2, 4, 4, 4, 16)
        assert up(x).shape == (2, 4, 8, 8, 8)

    def test_temporal_upsample(self):
        up = Upsample3DLayer(dim=16, out_dim=8, target_size=(8, 8, 8),
                             temporal_upsample=True)
        x = torch.randn(2, 4, 4, 4, 16)
        assert up(x).shape == (2, 8, 8, 8, 8)


class TestInitialEncoder:
    """Test InitialEncoder (3D)."""

    def test_no_downsample(self):
        enc = InitialEncoder(dim=1, out_dim=16, downsample_scale=1,
                             num_conv_layers=2, activation="leaky")
        x = torch.randn(2, 4, 8, 8, 1)
        assert enc(x).shape == (2, 4, 8, 8, 16)

    def test_with_downsample(self):
        enc = InitialEncoder(dim=1, out_dim=16, downsample_scale=2,
                             num_conv_layers=2, activation="leaky")
        x = torch.randn(2, 4, 8, 8, 1)
        assert enc(x).shape == (2, 4, 4, 4, 16)


class TestFinalDecoder:
    """Test FinalDecoder (3D)."""

    def test_output_shape(self):
        dec = FinalDecoder(target_thw=(4, 8, 8), dim=16, num_conv_layers=2)
        x = torch.randn(2, 4, 8, 8, 16)
        assert dec(x).shape == (2, 4, 8, 8, 16)

    def test_upsample(self):
        dec = FinalDecoder(target_thw=(4, 8, 8), dim=16, num_conv_layers=1)
        x = torch.randn(2, 4, 4, 4, 16)
        assert dec(x).shape == (2, 4, 8, 8, 16)


# ====================================================================
# 1D Embed modules
# ====================================================================

class TestPosEmbed1D:
    """Test PosEmbed1D."""

    def test_shape(self):
        embed = PosEmbed1D(embed_dim=16, maxT=32)
        x = torch.randn(2, 32, 16)
        assert embed(x).shape == x.shape

    def test_gradient_flows(self):
        embed = PosEmbed1D(embed_dim=16, maxT=16)
        x = torch.randn(1, 16, 16, requires_grad=True)
        embed(x).sum().backward()
        assert x.grad is not None


class TestPatchMerging1D:
    """Test PatchMerging1D."""

    def test_output_shape(self):
        pm = PatchMerging1D(dim=8, downsample=2, out_dim=16)
        x = torch.randn(2, 32, 8)
        assert pm(x).shape == (2, 16, 16)

    def test_get_out_shape(self):
        pm = PatchMerging1D(dim=8, downsample=2, out_dim=16)
        assert pm.get_out_shape((32, 8)) == (16, 16)

    def test_padding(self):
        pm = PatchMerging1D(dim=8, downsample=4, out_dim=16)
        x = torch.randn(2, 13, 8)  # not divisible by 4
        y = pm(x)
        assert y.shape[0] == 2 and y.shape[-1] == 16


class TestUpsample1DLayer:
    """Test Upsample1DLayer."""

    def test_output_shape(self):
        up = Upsample1DLayer(dim=16, out_dim=8, target_len=32)
        x = torch.randn(2, 16, 16)
        assert up(x).shape == (2, 32, 8)


class TestInitialEncoder1D:
    """Test InitialEncoder1D."""

    def test_no_downsample(self):
        enc = InitialEncoder1D(dim=7, out_dim=16, downsample_scale=1,
                               num_conv_layers=2)
        x = torch.randn(2, 32, 7)
        assert enc(x).shape == (2, 32, 16)

    def test_with_downsample(self):
        enc = InitialEncoder1D(dim=7, out_dim=16, downsample_scale=2,
                               num_conv_layers=2)
        x = torch.randn(2, 32, 7)
        assert enc(x).shape == (2, 16, 16)


class TestFinalDecoder1D:
    """Test FinalDecoder1D."""

    def test_output_shape(self):
        dec = FinalDecoder1D(target_len=32, dim=16, num_conv_layers=2)
        x = torch.randn(2, 32, 16)
        assert dec(x).shape == (2, 32, 16)

    def test_upsample(self):
        dec = FinalDecoder1D(target_len=32, dim=16, num_conv_layers=1)
        x = torch.randn(2, 16, 16)
        assert dec(x).shape == (2, 32, 16)


# ====================================================================
# 3D Attention
# ====================================================================

class TestCuboidReorder:
    """Test cuboid_reorder and cuboid_reorder_reverse."""

    def test_basic_shape(self):
        x = torch.randn(2, 4, 8, 8, 16)
        y, info = cuboid_reorder(x, (2, 4, 4))
        # num_cuboids = (4/2)*(8/4)*(8/4) = 2*2*2 = 8
        # cuboid_vol = 2*4*4 = 32
        assert y.shape == (2, 8, 32, 16)

    def test_reorder_reverse_identity(self):
        x = torch.randn(2, 4, 8, 8, 16)
        y, info = cuboid_reorder(x, (2, 4, 4))
        x_rec = cuboid_reorder_reverse(y, (2, 4, 4), (4, 8, 8), info)
        assert torch.allclose(x, x_rec)

    def test_single_cuboid(self):
        x = torch.randn(2, 4, 8, 8, 16)
        y, info = cuboid_reorder(x, (4, 8, 8))
        assert y.shape == (2, 1, 4 * 8 * 8, 16)


class TestCuboidSelfAttentionLayer:
    """Test CuboidSelfAttentionLayer."""

    def test_output_shape(self):
        layer = CuboidSelfAttentionLayer(dim=16, cuboid_size=(2, 4, 4),
                                          num_heads=2)
        x = torch.randn(2, 4, 8, 8, 16)
        assert layer(x).shape == x.shape

    def test_gradient_flows(self):
        layer = CuboidSelfAttentionLayer(dim=16, cuboid_size=(2, 4, 4),
                                          num_heads=2)
        x = torch.randn(1, 4, 8, 8, 16, requires_grad=True)
        layer(x).sum().backward()
        assert x.grad is not None


class TestCuboidCrossAttentionLayer:
    """Test CuboidCrossAttentionLayer."""

    def test_output_shape(self):
        layer = CuboidCrossAttentionLayer(dim=16, cuboid_size=(2, 4, 4),
                                           num_heads=2)
        x = torch.randn(2, 4, 8, 8, 16)
        mem = torch.randn(2, 4, 8, 8, 16)
        assert layer(x, mem).shape == x.shape

    def test_different_temporal(self):
        layer = CuboidCrossAttentionLayer(dim=16, cuboid_size=(2, 4, 4),
                                           num_heads=2)
        x = torch.randn(2, 6, 8, 8, 16)
        mem = torch.randn(2, 4, 8, 8, 16)
        assert layer(x, mem).shape == x.shape

    def test_gradient_flows(self):
        layer = CuboidCrossAttentionLayer(dim=16, cuboid_size=(2, 4, 4),
                                           num_heads=2)
        x = torch.randn(1, 4, 8, 8, 16, requires_grad=True)
        mem = torch.randn(1, 4, 8, 8, 16)
        layer(x, mem).sum().backward()
        assert x.grad is not None


# ====================================================================
# 1D Attention
# ====================================================================

class TestWindowReorder:
    """Test window_reorder and window_reorder_reverse."""

    def test_basic_shape(self):
        x = torch.randn(2, 32, 16)
        y, (T_p, N_w) = window_reorder(x, 4)
        assert y.shape == (2, 8, 4, 16)  # 32/4 = 8 windows

    def test_reorder_reverse_identity(self):
        x = torch.randn(2, 32, 16)
        y, info = window_reorder(x, 4)
        x_rec = window_reorder_reverse(y, 32)
        assert torch.allclose(x, x_rec)

    def test_padding(self):
        x = torch.randn(2, 13, 16)  # 13 not divisible by 4
        y, (T_p, N_w) = window_reorder(x, 4)
        assert T_p == 16  # padded to 16
        assert N_w == 4


class TestWindowSelfAttentionLayer:
    """Test WindowSelfAttentionLayer."""

    def test_output_shape(self):
        layer = WindowSelfAttentionLayer(dim=16, window_size=4, num_heads=2)
        x = torch.randn(2, 32, 16)
        assert layer(x).shape == x.shape

    def test_gradient_flows(self):
        layer = WindowSelfAttentionLayer(dim=16, window_size=4, num_heads=2)
        x = torch.randn(1, 32, 16, requires_grad=True)
        layer(x).sum().backward()
        assert x.grad is not None


class TestWindowCrossAttentionLayer:
    """Test WindowCrossAttentionLayer."""

    def test_output_shape(self):
        layer = WindowCrossAttentionLayer(dim=16, window_size=4, num_heads=2)
        x = torch.randn(2, 32, 16)
        mem = torch.randn(2, 32, 16)
        assert layer(x, mem).shape == x.shape

    def test_different_lengths(self):
        layer = WindowCrossAttentionLayer(dim=16, window_size=4, num_heads=2)
        x = torch.randn(2, 24, 16)
        mem = torch.randn(2, 48, 16)
        assert layer(x, mem).shape == x.shape

    def test_gradient_flows(self):
        layer = WindowCrossAttentionLayer(dim=16, window_size=4, num_heads=2)
        x = torch.randn(1, 16, 16, requires_grad=True)
        mem = torch.randn(1, 16, 16)
        layer(x, mem).sum().backward()
        assert x.grad is not None


# ====================================================================
# Shared — PositionwiseFFN
# ====================================================================

class TestPositionwiseFFN:
    """Test PositionwiseFFN."""

    def test_output_shape(self):
        ffn = PositionwiseFFN(units=16, hidden_size=64)
        x = torch.randn(2, 10, 16)
        assert ffn(x).shape == x.shape

    def test_gated_proj(self):
        ffn = PositionwiseFFN(units=16, hidden_size=64, gated_proj=True)
        x = torch.randn(2, 10, 16)
        assert ffn(x).shape == x.shape

    def test_pre_norm(self):
        ffn = PositionwiseFFN(units=16, hidden_size=64, pre_norm=True)
        x = torch.randn(2, 10, 16)
        assert ffn(x).shape == x.shape


# ====================================================================
# 3D Encoder blocks
# ====================================================================

class TestStackCuboidSelfAttentionBlock:
    """Test StackCuboidSelfAttentionBlock."""

    def test_output_shape(self):
        block = StackCuboidSelfAttentionBlock(
            dim=16, depth=1, num_attn=1,
            block_cuboid_size=[(2, 4, 4)], num_heads=2,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        assert block(x).shape == x.shape

    def test_without_inter_ffn(self):
        block = StackCuboidSelfAttentionBlock(
            dim=16, depth=1, num_attn=1,
            block_cuboid_size=[(2, 4, 4)], num_heads=2,
            use_inter_ffn=False,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        assert block(x).shape == x.shape

    def test_depth_2(self):
        block = StackCuboidSelfAttentionBlock(
            dim=16, depth=2, num_attn=1,
            block_cuboid_size=[(2, 4, 4)], num_heads=2,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        assert block(x).shape == x.shape


class TestCuboidTransformerEncoder:
    """Test CuboidTransformerEncoder."""

    def _make(self, **kw):
        defaults = dict(
            input_shape=(4, 8, 8, 16), base_units=16,
            depth=[1, 1], downsample=2,
            block_cuboid_size=[(2, 4, 4)], num_heads=2,
        )
        defaults.update(kw)
        return CuboidTransformerEncoder(**defaults)

    def test_output_count(self):
        enc = self._make()
        x = torch.randn(2, 4, 8, 8, 16)
        assert len(enc(x)) == 2

    def test_mem_shapes(self):
        enc = self._make()
        shapes = enc.get_mem_shapes()
        assert shapes[0] == (4, 8, 8, 16)
        assert shapes[1][1] == 4 and shapes[1][2] == 4

    def test_single_block(self):
        enc = self._make(depth=[1])
        x = torch.randn(2, 4, 8, 8, 16)
        mem = enc(x)
        assert len(mem) == 1 and mem[0].shape == x.shape


# ====================================================================
# 3D Decoder blocks
# ====================================================================

class TestStackCuboidCrossAttentionBlock:
    """Test StackCuboidCrossAttentionBlock."""

    def test_output_shape(self):
        block = StackCuboidCrossAttentionBlock(
            dim=16, depth=1, num_attn=1,
            block_cuboid_size=[(2, 4, 4)], num_heads=2,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        mem = torch.randn(2, 4, 8, 8, 16)
        assert block(x, mem).shape == x.shape

    def test_without_inter_ffn(self):
        block = StackCuboidCrossAttentionBlock(
            dim=16, depth=1, num_attn=1,
            block_cuboid_size=[(2, 4, 4)], num_heads=2,
            use_inter_ffn=False,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        mem = torch.randn(2, 4, 8, 8, 16)
        assert block(x, mem).shape == x.shape


class TestCuboidTransformerDecoder:
    """Test CuboidTransformerDecoder."""

    def test_output_shape(self):
        mem_shapes = [(4, 8, 8, 16), (4, 4, 4, 32)]
        dec = CuboidTransformerDecoder(
            target_temporal_length=4,
            mem_shapes=mem_shapes,
            depth=[1, 1],
            block_cuboid_size=[(2, 4, 4)],
            num_heads=2,
        )
        z = torch.randn(2, 4, 4, 4, 32)
        mem_l = [torch.randn(2, 4, 8, 8, 16), torch.randn(2, 4, 4, 4, 32)]
        y = dec(z, mem_l)
        assert y.shape[0] == 2 and y.shape[1] == 4


# ====================================================================
# 1D Encoder blocks
# ====================================================================

class TestStackWindowSelfAttentionBlock:
    """Test StackWindowSelfAttentionBlock."""

    def test_output_shape(self):
        block = StackWindowSelfAttentionBlock(
            dim=16, depth=1, num_attn=1,
            window_sizes=[4], num_heads=2,
        )
        x = torch.randn(2, 32, 16)
        assert block(x).shape == x.shape

    def test_without_inter_ffn(self):
        block = StackWindowSelfAttentionBlock(
            dim=16, depth=1, num_attn=1,
            window_sizes=[4], num_heads=2,
            use_inter_ffn=False,
        )
        x = torch.randn(2, 32, 16)
        assert block(x).shape == x.shape

    def test_depth_2(self):
        block = StackWindowSelfAttentionBlock(
            dim=16, depth=2, num_attn=1,
            window_sizes=[4], num_heads=2,
        )
        x = torch.randn(2, 32, 16)
        assert block(x).shape == x.shape


class TestWindowTransformerEncoder:
    """Test WindowTransformerEncoder."""

    def _make(self, **kw):
        defaults = dict(
            input_shape=(32, 16), base_units=16,
            depth=[1, 1], downsample=2,
            window_sizes=[4], num_heads=2,
        )
        defaults.update(kw)
        return WindowTransformerEncoder(**defaults)

    def test_output_count(self):
        enc = self._make()
        x = torch.randn(2, 32, 16)
        assert len(enc(x)) == 2

    def test_mem_shapes(self):
        enc = self._make()
        shapes = enc.get_mem_shapes()
        assert shapes[0] == (32, 16)
        assert shapes[1][0] == 16  # downsampled T

    def test_single_block(self):
        enc = self._make(depth=[1])
        x = torch.randn(2, 32, 16)
        mem = enc(x)
        assert len(mem) == 1 and mem[0].shape == x.shape


# ====================================================================
# 1D Decoder blocks
# ====================================================================

class TestStackWindowCrossAttentionBlock:
    """Test StackWindowCrossAttentionBlock."""

    def test_output_shape(self):
        block = StackWindowCrossAttentionBlock(
            dim=16, depth=1, num_attn=1,
            window_sizes=[4], num_heads=2,
        )
        x = torch.randn(2, 32, 16)
        mem = torch.randn(2, 32, 16)
        assert block(x, mem).shape == x.shape

    def test_without_inter_ffn(self):
        block = StackWindowCrossAttentionBlock(
            dim=16, depth=1, num_attn=1,
            window_sizes=[4], num_heads=2,
            use_inter_ffn=False,
        )
        x = torch.randn(2, 32, 16)
        mem = torch.randn(2, 32, 16)
        assert block(x, mem).shape == x.shape


class TestWindowTransformerDecoder:
    """Test WindowTransformerDecoder."""

    def test_output_shape(self):
        mem_shapes = [(32, 16), (16, 32)]
        dec = WindowTransformerDecoder(
            target_len=32,
            mem_shapes=mem_shapes,
            depth=[1, 1],
            window_sizes=[4],
            num_heads=2,
        )
        z = torch.randn(2, 16, 32)
        mem_l = [torch.randn(2, 32, 16), torch.randn(2, 16, 32)]
        y = dec(z, mem_l)
        assert y.shape[0] == 2


# ====================================================================
# Full model — 1D mode
# ====================================================================

class TestEarthformer1D:
    """Test Earthformer in 1-D mode."""

    @staticmethod
    def _make(**kw):
        defaults = dict(
            seq_len=32, pred_len=16, enc_in=7, c_out=7,
            data_mode="1d", base_units=16, num_heads=2,
            num_blocks=2, window_size=4,
            downsample_scale_1d=2, num_conv_layers=1,
        )
        defaults.update(kw)
        return Earthformer(EarthformerConfig(**defaults))

    def test_forward_shape(self):
        model = self._make()
        x = torch.randn(2, 32, 7)
        assert model(x).shape == (2, 16, 7)

    def test_different_io_channels(self):
        model = self._make(enc_in=3, c_out=1)
        x = torch.randn(2, 32, 3)
        assert model(x).shape == (2, 16, 1)

    def test_different_temporal(self):
        model = self._make(seq_len=48, pred_len=12)
        x = torch.randn(2, 48, 7)
        assert model(x).shape == (2, 12, 7)

    def test_train_step(self):
        model = self._make()
        batch = {"x": torch.randn(2, 32, 7), "y": torch.randn(2, 16, 7)}
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        loss = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss, float) and loss > 0

    def test_eval_step(self):
        model = self._make()
        batch = {"x": torch.randn(2, 32, 7), "y": torch.randn(2, 16, 7)}
        loss_fn = nn.MSELoss()
        loss, metrics = model.eval_step(batch, loss_fn)
        assert isinstance(loss, float)
        assert "predictions" in metrics
        assert metrics["predictions"].shape == (2, 16, 7)

    def test_repr(self):
        model = self._make()
        r = repr(model)
        assert "Earthformer" in r
        assert "base_units=16" in r

    def test_get_config(self):
        model = self._make()
        cfg = model.get_config()
        assert isinstance(cfg, dict)
        assert cfg["base_units"] == 16

    def test_batch_size_1(self):
        model = self._make()
        x = torch.randn(1, 32, 7)
        assert model(x).shape == (1, 16, 7)

    def test_large_batch(self):
        model = self._make()
        x = torch.randn(8, 32, 7)
        assert model(x).shape == (8, 16, 7)

    def test_parameter_count(self):
        model = self._make()
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert total > 0

    def test_deterministic_eval(self):
        model = self._make()
        model.eval()
        x = torch.randn(2, 32, 7)
        assert torch.allclose(model(x), model(x))

    def test_multiple_train_steps(self):
        model = self._make()
        batch = {"x": torch.randn(2, 32, 7), "y": torch.randn(2, 16, 7)}
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        losses = [model.train_step(batch, optimizer, loss_fn) for _ in range(3)]
        assert losses[-1] < losses[0] * 10

    def test_no_nan_inf(self):
        model = self._make()
        model.eval()
        x = torch.randn(2, 32, 7)
        ModelValidator.validate_no_nan_inf(model(x), "1D output")

    def test_auto_mode_resolves_1d(self):
        """Auto mode with H=W=1 should resolve to 1d."""
        model = Earthformer(EarthformerConfig(
            seq_len=32, pred_len=16, enc_in=7, c_out=7,
            input_height=1, input_width=1, data_mode="auto",
            base_units=16, num_heads=2, num_blocks=1,
            num_conv_layers=1, downsample_scale_1d=1,
        ))
        assert model.mode == "1d"
        x = torch.randn(2, 32, 7)
        assert model(x).shape == (2, 16, 7)


# ====================================================================
# Full model — 3D mode
# ====================================================================

class TestEarthformer3D:
    """Test Earthformer in 3-D mode."""

    @staticmethod
    def _make(**kw):
        defaults = dict(
            seq_len=4, pred_len=4, enc_in=1, c_out=1,
            input_height=8, input_width=8,
            data_mode="3d", base_units=16, num_heads=2,
            cuboid_size=(2, 4, 4), cross_cuboid_size=(2, 4, 4),
            downsample_scale_3d=(1, 1, 1), num_conv_layers=1,
            num_blocks=1,
        )
        defaults.update(kw)
        return Earthformer(EarthformerConfig(**defaults))

    def test_forward_shape(self):
        model = self._make()
        x = torch.randn(2, 4, 8, 8, 1)
        assert model(x).shape == (2, 4, 8, 8, 1)

    def test_different_io_channels(self):
        model = self._make(enc_in=3, c_out=1)
        x = torch.randn(2, 4, 8, 8, 3)
        assert model(x).shape == (2, 4, 8, 8, 1)

    def test_different_temporal(self):
        model = self._make(seq_len=6, pred_len=4, enc_in=1, c_out=1)
        x = torch.randn(2, 6, 8, 8, 1)
        assert model(x).shape == (2, 4, 8, 8, 1)

    def test_with_spatial_downsample(self):
        model = self._make(
            downsample_scale_3d=(1, 2, 2), num_blocks=2,
        )
        x = torch.randn(2, 4, 8, 8, 1)
        assert model(x).shape == (2, 4, 8, 8, 1)

    def test_train_step(self):
        model = self._make()
        batch = {
            "x": torch.randn(2, 4, 8, 8, 1),
            "y": torch.randn(2, 4, 8, 8, 1),
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        loss = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss, float) and loss > 0

    def test_eval_step(self):
        model = self._make()
        batch = {
            "x": torch.randn(2, 4, 8, 8, 1),
            "y": torch.randn(2, 4, 8, 8, 1),
        }
        loss_fn = nn.MSELoss()
        loss, metrics = model.eval_step(batch, loss_fn)
        assert isinstance(loss, float)
        assert "predictions" in metrics
        assert metrics["predictions"].shape == (2, 4, 8, 8, 1)

    def test_repr(self):
        model = self._make()
        r = repr(model)
        assert "Earthformer" in r

    def test_batch_size_1(self):
        model = self._make()
        x = torch.randn(1, 4, 8, 8, 1)
        assert model(x).shape == (1, 4, 8, 8, 1)

    def test_parameter_count(self):
        model = self._make()
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert total > 0

    def test_deterministic_eval(self):
        model = self._make()
        model.eval()
        x = torch.randn(2, 4, 8, 8, 1)
        assert torch.allclose(model(x), model(x))

    def test_no_nan_inf(self):
        model = self._make()
        model.eval()
        x = torch.randn(2, 4, 8, 8, 1)
        ModelValidator.validate_no_nan_inf(model(x), "3D output")

    def test_auto_mode_resolves_3d(self):
        """Auto mode with H,W > 1 should resolve to 3d."""
        model = Earthformer(EarthformerConfig(
            seq_len=4, pred_len=4, enc_in=1, c_out=1,
            input_height=8, input_width=8, data_mode="auto",
            base_units=16, num_heads=2, num_blocks=1,
            cuboid_size=(2, 4, 4), cross_cuboid_size=(2, 4, 4),
            downsample_scale_3d=(1, 1, 1), num_conv_layers=1,
        ))
        assert model.mode == "3d"
        x = torch.randn(2, 4, 8, 8, 1)
        assert model(x).shape == (2, 4, 8, 8, 1)


# ====================================================================
# Validation
# ====================================================================

class TestModelValidator:
    """Test model with ModelValidator utilities."""

    @staticmethod
    def _make_1d():
        cfg = EarthformerConfig(
            seq_len=32, pred_len=16, enc_in=7, c_out=7,
            data_mode="1d", base_units=16, num_heads=2,
            num_blocks=1, num_conv_layers=1,
            downsample_scale_1d=1,
        )
        return Earthformer(cfg)

    @staticmethod
    def _make_3d():
        cfg = EarthformerConfig(
            seq_len=4, pred_len=4, enc_in=1, c_out=1,
            input_height=8, input_width=8,
            data_mode="3d", base_units=16, num_heads=2,
            num_blocks=1, num_conv_layers=1,
            cuboid_size=(2, 4, 4), cross_cuboid_size=(2, 4, 4),
            downsample_scale_3d=(1, 1, 1),
        )
        return Earthformer(cfg)

    def test_validate_output_shape_1d(self):
        model = self._make_1d()
        model.eval()
        x = torch.randn(2, 32, 7)
        y = model(x)
        ModelValidator.validate_output_shape(y, (2, 16, 7))

    def test_validate_output_shape_3d(self):
        model = self._make_3d()
        model.eval()
        x = torch.randn(2, 4, 8, 8, 1)
        y = model(x)
        ModelValidator.validate_output_shape(y, (2, 4, 8, 8, 1))

    def test_validate_no_nan_inf_1d(self):
        model = self._make_1d()
        model.eval()
        ModelValidator.validate_no_nan_inf(
            model(torch.randn(2, 32, 7)), "1D"
        )

    def test_validate_no_nan_inf_3d(self):
        model = self._make_3d()
        model.eval()
        ModelValidator.validate_no_nan_inf(
            model(torch.randn(2, 4, 8, 8, 1)), "3D"
        )

    def test_validate_gradients_1d(self):
        model = self._make_1d()
        ModelValidator.validate_gradients(model)

    def test_validate_gradients_3d(self):
        model = self._make_3d()
        ModelValidator.validate_gradients(model)

    def test_validate_config_missing_key(self):
        from src.interfaces.base_model import BaseTransformerModel
        with pytest.raises(ValueError, match="Missing required parameter"):
            BaseTransformerModel.__init__(
                Earthformer.__new__(Earthformer),
                {"pred_len": 16, "enc_in": 7, "c_out": 7},
            )

    def test_validate_config_all_keys_present(self):
        model = self._make_1d()
        cfg = model.get_config()
        for key in ["seq_len", "pred_len", "enc_in", "c_out"]:
            assert key in cfg, f"Missing '{key}'"
