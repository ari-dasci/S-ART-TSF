"""Unit tests for Earthformer model."""

import pytest
import torch
import torch.nn as nn

from src.models.earthformer import (
    Earthformer,
    EarthformerConfig,
    PosEmbed,
    PatchMerging3D,
    Upsample3DLayer,
    InitialEncoder,
    FinalDecoder,
    CuboidSelfAttentionLayer,
    CuboidCrossAttentionLayer,
    cuboid_reorder,
    cuboid_reorder_reverse,
    PositionwiseFFN,
    StackCuboidSelfAttentionBlock,
    CuboidTransformerEncoder,
    StackCuboidCrossAttentionBlock,
    CuboidTransformerDecoder,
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
        assert cfg.input_shape == (10, 8, 8, 1)
        assert cfg.target_shape == (10, 8, 8, 1)
        assert cfg.base_units == 64
        assert cfg.num_heads == 4
        assert cfg.attn_drop == pytest.approx(0.0)
        assert cfg.proj_drop == pytest.approx(0.0)
        assert cfg.ffn_drop == pytest.approx(0.0)
        assert cfg.ffn_activation == "leaky"
        assert cfg.gated_ffn is False
        assert cfg.norm_layer == "layer_norm"
        assert cfg.padding_type == "ignore"
        assert cfg.pos_embed_type == "t+h+w"
        assert cfg.use_relative_pos is True
        assert cfg.downsample == 2
        assert cfg.z_init_method == "nearest_interp"

    def test_config_custom(self):
        """Test custom config values."""
        cfg = EarthformerConfig(
            input_shape=(6, 16, 16, 3),
            target_shape=(6, 16, 16, 3),
            base_units=128,
            num_heads=8,
            enc_depth=[2, 2],
            z_init_method="zeros",
        )
        assert cfg.input_shape == (6, 16, 16, 3)
        assert cfg.base_units == 128
        assert cfg.num_heads == 8
        assert cfg.enc_depth == [2, 2]
        assert cfg.z_init_method == "zeros"

    def test_to_dict(self):
        """Test to_dict returns all keys."""
        cfg = EarthformerConfig(
            input_shape=(4, 8, 8, 1),
            target_shape=(4, 8, 8, 1),
            base_units=32,
        )
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert d["input_shape"] == (4, 8, 8, 1)
        assert d["base_units"] == 32
        assert "enc_depth" in d
        assert "dec_depth" in d
        assert "z_init_method" in d

    def test_to_dict_round_trip(self):
        """Test all expected keys present in to_dict."""
        cfg = EarthformerConfig(
            input_shape=(4, 8, 8, 2),
            target_shape=(4, 8, 8, 2),
            base_units=32,
            num_heads=2,
        )
        d = cfg.to_dict()
        for key in [
            "input_shape", "target_shape", "base_units", "num_heads",
            "enc_depth", "dec_depth", "z_init_method",
            "enc_cuboid_size", "enc_cuboid_strategy",
            "dec_self_cuboid_size", "dec_cross_cuboid_hw",
        ]:
            assert key in d, f"Missing '{key}'"

    def test_config_from_dict(self):
        """Test creating config from dict."""
        d = dict(input_shape=(4, 8, 8, 1), target_shape=(4, 8, 8, 1),
                 base_units=32)
        cfg = EarthformerConfig(**d)
        assert cfg.input_shape == (4, 8, 8, 1)
        assert cfg.base_units == 32

    def test_enc_defaults(self):
        """Test encoder defaults are properly initialised."""
        cfg = EarthformerConfig()
        assert len(cfg.enc_depth) == 2
        assert len(cfg.enc_cuboid_size) == 2
        assert len(cfg.enc_cuboid_strategy) == 2
        assert len(cfg.enc_shift_size) == 2

    def test_dec_defaults(self):
        """Test decoder defaults are properly initialised."""
        cfg = EarthformerConfig()
        assert len(cfg.dec_depth) >= 1
        assert len(cfg.dec_self_cuboid_size) == 2
        assert len(cfg.dec_cross_cuboid_hw) == 2
        assert len(cfg.dec_cross_n_temporal) == 2


# ====================================================================
# Embed — PosEmbed
# ====================================================================

class TestPosEmbed:
    """Test PosEmbed."""

    def test_t_h_w_shape(self):
        """Test t+h+w mode output shape."""
        embed = PosEmbed(embed_dim=16, maxT=4, maxH=8, maxW=8, typ="t+h+w")
        x = torch.randn(2, 4, 8, 8, 16)
        y = embed(x)
        assert y.shape == x.shape

    def test_t_hw_shape(self):
        """Test t+hw mode output shape."""
        embed = PosEmbed(embed_dim=16, maxT=4, maxH=8, maxW=8, typ="t+hw")
        x = torch.randn(2, 4, 8, 8, 16)
        y = embed(x)
        assert y.shape == x.shape

    def test_gradient_flows(self):
        """Test gradients flow through PosEmbed."""
        embed = PosEmbed(embed_dim=16, maxT=4, maxH=4, maxW=4, typ="t+h+w")
        x = torch.randn(1, 4, 4, 4, 16, requires_grad=True)
        y = embed(x)
        y.sum().backward()
        assert x.grad is not None

    def test_repr(self):
        """Test repr string."""
        embed = PosEmbed(embed_dim=16, maxT=4, maxH=8, maxW=8, typ="t+h+w")
        r = repr(embed)
        assert "PosEmbed" in r
        assert "16" in r


# ====================================================================
# Embed — PatchMerging3D
# ====================================================================

class TestPatchMerging3D:
    """Test PatchMerging3D."""

    def test_output_shape(self):
        """Test default downsample (1,2,2)."""
        pm = PatchMerging3D(dim=8, downsample=(1, 2, 2), out_dim=16)
        x = torch.randn(2, 4, 8, 8, 8)
        y = pm(x)
        assert y.shape == (2, 4, 4, 4, 16)

    def test_get_out_shape(self):
        """Test get_out_shape matches forward."""
        pm = PatchMerging3D(dim=8, downsample=(1, 2, 2), out_dim=16)
        out_shape = pm.get_out_shape((4, 8, 8, 8))
        assert out_shape == (4, 4, 4, 16)

    def test_padding(self):
        """Test works with non-divisible dims."""
        pm = PatchMerging3D(dim=8, downsample=(1, 2, 2), out_dim=16)
        x = torch.randn(2, 4, 7, 7, 8)  # not divisible by 2
        y = pm(x)
        assert y.shape[0] == 2
        assert y.shape[-1] == 16

    def test_temporal_downsample(self):
        """Test temporal downsampling."""
        pm = PatchMerging3D(dim=8, downsample=(2, 2, 2), out_dim=32)
        x = torch.randn(2, 4, 8, 8, 8)
        y = pm(x)
        assert y.shape == (2, 2, 4, 4, 32)

    def test_repr(self):
        """Test repr string."""
        pm = PatchMerging3D(dim=8, downsample=(1, 2, 2), out_dim=16)
        r = repr(pm)
        assert "PatchMerging3D" in r


# ====================================================================
# Embed — Upsample3DLayer
# ====================================================================

class TestUpsample3DLayer:
    """Test Upsample3DLayer."""

    def test_spatial_upsample(self):
        """Test spatial-only upsample."""
        up = Upsample3DLayer(
            dim=16, out_dim=8, target_size=(4, 8, 8),
            temporal_upsample=False,
        )
        x = torch.randn(2, 4, 4, 4, 16)
        y = up(x)
        assert y.shape == (2, 4, 8, 8, 8)

    def test_temporal_upsample(self):
        """Test temporal upsample."""
        up = Upsample3DLayer(
            dim=16, out_dim=8, target_size=(8, 8, 8),
            temporal_upsample=True,
        )
        x = torch.randn(2, 4, 4, 4, 16)
        y = up(x)
        assert y.shape == (2, 8, 8, 8, 8)

    def test_repr(self):
        """Test repr string."""
        up = Upsample3DLayer(
            dim=16, out_dim=8, target_size=(4, 8, 8),
        )
        r = repr(up)
        assert "Upsample3DLayer" in r


# ====================================================================
# Embed — InitialEncoder
# ====================================================================

class TestInitialEncoder:
    """Test InitialEncoder."""

    def test_output_shape_no_downsample(self):
        """Test with downsample_scale=1."""
        enc = InitialEncoder(
            dim=1, out_dim=16, downsample_scale=1,
            num_conv_layers=2, activation="leaky",
        )
        x = torch.randn(2, 4, 8, 8, 1)
        y = enc(x)
        assert y.shape == (2, 4, 8, 8, 16)

    def test_output_shape_with_downsample(self):
        """Test with downsample_scale=2."""
        enc = InitialEncoder(
            dim=1, out_dim=16, downsample_scale=2,
            num_conv_layers=2, activation="leaky",
        )
        x = torch.randn(2, 4, 8, 8, 1)
        y = enc(x)
        assert y.shape == (2, 4, 4, 4, 16)


# ====================================================================
# Embed — FinalDecoder
# ====================================================================

class TestFinalDecoder:
    """Test FinalDecoder."""

    def test_output_shape(self):
        """Test output shape matches target_thw."""
        dec = FinalDecoder(
            target_thw=(4, 8, 8), dim=16,
            num_conv_layers=2, activation="leaky",
        )
        x = torch.randn(2, 4, 8, 8, 16)
        y = dec(x)
        assert y.shape == (2, 4, 8, 8, 16)

    def test_upsample(self):
        """Test upsampling back to larger resolution."""
        dec = FinalDecoder(
            target_thw=(4, 8, 8), dim=16,
            num_conv_layers=1,
        )
        x = torch.randn(2, 4, 4, 4, 16)
        y = dec(x)
        assert y.shape == (2, 4, 8, 8, 16)


# ====================================================================
# Attention — cuboid_reorder
# ====================================================================

class TestCuboidReorder:
    """Test cuboid_reorder and cuboid_reorder_reverse."""

    def test_local_strategy(self):
        """Test local ('l','l','l') reorder shape."""
        x = torch.randn(2, 4, 8, 8, 16)
        y = cuboid_reorder(x, (2, 4, 4), ("l", "l", "l"))
        # num_cuboids = (4/2)*(8/4)*(8/4) = 2*2*2 = 8
        # cuboid_vol = 2*4*4 = 32
        assert y.shape == (2, 8, 32, 16)

    def test_dilated_strategy(self):
        """Test dilated ('d','d','d') reorder shape."""
        x = torch.randn(2, 4, 8, 8, 16)
        y = cuboid_reorder(x, (2, 4, 4), ("d", "d", "d"))
        assert y.shape == (2, 8, 32, 16)

    def test_mixed_strategy(self):
        """Test mixed ('l','d','l') reorder shape."""
        x = torch.randn(2, 4, 8, 8, 16)
        y = cuboid_reorder(x, (2, 4, 4), ("l", "d", "l"))
        assert y.shape == (2, 8, 32, 16)

    def test_reorder_reverse_identity(self):
        """Test reorder + reverse = identity."""
        x = torch.randn(2, 4, 8, 8, 16)
        for strategy in [("l", "l", "l"), ("d", "d", "d"), ("l", "d", "l")]:
            y = cuboid_reorder(x, (2, 4, 4), strategy)
            x_rec = cuboid_reorder_reverse(
                y, (2, 4, 4), strategy, x.shape
            )
            assert torch.allclose(x, x_rec), f"Failed for {strategy}"

    def test_single_cuboid(self):
        """Test when cuboid covers the entire volume."""
        x = torch.randn(2, 4, 8, 8, 16)
        y = cuboid_reorder(x, (4, 8, 8), ("l", "l", "l"))
        assert y.shape == (2, 1, 4 * 8 * 8, 16)


# ====================================================================
# Attention — CuboidSelfAttentionLayer
# ====================================================================

class TestCuboidSelfAttentionLayer:
    """Test CuboidSelfAttentionLayer."""

    def test_output_shape(self):
        """Test basic output shape."""
        layer = CuboidSelfAttentionLayer(
            dim=16, cuboid_size=(2, 4, 4),
            strategy=("l", "l", "l"), num_heads=2,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        y = layer(x)
        assert y.shape == x.shape

    def test_with_shift(self):
        """Test with shift_size > 0."""
        layer = CuboidSelfAttentionLayer(
            dim=16, cuboid_size=(2, 4, 4),
            shift_size=(1, 2, 2),
            strategy=("l", "l", "l"), num_heads=2,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        y = layer(x)
        assert y.shape == x.shape

    def test_dilated(self):
        """Test dilated strategy."""
        layer = CuboidSelfAttentionLayer(
            dim=16, cuboid_size=(2, 4, 4),
            strategy=("d", "d", "d"), num_heads=2,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        y = layer(x)
        assert y.shape == x.shape

    def test_no_relative_pos(self):
        """Test without relative position bias."""
        layer = CuboidSelfAttentionLayer(
            dim=16, cuboid_size=(2, 4, 4),
            strategy=("l", "l", "l"), num_heads=2,
            use_relative_pos=False,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        y = layer(x)
        assert y.shape == x.shape

    def test_gradient_flows(self):
        """Test gradients flow through attention."""
        layer = CuboidSelfAttentionLayer(
            dim=16, cuboid_size=(2, 4, 4),
            strategy=("l", "l", "l"), num_heads=2,
        )
        x = torch.randn(1, 4, 8, 8, 16, requires_grad=True)
        y = layer(x)
        y.sum().backward()
        assert x.grad is not None

    def test_repr(self):
        """Test repr string."""
        layer = CuboidSelfAttentionLayer(
            dim=16, cuboid_size=(2, 4, 4),
            strategy=("l", "l", "l"), num_heads=2,
        )
        r = repr(layer)
        assert "CuboidSelfAttentionLayer" in r


# ====================================================================
# Attention — CuboidCrossAttentionLayer
# ====================================================================

class TestCuboidCrossAttentionLayer:
    """Test CuboidCrossAttentionLayer."""

    def test_output_shape(self):
        """Test basic output shape."""
        layer = CuboidCrossAttentionLayer(
            dim=16, cuboid_hw=(4, 4),
            strategy=("l", "l", "l"), n_temporal=2,
            num_heads=2,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        mem = torch.randn(2, 4, 8, 8, 16)
        y = layer(x, mem)
        assert y.shape == x.shape

    def test_different_temporal(self):
        """Test with different T for x and mem but same n_temporal factor."""
        layer = CuboidCrossAttentionLayer(
            dim=16, cuboid_hw=(4, 4),
            strategy=("l", "l", "l"), n_temporal=2,
            num_heads=2,
        )
        x = torch.randn(2, 6, 8, 8, 16)
        mem = torch.randn(2, 6, 8, 8, 16)
        y = layer(x, mem)
        assert y.shape == x.shape

    def test_gradient_flows(self):
        """Test gradients flow through cross attention."""
        layer = CuboidCrossAttentionLayer(
            dim=16, cuboid_hw=(4, 4),
            strategy=("l", "l", "l"), n_temporal=1,
            num_heads=2,
        )
        x = torch.randn(1, 4, 8, 8, 16, requires_grad=True)
        mem = torch.randn(1, 4, 8, 8, 16)
        y = layer(x, mem)
        y.sum().backward()
        assert x.grad is not None

    def test_repr(self):
        """Test repr string."""
        layer = CuboidCrossAttentionLayer(
            dim=16, cuboid_hw=(4, 4),
            strategy=("l", "l", "l"), num_heads=2,
        )
        r = repr(layer)
        assert "CuboidCrossAttentionLayer" in r


# ====================================================================
# Encoder — PositionwiseFFN
# ====================================================================

class TestPositionwiseFFN:
    """Test PositionwiseFFN."""

    def test_output_shape(self):
        """Test output shape matches input."""
        ffn = PositionwiseFFN(units=16, hidden_size=64)
        x = torch.randn(2, 10, 16)
        y = ffn(x)
        assert y.shape == x.shape

    def test_gated_proj(self):
        """Test gated projection mode."""
        ffn = PositionwiseFFN(units=16, hidden_size=64, gated_proj=True)
        x = torch.randn(2, 10, 16)
        y = ffn(x)
        assert y.shape == x.shape

    def test_pre_norm(self):
        """Test pre-norm mode."""
        ffn = PositionwiseFFN(units=16, hidden_size=64, pre_norm=True)
        x = torch.randn(2, 10, 16)
        y = ffn(x)
        assert y.shape == x.shape

    def test_repr(self):
        """Test repr string."""
        ffn = PositionwiseFFN(units=16, hidden_size=64, gated_proj=True)
        r = repr(ffn)
        assert "PositionwiseFFN" in r


# ====================================================================
# Encoder — StackCuboidSelfAttentionBlock
# ====================================================================

class TestStackCuboidSelfAttentionBlock:
    """Test StackCuboidSelfAttentionBlock."""

    def test_output_shape(self):
        """Test output shape preserved."""
        block = StackCuboidSelfAttentionBlock(
            dim=16, depth=1, num_attn=2,
            block_cuboid_size=[(2, 4, 4), (2, 4, 4)],
            block_strategy=[("l", "l", "l"), ("d", "d", "d")],
            block_shift_size=[(0, 0, 0), (0, 0, 0)],
            num_heads=2,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        y = block(x)
        assert y.shape == x.shape

    def test_without_inter_ffn(self):
        """Test without inter FFN."""
        block = StackCuboidSelfAttentionBlock(
            dim=16, depth=1, num_attn=2,
            block_cuboid_size=[(2, 4, 4), (2, 4, 4)],
            block_strategy=[("l", "l", "l"), ("d", "d", "d")],
            block_shift_size=[(0, 0, 0), (0, 0, 0)],
            num_heads=2, use_inter_ffn=False,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        y = block(x)
        assert y.shape == x.shape

    def test_depth_2(self):
        """Test with depth=2."""
        block = StackCuboidSelfAttentionBlock(
            dim=16, depth=2, num_attn=2,
            block_cuboid_size=[(2, 4, 4), (2, 4, 4)],
            block_strategy=[("l", "l", "l"), ("d", "d", "d")],
            block_shift_size=[(0, 0, 0), (0, 0, 0)],
            num_heads=2,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        y = block(x)
        assert y.shape == x.shape


# ====================================================================
# Encoder — CuboidTransformerEncoder
# ====================================================================

class TestCuboidTransformerEncoder:
    """Test CuboidTransformerEncoder."""

    def _make_encoder(self, **kwargs):
        defaults = dict(
            input_shape=(4, 8, 8, 16),
            base_units=16,
            depth=[1, 1],
            downsample=2,
            block_cuboid_size=[(2, 4, 4), (2, 4, 4)],
            block_strategy=[("l", "l", "l"), ("d", "d", "d")],
            block_shift_size=[(0, 0, 0), (0, 0, 0)],
            num_heads=2,
        )
        defaults.update(kwargs)
        return CuboidTransformerEncoder(**defaults)

    def test_output_count(self):
        """Test encoder returns one memory per block."""
        enc = self._make_encoder()
        x = torch.randn(2, 4, 8, 8, 16)
        mem_l = enc(x)
        assert len(mem_l) == 2

    def test_mem_shapes(self):
        """Test get_mem_shapes is consistent with forward."""
        enc = self._make_encoder()
        shapes = enc.get_mem_shapes()
        assert len(shapes) == 2
        # First shape: same spatial as input
        assert shapes[0] == (4, 8, 8, 16)
        # Second shape: downsampled by 2 in H, W
        assert shapes[1][1] == 4
        assert shapes[1][2] == 4

    def test_forward_shapes(self):
        """Test forward output shapes match get_mem_shapes."""
        enc = self._make_encoder()
        x = torch.randn(2, 4, 8, 8, 16)
        mem_l = enc(x)
        shapes = enc.get_mem_shapes()
        for mem, shape in zip(mem_l, shapes):
            assert mem.shape[1:] == torch.Size(shape)

    def test_single_block(self):
        """Test with a single block (no downsampling)."""
        enc = self._make_encoder(depth=[2])
        x = torch.randn(2, 4, 8, 8, 16)
        mem_l = enc(x)
        assert len(mem_l) == 1
        assert mem_l[0].shape == x.shape


# ====================================================================
# Decoder — StackCuboidCrossAttentionBlock
# ====================================================================

class TestStackCuboidCrossAttentionBlock:
    """Test StackCuboidCrossAttentionBlock."""

    def test_output_shape(self):
        """Test output shape preserved."""
        block = StackCuboidCrossAttentionBlock(
            dim=16, depth=1, num_attn=2,
            block_cuboid_hw=[(4, 4), (4, 4)],
            block_strategy=[("l", "l", "l"), ("d", "l", "l")],
            block_shift_hw=[(0, 0), (0, 0)],
            block_n_temporal=[1, 2],
            num_heads=2,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        mem = torch.randn(2, 4, 8, 8, 16)
        y = block(x, mem)
        assert y.shape == x.shape

    def test_without_inter_ffn(self):
        """Test without inter FFN."""
        block = StackCuboidCrossAttentionBlock(
            dim=16, depth=1, num_attn=2,
            block_cuboid_hw=[(4, 4), (4, 4)],
            block_strategy=[("l", "l", "l"), ("d", "l", "l")],
            block_shift_hw=[(0, 0), (0, 0)],
            block_n_temporal=[1, 2],
            num_heads=2, use_inter_ffn=False,
        )
        x = torch.randn(2, 4, 8, 8, 16)
        mem = torch.randn(2, 4, 8, 8, 16)
        y = block(x, mem)
        assert y.shape == x.shape


# ====================================================================
# Decoder — CuboidTransformerDecoder
# ====================================================================

class TestCuboidTransformerDecoder:
    """Test CuboidTransformerDecoder."""

    def test_output_shape(self):
        """Test decoder output shape."""
        mem_shapes = [(4, 8, 8, 16), (4, 4, 4, 32)]
        dec = CuboidTransformerDecoder(
            target_temporal_length=4,
            mem_shapes=mem_shapes,
            depth=[1, 1],
            block_self_cuboid_size=[(2, 4, 4), (2, 4, 4)],
            block_self_cuboid_strategy=[("l", "l", "l"), ("d", "d", "d")],
            block_self_shift_size=[(0, 0, 0), (0, 0, 0)],
            block_cross_cuboid_hw=[(4, 4), (4, 4)],
            block_cross_cuboid_strategy=[("l", "l", "l"), ("d", "l", "l")],
            block_cross_shift_hw=[(0, 0), (0, 0)],
            block_cross_n_temporal=[1, 2],
            num_heads=2,
        )
        # Decoder starts from coarsest scale
        z = torch.randn(2, 4, 4, 4, 32)
        mem_l = [
            torch.randn(2, 4, 8, 8, 16),
            torch.randn(2, 4, 4, 4, 32),
        ]
        y = dec(z, mem_l)
        # After upsampling to finest scale
        assert y.shape[0] == 2
        assert y.shape[1] == 4  # T_out


# ====================================================================
# Full model
# ====================================================================

class TestEarthformer:
    """Test Earthformer end-to-end."""

    @staticmethod
    def _make_model(**kwargs):
        defaults = dict(
            input_shape=(4, 8, 8, 1),
            target_shape=(4, 8, 8, 1),
            base_units=16,
            num_heads=2,
            enc_depth=[1, 1],
            dec_depth=[1],
            enc_cuboid_size=[(2, 4, 4), (2, 4, 4)],
            enc_cuboid_strategy=[("l", "l", "l"), ("d", "d", "d")],
            enc_shift_size=[(0, 0, 0), (0, 0, 0)],
            dec_self_cuboid_size=[(2, 4, 4), (2, 4, 4)],
            dec_self_cuboid_strategy=[("l", "l", "l"), ("d", "d", "d")],
            dec_self_shift_size=[(0, 0, 0), (0, 0, 0)],
            dec_cross_cuboid_hw=[(4, 4), (4, 4)],
            dec_cross_cuboid_strategy=[("l", "l", "l"), ("d", "l", "l")],
            dec_cross_shift_hw=[(0, 0), (0, 0)],
            dec_cross_n_temporal=[1, 2],
            initial_downsample_scale=1,
            initial_downsample_conv_layers=1,
            final_upsample_conv_layers=1,
        )
        defaults.update(kwargs)
        cfg = EarthformerConfig(**defaults)
        return Earthformer(cfg)

    def test_forward_shape(self):
        """Test forward output shape."""
        model = self._make_model()
        x = torch.randn(2, 4, 8, 8, 1)
        y = model(x)
        assert y.shape == (2, 4, 8, 8, 1)

    def test_forward_different_io_channels(self):
        """Test with different input/output channels."""
        model = self._make_model(
            input_shape=(4, 8, 8, 3),
            target_shape=(4, 8, 8, 1),
        )
        x = torch.randn(2, 4, 8, 8, 3)
        y = model(x)
        assert y.shape == (2, 4, 8, 8, 1)

    def test_forward_different_temporal(self):
        """Test with different input/output temporal lengths."""
        model = self._make_model(
            input_shape=(6, 8, 8, 1),
            target_shape=(4, 8, 8, 1),
        )
        x = torch.randn(2, 6, 8, 8, 1)
        y = model(x)
        assert y.shape == (2, 4, 8, 8, 1)

    def test_z_init_zeros(self):
        """Test z_init_method='zeros'."""
        model = self._make_model(z_init_method="zeros")
        x = torch.randn(2, 4, 8, 8, 1)
        y = model(x)
        assert y.shape == (2, 4, 8, 8, 1)

    def test_z_init_mean(self):
        """Test z_init_method='mean'."""
        model = self._make_model(z_init_method="mean")
        x = torch.randn(2, 4, 8, 8, 1)
        y = model(x)
        assert y.shape == (2, 4, 8, 8, 1)

    def test_z_init_last(self):
        """Test z_init_method='last'."""
        model = self._make_model(z_init_method="last")
        x = torch.randn(2, 4, 8, 8, 1)
        y = model(x)
        assert y.shape == (2, 4, 8, 8, 1)

    def test_z_init_nearest_interp(self):
        """Test z_init_method='nearest_interp'."""
        model = self._make_model(z_init_method="nearest_interp")
        x = torch.randn(2, 4, 8, 8, 1)
        y = model(x)
        assert y.shape == (2, 4, 8, 8, 1)

    def test_train_step(self):
        """Test train_step runs."""
        model = self._make_model()
        batch = {
            "input": torch.randn(2, 4, 8, 8, 1),
            "target": torch.randn(2, 4, 8, 8, 1),
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        loss = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0

    def test_eval_step(self):
        """Test eval_step runs."""
        model = self._make_model()
        batch = {
            "input": torch.randn(2, 4, 8, 8, 1),
            "target": torch.randn(2, 4, 8, 8, 1),
        }
        loss_fn = nn.MSELoss()
        loss, metrics = model.eval_step(batch, loss_fn)
        assert isinstance(loss, float)
        assert "predictions" in metrics
        assert metrics["predictions"].shape == (2, 4, 8, 8, 1)

    def test_repr(self):
        """Test __repr__ contains model info."""
        model = self._make_model()
        r = repr(model)
        assert "Earthformer" in r
        assert "base_units=16" in r

    def test_get_config(self):
        """Test get_config returns dict."""
        model = self._make_model()
        cfg = model.get_config()
        assert isinstance(cfg, dict)
        assert cfg["base_units"] == 16

    def test_batch_size_1(self):
        """Test with batch size 1."""
        model = self._make_model()
        x = torch.randn(1, 4, 8, 8, 1)
        y = model(x)
        assert y.shape == (1, 4, 8, 8, 1)

    def test_large_batch(self):
        """Test with larger batch size."""
        model = self._make_model()
        x = torch.randn(8, 4, 8, 8, 1)
        y = model(x)
        assert y.shape == (8, 4, 8, 8, 1)

    def test_parameter_count(self):
        """Test model has trainable parameters."""
        model = self._make_model()
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert total > 0

    def test_deterministic_eval(self):
        """Test eval mode gives deterministic outputs."""
        model = self._make_model()
        model.eval()
        x = torch.randn(2, 4, 8, 8, 1)
        y1 = model(x)
        y2 = model(x)
        assert torch.allclose(y1, y2)

    def test_multiple_train_steps(self):
        """Test multiple training steps don't blow up."""
        model = self._make_model()
        batch = {
            "input": torch.randn(2, 4, 8, 8, 1),
            "target": torch.randn(2, 4, 8, 8, 1),
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        losses = []
        for _ in range(3):
            loss = model.train_step(batch, optimizer, loss_fn)
            losses.append(loss)
        assert losses[-1] < losses[0] * 10

    def test_no_nan_inf(self):
        """Test output has no NaN or inf."""
        model = self._make_model()
        model.eval()
        x = torch.randn(2, 4, 8, 8, 1)
        y = model(x)
        ModelValidator.validate_no_nan_inf(y, "output")


# ====================================================================
# Validation
# ====================================================================

class TestModelValidator:
    """Test model with ModelValidator utilities."""

    @staticmethod
    def _make_model():
        cfg = EarthformerConfig(
            input_shape=(4, 8, 8, 1),
            target_shape=(4, 8, 8, 1),
            base_units=16,
            num_heads=2,
            enc_depth=[1, 1],
            dec_depth=[1],
            enc_cuboid_size=[(2, 4, 4), (2, 4, 4)],
            enc_cuboid_strategy=[("l", "l", "l"), ("d", "d", "d")],
            enc_shift_size=[(0, 0, 0), (0, 0, 0)],
            dec_self_cuboid_size=[(2, 4, 4), (2, 4, 4)],
            dec_self_cuboid_strategy=[("l", "l", "l"), ("d", "d", "d")],
            dec_self_shift_size=[(0, 0, 0), (0, 0, 0)],
            dec_cross_cuboid_hw=[(4, 4), (4, 4)],
            dec_cross_cuboid_strategy=[("l", "l", "l"), ("d", "l", "l")],
            dec_cross_shift_hw=[(0, 0), (0, 0)],
            dec_cross_n_temporal=[1, 2],
            initial_downsample_scale=1,
            initial_downsample_conv_layers=1,
            final_upsample_conv_layers=1,
        )
        return Earthformer(cfg)

    def test_validate_output_shape(self):
        """Test ModelValidator.validate_output_shape."""
        model = self._make_model()
        model.eval()
        x = torch.randn(2, 4, 8, 8, 1)
        y = model(x)
        ModelValidator.validate_output_shape(y, (2, 4, 8, 8, 1))

    def test_validate_no_nan_inf(self):
        """Test ModelValidator.validate_no_nan_inf."""
        model = self._make_model()
        model.eval()
        x = torch.randn(2, 4, 8, 8, 1)
        y = model(x)
        ModelValidator.validate_no_nan_inf(y, "Earthformer output")

    def test_validate_gradients(self):
        """Test ModelValidator.validate_gradients."""
        model = self._make_model()
        ModelValidator.validate_gradients(model)

    def test_validate_config_missing_key(self):
        """Test _validate_config raises on missing key."""
        from src.interfaces.base_model import BaseTransformerModel
        with pytest.raises(ValueError, match="Missing required parameter"):
            BaseTransformerModel.__init__(
                Earthformer.__new__(Earthformer),
                {"target_shape": (4, 8, 8, 1)},
            )

    def test_validate_config_bad_shape(self):
        """Test _validate_config raises on bad shape format."""
        from src.interfaces.base_model import BaseTransformerModel
        with pytest.raises(ValueError, match="must be a 4-tuple"):
            BaseTransformerModel.__init__(
                Earthformer.__new__(Earthformer),
                {"input_shape": (4, 8), "target_shape": (4, 8, 8, 1)},
            )
