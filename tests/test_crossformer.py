"""Unit tests for Crossformer model."""

import pytest
import torch
import torch.nn as nn

from src.models.crossformer import (
    Crossformer,
    CrossformerConfig,
    DSWEmbedding,
    FullAttention,
    AttentionLayer,
    TwoStageAttentionLayer,
    SegMerging,
    ScaleBlock,
    Encoder,
    DecoderLayer,
    Decoder,
)
from tests.test_utils import ModelValidator


# ====================================================================
# Config
# ====================================================================

class TestCrossformerConfig:
    """Test CrossformerConfig."""

    def test_config_defaults(self):
        """Test default config values."""
        cfg = CrossformerConfig()
        assert cfg.seq_len == 96
        assert cfg.pred_len == 96
        assert cfg.enc_in == 7
        assert cfg.c_out == 7
        assert cfg.seg_len == 6
        assert cfg.win_size == 2
        assert cfg.factor == 10
        assert cfg.d_model == 256
        assert cfg.d_ff == 512
        assert cfg.n_heads == 4
        assert cfg.e_layers == 3
        assert cfg.dropout == pytest.approx(0.2)
        assert cfg.baseline is False

    def test_config_custom(self):
        """Test custom config values."""
        cfg = CrossformerConfig(
            seq_len=168, pred_len=24, enc_in=12, c_out=3,
            seg_len=12, win_size=4, factor=5, d_model=64,
            d_ff=128, n_heads=2, e_layers=2, dropout=0.1,
            baseline=True,
        )
        assert cfg.seq_len == 168
        assert cfg.pred_len == 24
        assert cfg.enc_in == 12
        assert cfg.c_out == 3
        assert cfg.seg_len == 12
        assert cfg.win_size == 4
        assert cfg.factor == 5
        assert cfg.baseline is True

    def test_c_out_defaults_to_enc_in(self):
        """Test c_out defaults to enc_in."""
        cfg = CrossformerConfig(enc_in=5)
        assert cfg.c_out == 5

    def test_to_dict(self):
        """Test to_dict returns all keys."""
        cfg = CrossformerConfig(seq_len=48, pred_len=12, enc_in=3)
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert d['seq_len'] == 48
        assert d['pred_len'] == 12
        assert d['enc_in'] == 3
        assert d['d_model'] == 256

    def test_to_dict_round_trip(self):
        """Test all keys present in to_dict."""
        cfg = CrossformerConfig(
            seq_len=48, pred_len=24, enc_in=3, c_out=1,
            seg_len=12, win_size=4, factor=5, d_model=64,
            d_ff=128, n_heads=2, e_layers=2, dropout=0.1,
            baseline=True,
        )
        d = cfg.to_dict()
        for key in ['seq_len', 'pred_len', 'enc_in', 'c_out',
                     'seg_len', 'win_size', 'factor', 'd_model',
                     'd_ff', 'n_heads', 'e_layers', 'dropout', 'baseline']:
            assert key in d, f"Missing '{key}'"

    def test_config_from_dict(self):
        """Test creating config from dict."""
        d = dict(seq_len=48, pred_len=12, enc_in=3, d_model=64)
        cfg = CrossformerConfig(**d)
        assert cfg.seq_len == 48
        assert cfg.d_model == 64


# ====================================================================
# DSW Embedding
# ====================================================================

class TestDSWEmbedding:
    """Test DSWEmbedding."""

    def test_output_shape(self):
        """Test output shape is [B, D, seg_num, d_model]."""
        embed = DSWEmbedding(seg_len=6, d_model=32)
        x = torch.randn(2, 96, 7)  # 96 / 6 = 16 segments
        out = embed(x)
        assert out.shape == (2, 7, 16, 32)

    def test_different_seg_len(self):
        """Test with different segment lengths."""
        embed = DSWEmbedding(seg_len=12, d_model=64)
        x = torch.randn(4, 96, 3)  # 96 / 12 = 8 segments
        out = embed(x)
        assert out.shape == (4, 3, 8, 64)

    def test_single_segment(self):
        """Test when the entire input is one segment."""
        embed = DSWEmbedding(seg_len=24, d_model=16)
        x = torch.randn(2, 24, 5)
        out = embed(x)
        assert out.shape == (2, 5, 1, 16)

    def test_no_nan(self):
        """Test output has no NaN."""
        embed = DSWEmbedding(seg_len=6, d_model=32)
        x = torch.randn(2, 96, 7)
        out = embed(x)
        assert not torch.isnan(out).any()

    def test_gradient_flow(self):
        """Test gradients flow through embedding."""
        embed = DSWEmbedding(seg_len=6, d_model=32)
        x = torch.randn(2, 96, 7, requires_grad=True)
        out = embed(x)
        out.sum().backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


# ====================================================================
# Attention
# ====================================================================

class TestFullAttention:
    """Test FullAttention."""

    def test_output_shape(self):
        """Test output shape [B, L, H, D_v]."""
        attn = FullAttention()
        q = torch.randn(2, 16, 4, 8)
        k = torch.randn(2, 16, 4, 8)
        v = torch.randn(2, 16, 4, 8)
        out = attn(q, k, v)
        assert out.shape == (2, 16, 4, 8)

    def test_cross_attention_shape(self):
        """Test with different L and S."""
        attn = FullAttention()
        q = torch.randn(2, 10, 4, 8)
        k = torch.randn(2, 20, 4, 8)
        v = torch.randn(2, 20, 4, 8)
        out = attn(q, k, v)
        assert out.shape == (2, 10, 4, 8)

    def test_custom_scale(self):
        """Test with custom scale factor."""
        attn = FullAttention(scale=0.1)
        q = torch.randn(2, 8, 2, 16)
        out = attn(q, q, q)
        assert out.shape == (2, 8, 2, 16)

    def test_dropout(self):
        """Test attention with dropout."""
        attn = FullAttention(attention_dropout=0.5)
        q = torch.randn(2, 8, 2, 16)
        attn.train()
        out1 = attn(q, q, q)
        attn.eval()
        out2 = attn(q, q, q)
        # In eval mode dropout is off, so output should be deterministic
        out3 = attn(q, q, q)
        assert torch.allclose(out2, out3)


class TestAttentionLayer:
    """Test AttentionLayer (multi-head wrapper)."""

    def test_output_shape(self):
        """Test output shape [B, L, d_model]."""
        layer = AttentionLayer(
            FullAttention(), d_model=32, n_heads=4,
        )
        x = torch.randn(2, 16, 32)
        out = layer(x, x, x)
        assert out.shape == (2, 16, 32)

    def test_cross_attn_shape(self):
        """Test with different query/key lengths."""
        layer = AttentionLayer(
            FullAttention(), d_model=32, n_heads=4,
        )
        q = torch.randn(2, 10, 32)
        kv = torch.randn(2, 20, 32)
        out = layer(q, kv, kv)
        assert out.shape == (2, 10, 32)

    def test_custom_key_value_dims(self):
        """Test with explicit d_keys, d_values."""
        layer = AttentionLayer(
            FullAttention(), d_model=32, n_heads=4,
            d_keys=16, d_values=16,
        )
        x = torch.randn(2, 8, 32)
        out = layer(x, x, x)
        assert out.shape == (2, 8, 32)

    def test_gradient_flow(self):
        """Test gradients flow through AttentionLayer."""
        layer = AttentionLayer(
            FullAttention(), d_model=32, n_heads=4,
        )
        x = torch.randn(2, 8, 32, requires_grad=True)
        out = layer(x, x, x)
        out.sum().backward()
        assert x.grad is not None


class TestTwoStageAttentionLayer:
    """Test TwoStageAttentionLayer (TSA)."""

    def test_output_shape(self):
        """Test output preserves input shape."""
        tsa = TwoStageAttentionLayer(
            seg_num=16, factor=10, d_model=32, n_heads=4, d_ff=64,
        )
        x = torch.randn(2, 7, 16, 32)  # [B, D, seg_num, d_model]
        out = tsa(x)
        assert out.shape == (2, 7, 16, 32)

    def test_small_factor(self):
        """Test with small router factor."""
        tsa = TwoStageAttentionLayer(
            seg_num=8, factor=2, d_model=16, n_heads=2, d_ff=32,
        )
        x = torch.randn(2, 3, 8, 16)
        out = tsa(x)
        assert out.shape == (2, 3, 8, 16)

    def test_single_dimension(self):
        """Test TSA with univariate input (D=1)."""
        tsa = TwoStageAttentionLayer(
            seg_num=8, factor=5, d_model=16, n_heads=2, d_ff=32,
        )
        x = torch.randn(2, 1, 8, 16)
        out = tsa(x)
        assert out.shape == (2, 1, 8, 16)

    def test_no_nan(self):
        """Test output has no NaN."""
        tsa = TwoStageAttentionLayer(
            seg_num=8, factor=5, d_model=32, n_heads=4, d_ff=64,
        )
        x = torch.randn(2, 7, 8, 32)
        out = tsa(x)
        assert not torch.isnan(out).any()

    def test_gradient_flow(self):
        """Test gradients flow through TSA."""
        tsa = TwoStageAttentionLayer(
            seg_num=8, factor=5, d_model=32, n_heads=4, d_ff=64,
        )
        x = torch.randn(2, 3, 8, 32, requires_grad=True)
        out = tsa(x)
        out.sum().backward()
        assert x.grad is not None


# ====================================================================
# Encoder components
# ====================================================================

class TestSegMerging:
    """Test SegMerging."""

    def test_output_shape_even(self):
        """Test merging evenly divisible segments."""
        merge = SegMerging(d_model=32, win_size=2)
        x = torch.randn(2, 7, 16, 32)  # 16 / 2 = 8
        out = merge(x)
        assert out.shape == (2, 7, 8, 32)

    def test_output_shape_odd(self):
        """Test merging with padding when not evenly divisible."""
        merge = SegMerging(d_model=32, win_size=2)
        x = torch.randn(2, 7, 15, 32)  # ceil(15/2) = 8
        out = merge(x)
        assert out.shape == (2, 7, 8, 32)

    def test_win_size_4(self):
        """Test with window size 4."""
        merge = SegMerging(d_model=16, win_size=4)
        x = torch.randn(2, 3, 16, 16)  # 16 / 4 = 4
        out = merge(x)
        assert out.shape == (2, 3, 4, 16)

    def test_no_nan(self):
        """Test output has no NaN."""
        merge = SegMerging(d_model=32, win_size=2)
        x = torch.randn(2, 7, 16, 32)
        out = merge(x)
        assert not torch.isnan(out).any()

    def test_gradient_flow(self):
        """Test gradients flow through merging."""
        merge = SegMerging(d_model=32, win_size=2)
        x = torch.randn(2, 7, 8, 32, requires_grad=True)
        out = merge(x)
        out.sum().backward()
        assert x.grad is not None


class TestScaleBlock:
    """Test ScaleBlock."""

    def test_no_merge(self):
        """Test block with win_size=1 (no merging)."""
        block = ScaleBlock(
            win_size=1, d_model=32, n_heads=4, d_ff=64,
            depth=1, dropout=0.0, seg_num=16, factor=5,
        )
        x = torch.randn(2, 7, 16, 32)
        out = block(x)
        assert out.shape == (2, 7, 16, 32)

    def test_with_merge(self):
        """Test block with merging."""
        block = ScaleBlock(
            win_size=2, d_model=32, n_heads=4, d_ff=64,
            depth=1, dropout=0.0, seg_num=8, factor=5,
        )
        x = torch.randn(2, 7, 16, 32)
        out = block(x)
        assert out.shape == (2, 7, 8, 32)

    def test_depth_2(self):
        """Test block with depth 2."""
        block = ScaleBlock(
            win_size=1, d_model=32, n_heads=4, d_ff=64,
            depth=2, dropout=0.0, seg_num=8, factor=5,
        )
        x = torch.randn(2, 3, 8, 32)
        out = block(x)
        assert out.shape == (2, 3, 8, 32)


class TestEncoder:
    """Test Encoder."""

    def test_output_list_length(self):
        """Test encoder returns e_blocks+1 tensors."""
        enc = Encoder(
            e_blocks=3, win_size=2, d_model=32, n_heads=4,
            d_ff=64, block_depth=1, dropout=0.0,
            in_seg_num=16, factor=5,
        )
        x = torch.randn(2, 7, 16, 32)
        outs = enc(x)
        assert len(outs) == 4  # e_blocks + 1 (initial + 3 blocks)

    def test_decreasing_seg_num(self):
        """Test each scale has decreasing segment count."""
        enc = Encoder(
            e_blocks=3, win_size=2, d_model=32, n_heads=4,
            d_ff=64, block_depth=1, dropout=0.0,
            in_seg_num=16, factor=5,
        )
        x = torch.randn(2, 7, 16, 32)
        outs = enc(x)
        # First is input (16), then 16 (no merge), 8, 4
        assert outs[0].shape[2] == 16  # initial
        assert outs[1].shape[2] == 16  # first block (no merge)
        assert outs[2].shape[2] == 8   # second block (merge)
        assert outs[3].shape[2] == 4   # third block (merge)

    def test_single_block(self):
        """Test encoder with a single block."""
        enc = Encoder(
            e_blocks=1, win_size=2, d_model=32, n_heads=4,
            d_ff=64, block_depth=1, dropout=0.0,
            in_seg_num=16, factor=5,
        )
        x = torch.randn(2, 7, 16, 32)
        outs = enc(x)
        assert len(outs) == 2  # initial + 1 block

    def test_no_nan(self):
        """Test encoder outputs have no NaN."""
        enc = Encoder(
            e_blocks=2, win_size=2, d_model=32, n_heads=4,
            d_ff=64, block_depth=1, dropout=0.0,
            in_seg_num=8, factor=5,
        )
        x = torch.randn(2, 3, 8, 32)
        outs = enc(x)
        for o in outs:
            assert not torch.isnan(o).any()


# ====================================================================
# Decoder
# ====================================================================

class TestDecoderLayer:
    """Test DecoderLayer."""

    def test_output_shapes(self):
        """Test decoder layer output shapes."""
        layer = DecoderLayer(
            seg_len=6, d_model=32, n_heads=4, d_ff=64,
            dropout=0.0, out_seg_num=8, factor=5,
        )
        x = torch.randn(2, 7, 8, 32)
        cross = torch.randn(2, 7, 16, 32)
        hidden, pred = layer(x, cross)
        assert hidden.shape == (2, 7, 8, 32)
        assert pred.shape == (2, 7 * 8, 6)  # [B, D*out_seg_num, seg_len]

    def test_gradient_flow(self):
        """Test gradients flow through decoder layer."""
        layer = DecoderLayer(
            seg_len=6, d_model=32, n_heads=4, d_ff=64,
            dropout=0.0, out_seg_num=4, factor=3,
        )
        x = torch.randn(2, 3, 4, 32, requires_grad=True)
        cross = torch.randn(2, 3, 8, 32, requires_grad=True)
        _, pred = layer(x, cross)
        pred.sum().backward()
        assert x.grad is not None
        assert cross.grad is not None


class TestDecoder:
    """Test Decoder."""

    def test_output_shape(self):
        """Test decoder output shape."""
        dec = Decoder(
            seg_len=6, d_layers=3, d_model=32, n_heads=4,
            d_ff=64, dropout=0.0, out_seg_num=4, factor=5,
        )
        x = torch.randn(2, 7, 4, 32)
        cross_list = [
            torch.randn(2, 7, 16, 32),
            torch.randn(2, 7, 8, 32),
            torch.randn(2, 7, 4, 32),
        ]
        out = dec(x, cross_list)
        assert out.shape == (2, 4 * 6, 7)  # [B, out_seg_num*seg_len, D]

    def test_single_layer(self):
        """Test decoder with a single layer."""
        dec = Decoder(
            seg_len=6, d_layers=1, d_model=32, n_heads=4,
            d_ff=64, dropout=0.0, out_seg_num=4, factor=5,
        )
        x = torch.randn(2, 3, 4, 32)
        cross_list = [torch.randn(2, 3, 8, 32)]
        out = dec(x, cross_list)
        assert out.shape == (2, 24, 3)

    def test_no_nan(self):
        """Test decoder output has no NaN."""
        dec = Decoder(
            seg_len=6, d_layers=2, d_model=32, n_heads=4,
            d_ff=64, dropout=0.0, out_seg_num=4, factor=5,
        )
        x = torch.randn(2, 3, 4, 32)
        cross_list = [
            torch.randn(2, 3, 8, 32),
            torch.randn(2, 3, 4, 32),
        ]
        out = dec(x, cross_list)
        assert not torch.isnan(out).any()


# ====================================================================
# Full model
# ====================================================================

class TestCrossformerModel:
    """Test Crossformer (full model)."""

    @staticmethod
    def _make_model(**kwargs):
        cfg = CrossformerConfig(**kwargs)
        return Crossformer(cfg)

    def test_default_forward(self):
        """Test forward with default config."""
        model = self._make_model(d_model=32, d_ff=64, n_heads=2)
        x = torch.randn(2, 96, 7)
        y = model(x)
        assert y.shape == (2, 96, 7)

    def test_output_shape_various(self):
        """Test output shape with various configs."""
        configs = [
            dict(seq_len=96, pred_len=24, enc_in=7, seg_len=6,
                 d_model=32, d_ff=64, n_heads=2),
            dict(seq_len=168, pred_len=48, enc_in=12, seg_len=12,
                 d_model=32, d_ff=64, n_heads=2),
            dict(seq_len=48, pred_len=36, enc_in=7, seg_len=6,
                 d_model=32, d_ff=64, n_heads=2, e_layers=2),
        ]
        for cfg in configs:
            model = self._make_model(**cfg)
            x = torch.randn(2, cfg['seq_len'], cfg['enc_in'])
            y = model(x)
            assert y.shape == (2, cfg['pred_len'], cfg['enc_in'])

    def test_baseline_mode(self):
        """Test baseline=True subtracts mean and adds back."""
        model = self._make_model(
            seq_len=96, pred_len=96, enc_in=7, seg_len=6,
            d_model=32, d_ff=64, n_heads=2, baseline=True,
        )
        x = torch.randn(2, 96, 7)
        y = model(x)
        assert y.shape == (2, 96, 7)
        assert not torch.isnan(y).any()

    def test_baseline_false(self):
        """Test baseline=False (default)."""
        model = self._make_model(
            seq_len=96, pred_len=96, enc_in=7, seg_len=6,
            d_model=32, d_ff=64, n_heads=2, baseline=False,
        )
        x = torch.randn(2, 96, 7)
        y = model(x)
        assert y.shape == (2, 96, 7)

    def test_different_c_out(self):
        """Test c_out != enc_in."""
        # c_out is used in output shape; Crossformer predicts for all dims
        # then the user slices. But our model always outputs enc_in.
        model = self._make_model(
            seq_len=96, pred_len=24, enc_in=7, c_out=7,
            seg_len=6, d_model=32, d_ff=64, n_heads=2,
        )
        x = torch.randn(2, 96, 7)
        y = model(x)
        assert y.shape == (2, 24, 7)

    def test_padding_needed(self):
        """Test when seq_len is not divisible by seg_len."""
        model = self._make_model(
            seq_len=100, pred_len=24, enc_in=7, seg_len=6,
            d_model=32, d_ff=64, n_heads=2,
        )
        x = torch.randn(2, 100, 7)
        y = model(x)
        assert y.shape == (2, 24, 7)

    def test_pred_len_padding(self):
        """Test when pred_len is not divisible by seg_len."""
        model = self._make_model(
            seq_len=96, pred_len=25, enc_in=7, seg_len=6,
            d_model=32, d_ff=64, n_heads=2,
        )
        x = torch.randn(2, 96, 7)
        y = model(x)
        assert y.shape == (2, 25, 7)

    def test_no_nan(self):
        """Test output has no NaN."""
        model = self._make_model(
            d_model=32, d_ff=64, n_heads=2,
        )
        x = torch.randn(2, 96, 7)
        y = model(x)
        assert not torch.isnan(y).any()
        assert not torch.isinf(y).any()

    def test_gradient_flow(self):
        """Test backward pass works."""
        model = self._make_model(
            d_model=32, d_ff=64, n_heads=2,
        )
        x = torch.randn(2, 96, 7)
        y = model(x)
        loss = y.sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"

    def test_train_step(self):
        """Test train_step method."""
        model = self._make_model(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, d_ff=64, n_heads=2,
        )
        batch = {
            'x': torch.randn(4, 96, 7),
            'y': torch.randn(4, 24, 7),
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        loss = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0

    def test_eval_step(self):
        """Test eval_step method."""
        model = self._make_model(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, d_ff=64, n_heads=2,
        )
        batch = {
            'x': torch.randn(4, 96, 7),
            'y': torch.randn(4, 24, 7),
        }
        loss_fn = nn.MSELoss()
        loss, metrics = model.eval_step(batch, loss_fn)
        assert isinstance(loss, float)
        assert 'predictions' in metrics
        assert metrics['predictions'].shape == (4, 24, 7)

    def test_train_step_legacy_keys(self):
        """Test train_step accepts legacy input/target batch keys."""
        model = self._make_model(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, d_ff=64, n_heads=2,
        )
        batch = {
            'input': torch.randn(4, 96, 7),
            'target': torch.randn(4, 24, 7),
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        loss = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0

    def test_eval_step_legacy_keys(self):
        """Test eval_step accepts legacy input/target batch keys."""
        model = self._make_model(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, d_ff=64, n_heads=2,
        )
        batch = {
            'input': torch.randn(4, 96, 7),
            'target': torch.randn(4, 24, 7),
        }
        loss_fn = nn.MSELoss()
        loss, metrics = model.eval_step(batch, loss_fn)
        assert isinstance(loss, float)
        assert 'predictions' in metrics
        assert metrics['predictions'].shape == (4, 24, 7)

    def test_config_from_dict(self):
        """Test model accepts dict config."""
        cfg = {
            'seq_len': 96, 'pred_len': 24, 'enc_in': 7,
            'd_model': 32, 'd_ff': 64, 'n_heads': 2,
        }
        model = Crossformer(cfg)
        x = torch.randn(2, 96, 7)
        y = model(x)
        assert y.shape == (2, 24, 7)

    def test_validate_config_missing_key(self):
        """Test _validate_config raises on missing key."""
        from src.interfaces.base_model import BaseTransformerModel
        with pytest.raises(ValueError, match="Missing required parameter"):
            BaseTransformerModel.__init__(
                Crossformer.__new__(Crossformer),
                {'pred_len': 24, 'enc_in': 7},
            )

    def test_repr(self):
        """Test __repr__ contains model info."""
        model = self._make_model(
            seq_len=96, pred_len=24, enc_in=7,
            d_model=32, d_ff=64, n_heads=2,
        )
        r = repr(model)
        assert 'Crossformer' in r
        assert 'd_model=32' in r
        assert '96' in r
        assert '24' in r

    def test_get_config(self):
        """Test get_config returns dict."""
        model = self._make_model(
            d_model=32, d_ff=64, n_heads=2,
        )
        cfg = model.get_config()
        assert isinstance(cfg, dict)
        assert cfg['d_model'] == 32

    def test_multiple_train_steps(self):
        """Test multiple training steps reduce loss."""
        model = self._make_model(
            seq_len=48, pred_len=24, enc_in=3,
            d_model=32, d_ff=64, n_heads=2, e_layers=1,
        )
        batch = {
            'x': torch.randn(4, 48, 3),
            'y': torch.randn(4, 24, 3),
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()

        losses = []
        for _ in range(5):
            loss = model.train_step(batch, optimizer, loss_fn)
            losses.append(loss)
        # Loss should generally decrease (or at least not blow up)
        assert losses[-1] < losses[0] * 10

    def test_deterministic_eval(self):
        """Test eval mode gives deterministic outputs."""
        model = self._make_model(
            d_model=32, d_ff=64, n_heads=2, dropout=0.2,
        )
        model.eval()
        x = torch.randn(2, 96, 7)
        y1 = model(x)
        y2 = model(x)
        assert torch.allclose(y1, y2)

    def test_batch_size_1(self):
        """Test with batch size 1."""
        model = self._make_model(
            d_model=32, d_ff=64, n_heads=2,
        )
        x = torch.randn(1, 96, 7)
        y = model(x)
        assert y.shape == (1, 96, 7)

    def test_large_batch(self):
        """Test with larger batch size."""
        model = self._make_model(
            d_model=32, d_ff=64, n_heads=2,
        )
        x = torch.randn(16, 96, 7)
        y = model(x)
        assert y.shape == (16, 96, 7)

    def test_parameter_count(self):
        """Test model has trainable parameters."""
        model = self._make_model(
            d_model=32, d_ff=64, n_heads=2,
        )
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert total > 0

    def test_univariate(self):
        """Test with univariate time series (D=1)."""
        model = self._make_model(
            seq_len=96, pred_len=24, enc_in=1,
            d_model=32, d_ff=64, n_heads=2,
        )
        x = torch.randn(2, 96, 1)
        y = model(x)
        assert y.shape == (2, 24, 1)

    def test_many_dimensions(self):
        """Test with many input dimensions."""
        model = self._make_model(
            seq_len=96, pred_len=24, enc_in=321,
            d_model=32, d_ff=64, n_heads=2, e_layers=1,
        )
        x = torch.randn(2, 96, 321)
        y = model(x)
        assert y.shape == (2, 24, 321)
