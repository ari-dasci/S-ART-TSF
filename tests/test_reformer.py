"""
Comprehensive test suite for the Reformer model.

Tests cover configuration validation, sub-modules (LSH & full attention,
chunked feed-forward, reversible / standard blocks, encoder), the full
model forward / train / eval, and numerical stability.
"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.reformer.config import ReformerConfig
from s_transformers_lib.models.reformer.model import Reformer
from s_transformers_lib.models.reformer.attention import LSHAttention, FullAttention, _look_adjacent, _hash_vectors
from s_transformers_lib.models.reformer.embed import DataEmbedding, PositionalEncoding
from s_transformers_lib.models.reformer.encoder import (
    ChunkedFeedForward,
    ReversibleBlock,
    StandardBlock,
    ReformerEncoder,
)


# ===================================================================== Config


class TestReformerConfig:

    def test_default_config(self):
        cfg = ReformerConfig()
        assert cfg.seq_len == 96
        assert cfg.pred_len == 24
        assert cfg.d_model == 512
        assert cfg.n_heads == 8
        assert cfg.n_layers == 6
        assert cfg.attention_type == 'lsh'
        assert cfg.use_reversible is True

    def test_custom_config(self):
        cfg = ReformerConfig(
            seq_len=192, pred_len=48, d_model=256, n_heads=4,
            n_layers=3, enc_in=4, c_out=4, attention_type='full',
            use_reversible=False,
        )
        assert cfg.seq_len == 192
        assert cfg.d_model == 256
        assert cfg.attention_type == 'full'
        assert cfg.use_reversible is False

    def test_validate_positive_seq_len(self):
        with pytest.raises(AssertionError):
            ReformerConfig(seq_len=-1).validate()

    def test_validate_d_model_divisibility(self):
        with pytest.raises(AssertionError):
            ReformerConfig(d_model=100, n_heads=8).validate()

    def test_validate_attention_type(self):
        with pytest.raises(AssertionError):
            ReformerConfig(attention_type='invalid').validate()

    def test_validate_n_buckets_even(self):
        with pytest.raises(AssertionError):
            ReformerConfig(n_buckets=7).validate()

    def test_validate_activation(self):
        with pytest.raises(AssertionError):
            ReformerConfig(activation='swish').validate()

    def test_validate_passes(self):
        cfg = ReformerConfig()
        assert cfg.validate() is cfg


# ================================================================= Embedding


class TestPositionalEncoding:

    def test_output_shape(self):
        pe = PositionalEncoding(d_model=64)
        x = torch.randn(2, 50, 64)
        out = pe(x)
        assert out.shape == x.shape

    def test_no_nan(self):
        pe = PositionalEncoding(d_model=64)
        out = pe(torch.randn(2, 50, 64))
        assert not torch.isnan(out).any()


class TestDataEmbedding:

    def test_output_shape(self):
        emb = DataEmbedding(c_in=7, d_model=64, dropout=0.0)
        x = torch.randn(2, 96, 7)
        out = emb(x)
        assert out.shape == (2, 96, 64)

    def test_no_nan(self):
        emb = DataEmbedding(c_in=7, d_model=64, dropout=0.0)
        out = emb(torch.randn(2, 96, 7))
        assert not torch.isnan(out).any()


# ============================================================= Attention helpers


class TestLookAdjacent:

    def test_identity_when_no_adjacent(self):
        x = torch.randn(2, 4, 8, 16)
        out = _look_adjacent(x, 0, 0)
        assert torch.equal(x, out)

    def test_output_shape(self):
        x = torch.randn(2, 4, 8, 16)
        out = _look_adjacent(x, 1, 0)
        assert out.shape == (2, 4, 16, 16)

    def test_output_shape_both_sides(self):
        x = torch.randn(2, 4, 8, 16)
        out = _look_adjacent(x, 1, 1)
        assert out.shape == (2, 4, 24, 16)


class TestHashVectors:

    def test_output_shape(self):
        vecs = torch.randn(6, 32, 16)  # BH=6, L=32, dk=16
        buckets = _hash_vectors(vecs, n_buckets=8, n_hashes=4)
        assert buckets.shape == (6, 4, 32)

    def test_bucket_range(self):
        vecs = torch.randn(4, 64, 32)
        n_buckets = 16
        buckets = _hash_vectors(vecs, n_buckets=n_buckets, n_hashes=2)
        assert (buckets >= 0).all()
        assert (buckets < n_buckets).all()


# ================================================================ LSH Attention


class TestLSHAttention:

    def test_output_shape(self):
        attn = LSHAttention(d_model=64, n_heads=4, n_hashes=2, chunk_len=16)
        x = torch.randn(2, 32, 64)
        out = attn(x)
        assert out.shape == x.shape

    def test_no_nan(self):
        attn = LSHAttention(d_model=64, n_heads=4, n_hashes=2, chunk_len=16)
        out = attn(torch.randn(2, 32, 64))
        assert not torch.isnan(out).any()

    def test_different_n_hashes(self):
        for nh in [1, 2, 4]:
            attn = LSHAttention(d_model=64, n_heads=4, n_hashes=nh, chunk_len=16)
            out = attn(torch.randn(2, 32, 64))
            assert out.shape == (2, 32, 64)

    def test_custom_n_buckets(self):
        attn = LSHAttention(d_model=64, n_heads=4, n_hashes=2,
                            n_buckets=8, chunk_len=16)
        out = attn(torch.randn(2, 32, 64))
        assert out.shape == (2, 32, 64)

    def test_short_sequence(self):
        attn = LSHAttention(d_model=64, n_heads=4, n_hashes=2, chunk_len=32)
        out = attn(torch.randn(2, 10, 64))
        assert out.shape == (2, 10, 64)

    def test_multi_head(self):
        for nh in [1, 2, 8]:
            attn = LSHAttention(d_model=64, n_heads=nh, n_hashes=2, chunk_len=16)
            out = attn(torch.randn(2, 32, 64))
            assert out.shape == (2, 32, 64)

    def test_gradient_flow(self):
        attn = LSHAttention(d_model=64, n_heads=4, n_hashes=2, chunk_len=16)
        x = torch.randn(2, 32, 64, requires_grad=True)
        out = attn(x)
        out.sum().backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    def test_non_divisible_seq_len(self):
        """seq_len that doesn't divide chunk_len should still work (padding)."""
        attn = LSHAttention(d_model=64, n_heads=4, n_hashes=2, chunk_len=16)
        out = attn(torch.randn(2, 37, 64))
        assert out.shape == (2, 37, 64)


# ============================================================= Full Attention


class TestFullAttention:

    def test_output_shape(self):
        attn = FullAttention(d_model=64, n_heads=4)
        out = attn(torch.randn(2, 32, 64))
        assert out.shape == (2, 32, 64)

    def test_no_nan(self):
        attn = FullAttention(d_model=64, n_heads=4)
        out = attn(torch.randn(2, 32, 64))
        assert not torch.isnan(out).any()

    def test_gradient_flow(self):
        attn = FullAttention(d_model=64, n_heads=4)
        x = torch.randn(2, 32, 64, requires_grad=True)
        out = attn(x)
        out.sum().backward()
        assert x.grad is not None


# ========================================================= Feed-forward


class TestChunkedFeedForward:

    def test_output_shape(self):
        ff = ChunkedFeedForward(d_model=64, d_ff=256)
        out = ff(torch.randn(2, 32, 64))
        assert out.shape == (2, 32, 64)

    def test_chunked_training(self):
        ff = ChunkedFeedForward(d_model=64, d_ff=256, chunk_size=16)
        ff.train()
        out = ff(torch.randn(2, 32, 64))
        assert out.shape == (2, 32, 64)

    def test_no_chunking_eval(self):
        ff = ChunkedFeedForward(d_model=64, d_ff=256, chunk_size=16)
        ff.eval()
        out = ff(torch.randn(2, 32, 64))
        assert out.shape == (2, 32, 64)

    def test_relu_activation(self):
        ff = ChunkedFeedForward(d_model=64, d_ff=256, activation='relu')
        out = ff(torch.randn(2, 32, 64))
        assert out.shape == (2, 32, 64)


# ============================================================ Blocks


class TestReversibleBlock:

    def test_output_shapes(self):
        attn = LSHAttention(d_model=64, n_heads=4, n_hashes=1, chunk_len=16)
        ff = ChunkedFeedForward(d_model=64, d_ff=256)
        blk = ReversibleBlock(attn, ff, d_model=64, dropout=0.0)
        x1 = torch.randn(2, 32, 64)
        x2 = torch.randn(2, 32, 64)
        y1, y2 = blk(x1, x2)
        assert y1.shape == x1.shape
        assert y2.shape == x2.shape

    def test_streams_differ(self):
        attn = FullAttention(d_model=64, n_heads=4)
        ff = ChunkedFeedForward(d_model=64, d_ff=256)
        blk = ReversibleBlock(attn, ff, d_model=64, dropout=0.0)
        x = torch.randn(2, 32, 64)
        y1, y2 = blk(x, x.clone())
        assert not torch.equal(y1, y2)


class TestStandardBlock:

    def test_output_shape(self):
        attn = FullAttention(d_model=64, n_heads=4)
        ff = ChunkedFeedForward(d_model=64, d_ff=256)
        blk = StandardBlock(attn, ff, d_model=64, dropout=0.0)
        out = blk(torch.randn(2, 32, 64))
        assert out.shape == (2, 32, 64)


# ============================================================ Encoder


class TestReformerEncoder:

    def _make_blocks(self, n_layers, reversible, d=64, h=4):
        blocks = []
        for _ in range(n_layers):
            attn = FullAttention(d, h)
            ff = ChunkedFeedForward(d, d * 4)
            if reversible:
                blocks.append(ReversibleBlock(attn, ff, d, 0.0))
            else:
                blocks.append(StandardBlock(attn, ff, d, 0.0))
        return blocks

    def test_reversible_output_shape(self):
        blocks = self._make_blocks(2, reversible=True)
        enc = ReformerEncoder(blocks, d_model=64, use_reversible=True)
        out = enc(torch.randn(2, 32, 64))
        assert out.shape == (2, 32, 64)

    def test_standard_output_shape(self):
        blocks = self._make_blocks(2, reversible=False)
        enc = ReformerEncoder(blocks, d_model=64, use_reversible=False)
        out = enc(torch.randn(2, 32, 64))
        assert out.shape == (2, 32, 64)

    def test_gradient_checkpointing(self):
        blocks = self._make_blocks(2, reversible=True)
        enc = ReformerEncoder(blocks, 64, True, use_gradient_checkpointing=True)
        x = torch.randn(2, 32, 64, requires_grad=True)
        enc.train()
        out = enc(x)
        out.sum().backward()
        assert x.grad is not None


# ============================================================ Full model


class TestReformerModel:

    def _small_config(self, **overrides):
        defaults = dict(
            seq_len=32, pred_len=8, enc_in=4, c_out=4,
            d_model=64, d_ff=128, n_heads=4, n_layers=2,
            n_hashes=2, chunk_len=16, dropout=0.0, attn_dropout=0.0,
        )
        defaults.update(overrides)
        return ReformerConfig(**defaults)

    def test_initialization(self):
        model = Reformer(self._small_config())
        assert isinstance(model, nn.Module)

    def test_forward_lsh(self):
        cfg = self._small_config(attention_type='lsh')
        model = Reformer(cfg)
        model.eval()
        out = model(torch.randn(2, 32, 4))
        assert out.shape == (2, 8, 4)
        assert not torch.isnan(out).any()

    def test_forward_full(self):
        cfg = self._small_config(attention_type='full')
        model = Reformer(cfg)
        model.eval()
        out = model(torch.randn(2, 32, 4))
        assert out.shape == (2, 8, 4)
        assert not torch.isnan(out).any()

    def test_forward_reversible(self):
        cfg = self._small_config(use_reversible=True)
        model = Reformer(cfg)
        model.eval()
        out = model(torch.randn(2, 32, 4))
        assert out.shape == (2, 8, 4)

    def test_forward_non_reversible(self):
        cfg = self._small_config(use_reversible=False)
        model = Reformer(cfg)
        model.eval()
        out = model(torch.randn(2, 32, 4))
        assert out.shape == (2, 8, 4)

    def test_train_mode(self):
        model = Reformer(self._small_config())
        model.train()
        assert model.training

    def test_eval_mode(self):
        model = Reformer(self._small_config())
        model.eval()
        assert not model.training

    def test_train_step(self):
        cfg = self._small_config()
        model = Reformer(cfg)
        x = torch.randn(2, 32, 4)
        y = torch.randn(2, 8, 4)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = model.train_step((x, y), optimizer, nn.MSELoss(), device='cpu')
        assert isinstance(loss, float)
        assert not torch.isnan(torch.tensor(loss))

    def test_eval_step(self):
        cfg = self._small_config()
        model = Reformer(cfg)
        x = torch.randn(2, 32, 4)
        y = torch.randn(2, 8, 4)
        loss, metrics = model.eval_step((x, y), nn.MSELoss(), device='cpu')
        assert isinstance(loss, float)
        assert 'mse' in metrics and 'mae' in metrics

    def test_get_predictions(self):
        cfg = self._small_config()
        model = Reformer(cfg)
        preds = model.get_predictions(torch.randn(2, 32, 4))
        assert preds.shape == (2, 8, 4)
        assert not torch.isnan(preds).any()

    def test_different_io_dims(self):
        cfg = self._small_config(enc_in=12, c_out=3)
        model = Reformer(cfg)
        model.eval()
        out = model(torch.randn(2, 32, 12))
        assert out.shape == (2, 8, 3)

    def test_repr_params(self):
        model = Reformer(self._small_config())
        params = model._repr_params()
        labels = [p[0] for p in params]
        assert 'd_model' in labels
        assert 'n_hashes' in labels

    def test_config_type_check(self):
        with pytest.raises(TypeError):
            Reformer(config={'d_model': 64})

    def test_gradient_checkpointing_model(self):
        cfg = self._small_config(use_gradient_checkpointing=True)
        model = Reformer(cfg)
        model.train()
        x = torch.randn(2, 32, 4)
        y = torch.randn(2, 8, 4)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = model.train_step((x, y), optimizer, nn.MSELoss(), device='cpu')
        assert isinstance(loss, float)

    def test_chunked_ff(self):
        cfg = self._small_config(ff_chunk_size=16)
        model = Reformer(cfg)
        model.train()
        out = model(torch.randn(2, 32, 4))
        assert out.shape == (2, 8, 4)


# ====================================================== Numerical stability


class TestNumericalStability:

    def _model(self, **kw):
        defaults = dict(
            seq_len=32, pred_len=8, enc_in=4, c_out=4,
            d_model=64, d_ff=128, n_heads=4, n_layers=2,
            n_hashes=2, chunk_len=16, dropout=0.0, attn_dropout=0.0,
        )
        defaults.update(kw)
        return Reformer(ReformerConfig(**defaults))

    def test_no_nan(self):
        model = self._model()
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(4, 32, 4))
        assert not torch.isnan(out).any()

    def test_no_inf(self):
        model = self._model()
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(4, 32, 4))
        assert not torch.isinf(out).any()

    def test_extreme_values(self):
        model = self._model()
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(4, 32, 4) * 1e4)
        assert not torch.isinf(out).any()

    def test_training_stability(self):
        model = self._model()
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        for _ in range(5):
            x = torch.randn(2, 32, 4)
            y = torch.randn(2, 8, 4)
            loss = model.train_step((x, y), optimizer, loss_fn, device='cpu')
            assert not torch.isnan(torch.tensor(loss))

    def test_gradient_flow_e2e(self):
        model = self._model()
        model.train()
        x = torch.randn(2, 32, 4, requires_grad=True)
        out = model(x)
        out.sum().backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
