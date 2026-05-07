"""
Comprehensive test suite for the Scaleformer model.

Tests cover configuration validation, sub-modules (embeddings, attention,
encoder, decoder, downsampler), the full multi-scale model forward / train /
eval, and numerical stability.
"""

import pytest
import torch
import torch.nn as nn

from src.models.scaleformer.config import ScaleformerConfig
from src.models.scaleformer.model import Scaleformer, MovingAvgDownsample
from src.models.scaleformer.embed import (
    TokenEmbedding,
    ScaleAwarePositionalEmbedding,
    ScaleAwareTemporalEmbedding,
    ScaleAwareDataEmbedding,
)
from src.models.scaleformer.attention import MultiHeadAttention
from src.models.scaleformer.encoder import EncoderLayer, Encoder
from src.models.scaleformer.decoder import DecoderLayer, Decoder


# =====================================================================
#  Helpers
# =====================================================================

B, SEQ, PRED, LABEL = 2, 96, 24, 48
C_IN, C_OUT, D_MODEL, N_HEADS = 7, 7, 64, 4
D_FF, N_TIME = 128, 4
SCALES = [8, 4, 2, 1]


class _DummyScaleformerBackbone(nn.Module):
    """Simple custom backbone used for dependency-injection tests."""

    def __init__(self, d_model: int, c_out: int):
        super().__init__()
        self.proj = nn.Linear(d_model, c_out)

    def forward(self, enc_emb: torch.Tensor, dec_emb: torch.Tensor) -> torch.Tensor:
        del enc_emb
        return self.proj(dec_emb)


class _DummyScaleformerTupleBackbone(nn.Module):
    """Custom backbone that returns a tuple to validate contract handling."""

    def __init__(self, d_model: int, c_out: int):
        super().__init__()
        self.proj = nn.Linear(d_model, c_out)

    def forward(self, enc_emb: torch.Tensor, dec_emb: torch.Tensor):
        del enc_emb
        return self.proj(dec_emb), {"aux": None}


def _make_config(**overrides) -> ScaleformerConfig:
    defaults = dict(
        seq_len=SEQ, label_len=LABEL, pred_len=PRED,
        enc_in=C_IN, dec_in=C_IN, c_out=C_OUT,
        d_model=D_MODEL, d_ff=D_FF, n_heads=N_HEADS,
        e_layers=1, d_layers=1, dropout=0.0,
        scales=SCALES, scale_factor=2, n_time_features=N_TIME,
    )
    defaults.update(overrides)
    return ScaleformerConfig(**defaults)


def _make_batch(config: ScaleformerConfig, device: str = "cpu"):
    """Return (x_enc, x_mark_enc, x_dec, x_mark_dec, y)."""
    c = config
    x_enc = torch.randn(B, c.seq_len, c.enc_in, device=device)
    x_mark_enc = torch.randn(B, c.seq_len, c.n_time_features, device=device)
    y = torch.randn(B, c.pred_len, c.c_out, device=device)
    # decoder input: label part (from encoder tail) + zero padding
    label_part = x_enc[:, -c.label_len:, :]
    dec_zeros = torch.zeros(B, c.pred_len, c.dec_in, device=device)
    x_dec = torch.cat([label_part, dec_zeros], dim=1)
    x_mark_dec = torch.randn(B, c.label_len + c.pred_len, c.n_time_features, device=device)
    return x_enc, x_mark_enc, x_dec, x_mark_dec, y


# =====================================================================
#  Config
# =====================================================================


class TestScaleformerConfig:

    def test_default_config(self):
        cfg = ScaleformerConfig()
        assert cfg.seq_len == 96
        assert cfg.label_len == 48
        assert cfg.pred_len == 24
        assert cfg.d_model == 512
        assert cfg.n_heads == 8

    def test_custom_config(self):
        cfg = ScaleformerConfig(seq_len=192, pred_len=48, d_model=256, n_heads=4)
        assert cfg.seq_len == 192
        assert cfg.d_model == 256

    def test_validate_passes(self):
        cfg = _make_config()
        assert cfg.validate() is cfg

    def test_validate_seq_len(self):
        with pytest.raises(AssertionError):
            _make_config(seq_len=-1).validate()

    def test_validate_d_model_divisibility(self):
        with pytest.raises(AssertionError):
            _make_config(d_model=100, n_heads=8).validate()

    def test_validate_activation(self):
        with pytest.raises(AssertionError):
            _make_config(activation="swish").validate()

    def test_validate_scales_descending(self):
        with pytest.raises(AssertionError):
            _make_config(scales=[1, 2, 4]).validate()

    def test_validate_scales_empty(self):
        with pytest.raises(AssertionError):
            _make_config(scales=[]).validate()

    def test_validate_seq_divisible_by_coarsest(self):
        with pytest.raises(AssertionError):
            _make_config(seq_len=97, scales=[8, 4, 2, 1]).validate()

    def test_validate_pred_divisible_by_coarsest(self):
        with pytest.raises(AssertionError):
            _make_config(pred_len=25, scales=[8, 4, 2, 1]).validate()

    def test_validate_label_len_le_seq_len(self):
        with pytest.raises(AssertionError):
            _make_config(seq_len=96, label_len=128).validate()

    def test_validate_scale_factor(self):
        with pytest.raises(AssertionError):
            _make_config(scale_factor=1).validate()


# =====================================================================
#  Token Embedding
# =====================================================================


class TestTokenEmbedding:

    def test_output_shape(self):
        emb = TokenEmbedding(c_in=C_IN, d_model=D_MODEL)
        out = emb(torch.randn(B, SEQ, C_IN))
        assert out.shape == (B, SEQ, D_MODEL)

    def test_no_nan(self):
        emb = TokenEmbedding(c_in=C_IN, d_model=D_MODEL)
        assert not torch.isnan(emb(torch.randn(B, SEQ, C_IN))).any()


# =====================================================================
#  Scale-Aware Positional Embedding
# =====================================================================


class TestScaleAwarePositionalEmbedding:

    def test_shape_scale_1(self):
        pe = ScaleAwarePositionalEmbedding(d_model=D_MODEL)
        out = pe(torch.randn(B, SEQ, D_MODEL), scale=1)
        assert out.shape == (1, SEQ, D_MODEL)

    def test_shape_scale_4(self):
        pe = ScaleAwarePositionalEmbedding(d_model=D_MODEL)
        L = SEQ // 4
        out = pe(torch.randn(B, L, D_MODEL), scale=4)
        assert out.shape == (1, L, D_MODEL)

    def test_different_scales_differ(self):
        pe = ScaleAwarePositionalEmbedding(d_model=D_MODEL)
        out1 = pe(torch.randn(B, 12, D_MODEL), scale=1)
        out4 = pe(torch.randn(B, 12, D_MODEL), scale=4)
        assert not torch.allclose(out1, out4)


# =====================================================================
#  Scale-Aware Temporal Embedding
# =====================================================================


class TestScaleAwareTemporalEmbedding:

    def test_output_shape(self):
        te = ScaleAwareTemporalEmbedding(d_model=D_MODEL, n_time_features=N_TIME)
        out = te(torch.randn(B, SEQ, N_TIME), scale=1)
        assert out.shape == (B, SEQ, D_MODEL)

    def test_scale_feature_differs(self):
        te = ScaleAwareTemporalEmbedding(d_model=D_MODEL, n_time_features=N_TIME)
        x = torch.randn(B, SEQ, N_TIME)
        out1 = te(x, scale=1)
        out4 = te(x, scale=4)
        assert not torch.allclose(out1, out4)


# =====================================================================
#  Scale-Aware Data Embedding
# =====================================================================


class TestScaleAwareDataEmbedding:

    def test_encoder_shape(self):
        emb = ScaleAwareDataEmbedding(C_IN, D_MODEL, N_TIME, 0.0, is_decoder=False)
        x = torch.randn(B, SEQ, C_IN)
        mark = torch.randn(B, SEQ, N_TIME)
        out = emb(x, mark, scale=1, first_scale=8, label_len_scaled=0)
        assert out.shape == (B, SEQ, D_MODEL)

    def test_decoder_shape(self):
        emb = ScaleAwareDataEmbedding(C_IN, D_MODEL, N_TIME, 0.0, is_decoder=True)
        L = LABEL + PRED
        x = torch.randn(B, L, C_IN)
        mark = torch.randn(B, L, N_TIME)
        out = emb(x, mark, scale=1, first_scale=8, label_len_scaled=LABEL)
        assert out.shape == (B, L, D_MODEL)

    def test_decoder_adds_indicator_channel(self):
        emb = ScaleAwareDataEmbedding(C_IN, D_MODEL, N_TIME, 0.0, is_decoder=True)
        # The decoder TokenEmbedding takes (C_IN + 1) channels
        assert emb.token_embed.conv.in_channels == C_IN + 1


# =====================================================================
#  MultiHeadAttention
# =====================================================================


class TestMultiHeadAttention:

    def test_self_attention_shape(self):
        attn = MultiHeadAttention(D_MODEL, N_HEADS, 0.0)
        x = torch.randn(B, SEQ, D_MODEL)
        out = attn(x, x, x)
        assert out.shape == (B, SEQ, D_MODEL)

    def test_cross_attention_shape(self):
        attn = MultiHeadAttention(D_MODEL, N_HEADS, 0.0)
        q = torch.randn(B, LABEL + PRED, D_MODEL)
        kv = torch.randn(B, SEQ, D_MODEL)
        out = attn(q, kv, kv)
        assert out.shape == (B, LABEL + PRED, D_MODEL)

    def test_causal(self):
        attn = MultiHeadAttention(D_MODEL, N_HEADS, 0.0)
        x = torch.randn(B, 16, D_MODEL)
        out = attn(x, x, x, is_causal=True)
        assert out.shape == (B, 16, D_MODEL)

    def test_no_nan(self):
        attn = MultiHeadAttention(D_MODEL, N_HEADS, 0.0)
        x = torch.randn(B, SEQ, D_MODEL)
        assert not torch.isnan(attn(x, x, x)).any()


# =====================================================================
#  Encoder
# =====================================================================


class TestEncoder:

    def test_encoder_layer_shape(self):
        layer = EncoderLayer(D_MODEL, N_HEADS, D_FF, 0.0)
        x = torch.randn(B, SEQ, D_MODEL)
        out = layer(x)
        assert out.shape == (B, SEQ, D_MODEL)

    def test_encoder_shape(self):
        enc = Encoder(
            [EncoderLayer(D_MODEL, N_HEADS, D_FF, 0.0) for _ in range(2)],
            d_model=D_MODEL,
        )
        out = enc(torch.randn(B, SEQ, D_MODEL))
        assert out.shape == (B, SEQ, D_MODEL)

    def test_encoder_no_nan(self):
        enc = Encoder(
            [EncoderLayer(D_MODEL, N_HEADS, D_FF, 0.0)], d_model=D_MODEL,
        )
        assert not torch.isnan(enc(torch.randn(B, SEQ, D_MODEL))).any()


# =====================================================================
#  Decoder
# =====================================================================


class TestDecoder:

    def test_decoder_layer_shape(self):
        layer = DecoderLayer(D_MODEL, N_HEADS, D_FF, 0.0)
        x = torch.randn(B, LABEL + PRED, D_MODEL)
        mem = torch.randn(B, SEQ, D_MODEL)
        out = layer(x, mem)
        assert out.shape == (B, LABEL + PRED, D_MODEL)

    def test_decoder_shape(self):
        dec = Decoder(
            [DecoderLayer(D_MODEL, N_HEADS, D_FF, 0.0)],
            d_model=D_MODEL, c_out=C_OUT,
        )
        x = torch.randn(B, LABEL + PRED, D_MODEL)
        mem = torch.randn(B, SEQ, D_MODEL)
        out = dec(x, mem)
        assert out.shape == (B, LABEL + PRED, C_OUT)

    def test_decoder_no_nan(self):
        dec = Decoder(
            [DecoderLayer(D_MODEL, N_HEADS, D_FF, 0.0)],
            d_model=D_MODEL, c_out=C_OUT,
        )
        x = torch.randn(B, LABEL + PRED, D_MODEL)
        mem = torch.randn(B, SEQ, D_MODEL)
        assert not torch.isnan(dec(x, mem)).any()


# =====================================================================
#  MovingAvgDownsample
# =====================================================================


class TestMovingAvgDownsample:

    def test_identity_scale_1(self):
        mv = MovingAvgDownsample()
        x = torch.randn(B, SEQ, C_IN)
        out = mv(x, scale=1)
        assert torch.equal(out, x)

    def test_shape_scale_4(self):
        mv = MovingAvgDownsample()
        x = torch.randn(B, SEQ, C_IN)
        out = mv(x, scale=4)
        assert out.shape == (B, SEQ // 4, C_IN)

    def test_none_input(self):
        mv = MovingAvgDownsample()
        assert mv(None, scale=4) is None

    def test_preserves_mean_approx(self):
        mv = MovingAvgDownsample()
        x = torch.randn(B, SEQ, C_IN)
        out = mv(x, scale=4)
        # mean over time should be close
        assert torch.allclose(
            x.mean(dim=1), out.mean(dim=1), atol=0.5
        )


# =====================================================================
#  Full Model – initialization
# =====================================================================


class TestScaleformerInit:

    def test_creation(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        assert isinstance(model, Scaleformer)

    def test_has_components(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        assert hasattr(model, "enc_embedding")
        assert hasattr(model, "dec_embedding")
        assert hasattr(model, "encoder")
        assert hasattr(model, "decoder")
        assert hasattr(model, "mv")

    def test_multiscale_requires_matching_dims(self):
        """Multi-scale mode requires enc_in == dec_in == c_out."""
        with pytest.raises(AssertionError):
            cfg = _make_config(enc_in=12, dec_in=12, c_out=5)
            Scaleformer(cfg)

    def test_parameter_count_positive(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_all_params_trainable(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        for p in model.parameters():
            assert p.requires_grad

    def test_invalid_config_type(self):
        with pytest.raises(TypeError):
            Scaleformer({"d_model": 64})

    def test_repr(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        r = repr(model)
        assert "Scaleformer" in r
        assert "scales" in r

    def test_custom_backbone_injection(self):
        cfg = _make_config()
        backbone = _DummyScaleformerBackbone(cfg.d_model, cfg.c_out)
        model = Scaleformer(cfg, backbone=backbone)
        assert model.backbone is backbone


# =====================================================================
#  Full Model – forward pass
# =====================================================================


class TestScaleformerForward:

    @pytest.fixture()
    def model_and_batch(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        model.eval()
        batch = _make_batch(cfg)
        return model, batch, cfg

    def test_output_shape(self, model_and_batch):
        model, (x_enc, x_mark_enc, x_dec, x_mark_dec, _), cfg = model_and_batch
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, cfg.pred_len, cfg.c_out)

    def test_all_scales_output(self, model_and_batch):
        model, (x_enc, x_mark_enc, x_dec, x_mark_dec, _), cfg = model_and_batch
        outputs = model(x_enc, x_mark_enc, x_dec, x_mark_dec, return_all_scales=True)
        assert len(outputs) == len(cfg.scales)
        for out, scale in zip(outputs, cfg.scales):
            expected = (B, cfg.pred_len // scale, cfg.c_out)
            assert out.shape == expected, f"scale={scale}: {out.shape} != {expected}"

    def test_no_nan(self, model_and_batch):
        model, (x_enc, x_mark_enc, x_dec, x_mark_dec, _), _ = model_and_batch
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_single_scale(self):
        cfg = _make_config(scales=[1])
        model = Scaleformer(cfg)
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_two_scales(self):
        cfg = _make_config(scales=[2, 1])
        model = Scaleformer(cfg)
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_different_predictions(self):
        """Different inputs should produce different outputs."""
        cfg = _make_config()
        model = Scaleformer(cfg)
        model.eval()
        b1 = _make_batch(cfg)
        b2 = _make_batch(cfg)
        o1 = model(*b1[:4])
        o2 = model(*b2[:4])
        assert not torch.allclose(o1, o2)

    def test_stdev_norm(self):
        cfg = _make_config(use_stdev_norm=True)
        model = Scaleformer(cfg)
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, cfg.pred_len, cfg.c_out)
        assert not torch.isnan(out).any()

    def test_custom_backbone_output_shape(self):
        cfg = _make_config()
        model = Scaleformer(
            cfg,
            backbone=_DummyScaleformerBackbone(cfg.d_model, cfg.c_out),
        )
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, cfg.pred_len, cfg.c_out)

    def test_custom_tuple_backbone_output_shape(self):
        cfg = _make_config()
        model = Scaleformer(
            cfg,
            backbone=_DummyScaleformerTupleBackbone(cfg.d_model, cfg.c_out),
        )
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, cfg.pred_len, cfg.c_out)


# =====================================================================
#  Full Model – backward pass & training
# =====================================================================


class TestScaleformerTraining:

    def test_backward(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        loss = nn.MSELoss()(out, y)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_no_nan_gradients(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        loss = nn.MSELoss()(out, y)
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert not torch.isnan(p.grad).any(), f"NaN gradient in {name}"

    def test_train_step(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()

        batch = {
            "x": torch.randn(B, cfg.seq_len, cfg.enc_in),
            "x_mark": torch.randn(B, cfg.seq_len, cfg.n_time_features),
            "y": torch.randn(B, cfg.pred_len, cfg.c_out),
            "y_mark": torch.randn(B, cfg.label_len + cfg.pred_len, cfg.n_time_features),
            "y_full": torch.randn(B, cfg.label_len + cfg.pred_len, cfg.dec_in),
        }
        loss = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0

    def test_eval_step(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        loss_fn = nn.MSELoss()

        batch = {
            "x": torch.randn(B, cfg.seq_len, cfg.enc_in),
            "x_mark": torch.randn(B, cfg.seq_len, cfg.n_time_features),
            "y": torch.randn(B, cfg.pred_len, cfg.c_out),
            "y_mark": torch.randn(B, cfg.label_len + cfg.pred_len, cfg.n_time_features),
            "y_full": torch.randn(B, cfg.label_len + cfg.pred_len, cfg.dec_in),
        }
        loss_val, metrics = model.eval_step(batch, loss_fn)
        assert isinstance(loss_val, float)
        assert "mse" in metrics
        assert "mae" in metrics

    def test_loss_decreases(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        loss_fn = nn.MSELoss()

        batch = {
            "x": torch.randn(B, cfg.seq_len, cfg.enc_in),
            "x_mark": torch.randn(B, cfg.seq_len, cfg.n_time_features),
            "y": torch.randn(B, cfg.pred_len, cfg.c_out),
            "y_mark": torch.randn(B, cfg.label_len + cfg.pred_len, cfg.n_time_features),
            "y_full": torch.randn(B, cfg.label_len + cfg.pred_len, cfg.dec_in),
        }
        losses = [model.train_step(batch, optimizer, loss_fn) for _ in range(20)]
        assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]} → {losses[-1]}"


# =====================================================================
#  Numerical Stability
# =====================================================================


class TestNumericalStability:

    def test_large_input(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc * 100, x_mark_enc, x_dec * 100, x_mark_dec)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_small_input(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc * 1e-6, x_mark_enc, x_dec * 1e-6, x_mark_dec)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_constant_input(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        model.eval()
        x_enc = torch.ones(B, cfg.seq_len, cfg.enc_in)
        x_mark_enc = torch.zeros(B, cfg.seq_len, cfg.n_time_features)
        x_dec = torch.ones(B, cfg.label_len + cfg.pred_len, cfg.dec_in)
        x_mark_dec = torch.zeros(B, cfg.label_len + cfg.pred_len, cfg.n_time_features)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_batch_size_1(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        model.eval()
        x_enc = torch.randn(1, cfg.seq_len, cfg.enc_in)
        x_mark_enc = torch.randn(1, cfg.seq_len, cfg.n_time_features)
        x_dec = torch.randn(1, cfg.label_len + cfg.pred_len, cfg.dec_in)
        x_mark_dec = torch.randn(1, cfg.label_len + cfg.pred_len, cfg.n_time_features)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (1, cfg.pred_len, cfg.c_out)

    def test_large_batch(self):
        cfg = _make_config()
        model = Scaleformer(cfg)
        model.eval()
        x_enc = torch.randn(16, cfg.seq_len, cfg.enc_in)
        x_mark_enc = torch.randn(16, cfg.seq_len, cfg.n_time_features)
        x_dec = torch.randn(16, cfg.label_len + cfg.pred_len, cfg.dec_in)
        x_mark_dec = torch.randn(16, cfg.label_len + cfg.pred_len, cfg.n_time_features)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (16, cfg.pred_len, cfg.c_out)


# =====================================================================
#  Variations & edge cases
# =====================================================================


class TestScaleformerVariations:

    def test_relu_activation(self):
        cfg = _make_config(activation="relu")
        model = Scaleformer(cfg)
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, cfg.pred_len, cfg.c_out)

    def test_deeper_model(self):
        cfg = _make_config(e_layers=3, d_layers=2)
        model = Scaleformer(cfg)
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, cfg.pred_len, cfg.c_out)

    def test_different_enc_dec_features(self):
        cfg = _make_config(enc_in=12, dec_in=12, c_out=12)
        model = Scaleformer(cfg)
        model.eval()
        x_enc = torch.randn(B, cfg.seq_len, 12)
        x_mark_enc = torch.randn(B, cfg.seq_len, N_TIME)
        label_part = x_enc[:, -cfg.label_len:, :]
        x_dec = torch.cat([label_part, torch.zeros(B, cfg.pred_len, 12)], dim=1)
        x_mark_dec = torch.randn(B, cfg.label_len + cfg.pred_len, N_TIME)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, cfg.pred_len, 12)

    def test_longer_sequence(self):
        cfg = _make_config(seq_len=192, label_len=96, pred_len=48, scales=[8, 4, 2, 1])
        model = Scaleformer(cfg)
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, 48, cfg.c_out)

    def test_fewer_scales(self):
        cfg = _make_config(scales=[4, 2, 1])
        model = Scaleformer(cfg)
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, cfg.pred_len, cfg.c_out)

    def test_more_heads(self):
        cfg = _make_config(d_model=128, n_heads=8, d_ff=256)
        model = Scaleformer(cfg)
        model.eval()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, cfg.pred_len, cfg.c_out)

    def test_with_dropout(self):
        cfg = _make_config(dropout=0.1)
        model = Scaleformer(cfg)
        model.train()
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, cfg.pred_len, cfg.c_out)
