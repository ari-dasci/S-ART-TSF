"""
Comprehensive test suite for the Spacetimeformer model.

Tests cover configuration validation, sub-modules (embeddings, attention,
encoder, decoder), the full model forward / train / eval, numerical
stability, and architecture variations.
"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.spacetimeformer.config import SpacetimeformerConfig
from s_transformers_lib.models.spacetimeformer.model import Spacetimeformer
from s_transformers_lib.models.spacetimeformer.embed import (
    Time2Vec,
    ConvBlock,
    Normalization,
    SpacetimeformerEmbedding,
    flatten_spatiotemporal,
    fold_for_pred,
)
from s_transformers_lib.models.spacetimeformer.attention import (
    FullAttention,
    AttentionLayer,
    localize,
    reverse_localize,
    window_time,
    reverse_window_time,
    make_self_mask_from_seq,
    make_cross_mask_from_seq,
)
from s_transformers_lib.models.spacetimeformer.encoder import EncoderLayer, Encoder
from s_transformers_lib.models.spacetimeformer.decoder import DecoderLayer, Decoder


# =====================================================================
#  Helpers
# =====================================================================

B, SEQ, PRED, LABEL = 2, 32, 16, 16
ENC_IN, DEC_IN, C_OUT = 3, 3, 3
D_MODEL, N_HEADS, D_QK, D_V = 64, 4, 16, 16
D_FF, D_X = 128, 4
TIME_EMB_DIM = 6


def _make_config(**overrides) -> SpacetimeformerConfig:
    defaults = dict(
        seq_len=SEQ, label_len=LABEL, pred_len=PRED,
        enc_in=ENC_IN, dec_in=DEC_IN, c_out=C_OUT,
        d_model=D_MODEL, d_ff=D_FF, d_qk=D_QK, d_v=D_V,
        n_heads=N_HEADS, e_layers=1, d_layers=1,
        d_x=D_X, time_emb_dim=TIME_EMB_DIM,
        dropout_emb=0.0, dropout_ff=0.0,
        dropout_attn_out=0.0, dropout_qkv=0.0,
        max_seq_len=512,
    )
    defaults.update(overrides)
    return SpacetimeformerConfig(**defaults)


def _make_batch(config: SpacetimeformerConfig, device: str = "cpu"):
    """Return (x_enc, x_mark_enc, x_dec, x_mark_dec, y)."""
    c = config
    x_enc = torch.randn(B, c.seq_len, c.enc_in, device=device)
    x_mark_enc = torch.randn(B, c.seq_len, c.d_x, device=device)
    y = torch.randn(B, c.pred_len, c.c_out, device=device)
    # decoder input: label part + zero padding
    label_part = x_enc[:, -c.label_len:, :]
    dec_zeros = torch.zeros(B, c.pred_len, c.dec_in, device=device)
    x_dec = torch.cat([label_part, dec_zeros], dim=1)
    x_mark_dec = torch.randn(B, c.label_len + c.pred_len, c.d_x, device=device)
    return x_enc, x_mark_enc, x_dec, x_mark_dec, y


# =====================================================================
#  Config
# =====================================================================


class TestSpacetimeformerConfig:

    def test_default_config(self):
        cfg = SpacetimeformerConfig()
        assert cfg.seq_len == 96
        assert cfg.d_model == 200
        assert cfg.n_heads == 4
        assert cfg.embed_method == "spatio-temporal"

    def test_custom_config(self):
        cfg = SpacetimeformerConfig(seq_len=64, d_model=128, n_heads=2)
        assert cfg.seq_len == 64
        assert cfg.d_model == 128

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
            _make_config(d_model=-1).validate()

    def test_validate_activation(self):
        with pytest.raises(AssertionError):
            _make_config(activation="swish").validate()

    def test_validate_norm(self):
        with pytest.raises(AssertionError):
            _make_config(norm="instance").validate()

    def test_validate_embed_method(self):
        with pytest.raises(AssertionError):
            _make_config(embed_method="invalid").validate()

    def test_validate_pos_emb_type(self):
        with pytest.raises(AssertionError):
            _make_config(pos_emb_type="relative").validate()

    def test_validate_attn_windows(self):
        with pytest.raises(AssertionError):
            _make_config(attn_time_windows=0).validate()

    def test_validate_dropout_range(self):
        with pytest.raises(AssertionError):
            _make_config(dropout_ff=1.0).validate()

    def test_validate_temporal_requires_local_none(self):
        with pytest.raises(AssertionError):
            _make_config(embed_method="temporal", local_self_attn="full").validate()

    def test_validate_attn_str(self):
        with pytest.raises(AssertionError):
            _make_config(global_self_attn="performer").validate()

    def test_validate_intermediate_downsample(self):
        with pytest.raises(AssertionError):
            _make_config(e_layers=2, intermediate_downsample_convs=3).validate()

    def test_validate_max_seq_len_abs(self):
        with pytest.raises(AssertionError):
            _make_config(pos_emb_type="abs", max_seq_len=0).validate()


# =====================================================================
#  Time2Vec
# =====================================================================


class TestTime2Vec:

    def test_output_shape(self):
        t2v = Time2Vec(input_dim=D_X, embed_dim=TIME_EMB_DIM * D_X)
        x = torch.randn(B, SEQ, D_X)
        out = t2v(x)
        assert out.shape == (B, SEQ, TIME_EMB_DIM * D_X)

    def test_no_nan(self):
        t2v = Time2Vec(input_dim=D_X, embed_dim=24)
        out = t2v(torch.randn(B, SEQ, D_X))
        assert not torch.isnan(out).any()


# =====================================================================
#  ConvBlock
# =====================================================================


class TestConvBlock:

    def test_downsamples(self):
        conv = ConvBlock(split_length_into=1, d_model=D_MODEL)
        x = torch.randn(B, SEQ, D_MODEL)
        out = conv(x)
        # MaxPool1d(k=3, s=2, p=1) halves the length
        assert out.shape[0] == B
        assert out.shape[2] == D_MODEL
        assert out.shape[1] == SEQ // 2

    def test_spatio_temporal_split(self):
        conv = ConvBlock(split_length_into=ENC_IN, d_model=D_MODEL)
        x = torch.randn(B, ENC_IN * SEQ, D_MODEL)
        out = conv(x)
        assert out.shape[0] == B
        assert out.shape[2] == D_MODEL


# =====================================================================
#  Normalization
# =====================================================================


class TestNormalization:

    @pytest.mark.parametrize("method", ["layer", "batch", "none"])
    def test_output_shape(self, method):
        norm = Normalization(method, D_MODEL)
        x = torch.randn(B, SEQ, D_MODEL)
        out = norm(x)
        assert out.shape == x.shape

    def test_layer_norm_no_nan(self):
        norm = Normalization("layer", D_MODEL)
        assert not torch.isnan(norm(torch.randn(B, SEQ, D_MODEL))).any()


# =====================================================================
#  Flatten / FoldForPred helpers
# =====================================================================


class TestFlattenFold:

    def test_flatten_shape(self):
        x = torch.randn(B, SEQ, ENC_IN)
        out = flatten_spatiotemporal(x)
        assert out.shape == (B, ENC_IN * SEQ, 1)

    def test_fold_for_pred_shape(self):
        x = torch.randn(B, ENC_IN * SEQ, 1)
        out = fold_for_pred(x, dy=ENC_IN)
        assert out.shape == (B, SEQ, ENC_IN)

    def test_flatten_fold_roundtrip(self):
        x = torch.randn(B, SEQ, ENC_IN)
        flat = flatten_spatiotemporal(x)
        recovered = fold_for_pred(flat, dy=ENC_IN)
        assert recovered.shape == x.shape


# =====================================================================
#  Localize / Window helpers
# =====================================================================


class TestLocalizeWindow:

    def test_localize_roundtrip(self):
        x = torch.randn(B, ENC_IN * SEQ, D_MODEL)
        loc = localize(x, ENC_IN)
        assert loc.shape == (ENC_IN * B, SEQ, D_MODEL)
        rev = reverse_localize(loc, ENC_IN)
        assert torch.allclose(x, rev)

    def test_window_time_no_window(self):
        x = torch.randn(B, ENC_IN * SEQ, D_MODEL)
        out = window_time(x, dy=ENC_IN, windows=1, window_offset=0)
        assert torch.equal(x, out)

    def test_window_time_roundtrip(self):
        x = torch.randn(B, ENC_IN * SEQ, D_MODEL)
        w = window_time(x, dy=ENC_IN, windows=2, window_offset=0)
        rev = reverse_window_time(w, dy=ENC_IN, windows=2, window_offset=0)
        assert torch.allclose(x, rev)

    def test_window_time_none(self):
        assert window_time(None, dy=3, windows=2, window_offset=0) is None
        assert reverse_window_time(None, dy=3, windows=2, window_offset=0) is None


# =====================================================================
#  Mask helpers
# =====================================================================


class TestMaskHelpers:

    def test_self_mask_shape(self):
        seq_mask = torch.zeros(B, SEQ, 1)
        mask = make_self_mask_from_seq(seq_mask)
        assert mask.shape == (B, SEQ, SEQ)

    def test_self_mask_none(self):
        assert make_self_mask_from_seq(None) is None

    def test_cross_mask_shape(self):
        self_mask = torch.zeros(B, SEQ, 1)
        cross_mask = torch.zeros(B, PRED, 1)
        mask = make_cross_mask_from_seq(self_mask, cross_mask)
        assert mask.shape == (B, SEQ, PRED)

    def test_cross_mask_none(self):
        assert make_cross_mask_from_seq(None, None) is None


# =====================================================================
#  FullAttention
# =====================================================================


class TestFullAttention:

    def test_output_shape(self):
        attn = FullAttention(dropout=0.0)
        q = torch.randn(B, SEQ, N_HEADS, D_QK)
        k = torch.randn(B, SEQ, N_HEADS, D_QK)
        v = torch.randn(B, SEQ, N_HEADS, D_V)
        out = attn(q, k, v)
        assert out.shape == (B, SEQ, N_HEADS, D_V)

    def test_with_mask(self):
        attn = FullAttention(dropout=0.0)
        q = torch.randn(B, SEQ, N_HEADS, D_QK)
        k = torch.randn(B, SEQ, N_HEADS, D_QK)
        v = torch.randn(B, SEQ, N_HEADS, D_V)
        mask = torch.zeros(B, SEQ, SEQ, dtype=torch.bool)
        mask[:, :, -1] = True  # mask last position
        out = attn(q, k, v, attn_mask=mask)
        assert out.shape == (B, SEQ, N_HEADS, D_V)
        assert not torch.isnan(out).any()

    def test_cross_attention_shape(self):
        attn = FullAttention(dropout=0.0)
        q = torch.randn(B, PRED, N_HEADS, D_QK)
        k = torch.randn(B, SEQ, N_HEADS, D_QK)
        v = torch.randn(B, SEQ, N_HEADS, D_V)
        out = attn(q, k, v)
        assert out.shape == (B, PRED, N_HEADS, D_V)


# =====================================================================
#  AttentionLayer
# =====================================================================


class TestAttentionLayer:

    def test_self_attention_shape(self):
        layer = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        x = torch.randn(B, SEQ, D_MODEL)
        out = layer(x, x, x)
        assert out.shape == (B, SEQ, D_MODEL)

    def test_cross_attention_shape(self):
        layer = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        q = torch.randn(B, PRED, D_MODEL)
        kv = torch.randn(B, SEQ, D_MODEL)
        out = layer(q, kv, kv)
        assert out.shape == (B, PRED, D_MODEL)


# =====================================================================
#  Embedding
# =====================================================================


class TestSpacetimeformerEmbedding:

    def test_spatio_temporal_shapes(self):
        emb = SpacetimeformerEmbedding(
            d_y=ENC_IN, d_x=D_X, d_model=D_MODEL,
            time_emb_dim=TIME_EMB_DIM, method="spatio-temporal",
            max_seq_len=512,
        )
        y = torch.randn(B, SEQ, ENC_IN)
        x = torch.randn(B, SEQ, D_X)
        vt, se, var_idxs = emb(y, x)
        assert vt.shape == (B, ENC_IN * SEQ, D_MODEL)
        assert se.shape == (B, ENC_IN * SEQ, D_MODEL)
        assert var_idxs.shape == (B, ENC_IN * SEQ)

    def test_temporal_shapes(self):
        emb = SpacetimeformerEmbedding(
            d_y=ENC_IN, d_x=D_X, d_model=D_MODEL,
            time_emb_dim=TIME_EMB_DIM, method="temporal",
            max_seq_len=512,
        )
        y = torch.randn(B, SEQ, ENC_IN)
        x = torch.randn(B, SEQ, D_X)
        vt, se, var_idxs = emb(y, x)
        assert vt.shape == (B, SEQ, D_MODEL)
        assert se.shape == (B, SEQ, D_MODEL)
        assert var_idxs is None

    def test_t2v_pos_emb(self):
        emb = SpacetimeformerEmbedding(
            d_y=ENC_IN, d_x=D_X, d_model=D_MODEL,
            time_emb_dim=TIME_EMB_DIM, method="spatio-temporal",
            position_emb="t2v", max_seq_len=512,
        )
        y = torch.randn(B, SEQ, ENC_IN)
        x = torch.randn(B, SEQ, D_X)
        vt, se, var_idxs = emb(y, x)
        assert vt.shape == (B, ENC_IN * SEQ, D_MODEL)

    def test_encoder_decoder_given_emb(self):
        enc_emb = SpacetimeformerEmbedding(
            d_y=ENC_IN, d_x=D_X, d_model=D_MODEL,
            time_emb_dim=TIME_EMB_DIM, is_encoder=True, max_seq_len=512,
        )
        dec_emb = SpacetimeformerEmbedding(
            d_y=DEC_IN, d_x=D_X, d_model=D_MODEL,
            time_emb_dim=TIME_EMB_DIM, is_encoder=False, max_seq_len=512,
        )
        y = torch.randn(B, SEQ, ENC_IN)
        x = torch.randn(B, SEQ, D_X)
        vt_enc, _, _ = enc_emb(y, x)
        vt_dec, _, _ = dec_emb(y, x)
        assert vt_enc.shape == vt_dec.shape

    def test_nan_handling(self):
        emb = SpacetimeformerEmbedding(
            d_y=ENC_IN, d_x=D_X, d_model=D_MODEL,
            time_emb_dim=TIME_EMB_DIM, max_seq_len=512,
        )
        y = torch.randn(B, SEQ, ENC_IN)
        y[0, 5, 1] = float("nan")
        x = torch.randn(B, SEQ, D_X)
        vt, se, _ = emb(y, x)
        assert not torch.isnan(vt).any()

    def test_downsample_convs(self):
        emb = SpacetimeformerEmbedding(
            d_y=ENC_IN, d_x=D_X, d_model=D_MODEL,
            time_emb_dim=TIME_EMB_DIM, downsample_convs=1,
            is_encoder=True, max_seq_len=512,
        )
        y = torch.randn(B, SEQ, ENC_IN)
        x = torch.randn(B, SEQ, D_X)
        vt, se, _ = emb(y, x)
        # Downsampling halves per-variable length
        assert vt.shape[1] < ENC_IN * SEQ


# =====================================================================
#  EncoderLayer
# =====================================================================


class TestEncoderLayer:

    def _make_layer(self, **kw):
        attn = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        defaults = dict(
            global_attention=attn, local_attention=None,
            d_model=D_MODEL, d_yc=1, d_ff=D_FF,
            dropout_ff=0.0, dropout_attn_out=0.0,
        )
        defaults.update(kw)
        return EncoderLayer(**defaults)

    def test_output_shape(self):
        layer = self._make_layer()
        x = torch.randn(B, SEQ, D_MODEL)
        out = layer(x)
        assert out.shape == (B, SEQ, D_MODEL)

    def test_local_attention(self):
        local_attn = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        layer = self._make_layer(
            local_attention=local_attn, d_yc=ENC_IN,
        )
        x = torch.randn(B, ENC_IN * SEQ, D_MODEL)
        out = layer(x)
        assert out.shape == (B, ENC_IN * SEQ, D_MODEL)

    def test_both_attentions(self):
        global_attn = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        local_attn = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        layer = self._make_layer(
            global_attention=global_attn, local_attention=local_attn,
            d_yc=ENC_IN,
        )
        x = torch.randn(B, ENC_IN * SEQ, D_MODEL)
        out = layer(x)
        assert out.shape == (B, ENC_IN * SEQ, D_MODEL)


# =====================================================================
#  Encoder
# =====================================================================


class TestEncoder:

    def test_forward_shape(self):
        attn = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        layer = EncoderLayer(
            global_attention=attn, local_attention=None,
            d_model=D_MODEL, d_yc=1, d_ff=D_FF,
        )
        norm = Normalization("layer", D_MODEL)
        encoder = Encoder(attn_layers=[layer], norm_layer=norm)
        vt = torch.randn(B, SEQ, D_MODEL)
        se = torch.zeros(B, SEQ, D_MODEL)
        out = encoder(vt, se)
        assert out.shape == (B, SEQ, D_MODEL)

    def test_multi_layer(self):
        layers = []
        for _ in range(3):
            attn = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
            layers.append(EncoderLayer(
                global_attention=attn, local_attention=None,
                d_model=D_MODEL, d_yc=1, d_ff=D_FF,
            ))
        encoder = Encoder(attn_layers=layers)
        vt = torch.randn(B, SEQ, D_MODEL)
        se = torch.zeros(B, SEQ, D_MODEL)
        out = encoder(vt, se)
        assert out.shape == (B, SEQ, D_MODEL)


# =====================================================================
#  DecoderLayer
# =====================================================================


class TestDecoderLayer:

    def _make_layer(self, **kw):
        attn = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        defaults = dict(
            global_self_attention=attn,
            local_self_attention=None,
            global_cross_attention=attn,
            local_cross_attention=None,
            d_model=D_MODEL, d_yt=1, d_yc=1, d_ff=D_FF,
        )
        defaults.update(kw)
        return DecoderLayer(**defaults)

    def test_output_shape(self):
        layer = self._make_layer()
        x = torch.randn(B, PRED, D_MODEL)
        cross = torch.randn(B, SEQ, D_MODEL)
        out = layer(x, cross)
        assert out.shape == (B, PRED, D_MODEL)

    def test_with_local_attention(self):
        local_self = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        local_cross = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        layer = self._make_layer(
            local_self_attention=local_self,
            local_cross_attention=local_cross,
            d_yt=DEC_IN, d_yc=ENC_IN,
        )
        x = torch.randn(B, DEC_IN * PRED, D_MODEL)
        cross = torch.randn(B, ENC_IN * SEQ, D_MODEL)
        out = layer(x, cross)
        assert out.shape == (B, DEC_IN * PRED, D_MODEL)


# =====================================================================
#  Decoder
# =====================================================================


class TestDecoder:

    def test_forward_shape(self):
        attn = AttentionLayer(D_MODEL, D_QK, D_V, N_HEADS)
        layer = DecoderLayer(
            global_self_attention=attn,
            local_self_attention=None,
            global_cross_attention=attn,
            local_cross_attention=None,
            d_model=D_MODEL, d_yt=1, d_yc=1, d_ff=D_FF,
        )
        decoder = Decoder(layers=[layer])
        vt = torch.randn(B, PRED, D_MODEL)
        se = torch.zeros(B, PRED, D_MODEL)
        cross = torch.randn(B, SEQ, D_MODEL)
        out = decoder(vt, se, cross)
        assert out.shape == (B, PRED, D_MODEL)


# =====================================================================
#  Full Model
# =====================================================================


class TestSpacetimeformerModel:

    def test_spatio_temporal_forward(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_temporal_forward(self):
        cfg = _make_config(
            embed_method="temporal",
            local_self_attn="none",
            local_cross_attn="none",
        )
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_output_no_nan(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert not torch.isnan(out).any()

    def test_gradients_flow(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        loss = out.sum()
        loss.backward()
        # reconstructor and classifier are auxiliary heads not used in
        # the standard forward path, so they won't receive gradients.
        skip = {"reconstructor", "classifier"}
        for name, param in model.named_parameters():
            if param.requires_grad and not any(s in name for s in skip):
                assert param.grad is not None, f"No grad for {name}"

    def test_different_enc_dec_vars(self):
        cfg = _make_config(enc_in=5, dec_in=3, c_out=3)
        model = Spacetimeformer(cfg)
        x_enc = torch.randn(B, SEQ, 5)
        x_mark_enc = torch.randn(B, SEQ, D_X)
        x_dec = torch.randn(B, LABEL + PRED, 3)
        x_mark_dec = torch.randn(B, LABEL + PRED, D_X)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, 3)

    def test_multi_layer(self):
        cfg = _make_config(e_layers=3, d_layers=2)
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_only_global_attention(self):
        cfg = _make_config(
            global_self_attn="full", local_self_attn="none",
            global_cross_attn="full", local_cross_attn="none",
        )
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_only_local_attention(self):
        cfg = _make_config(
            global_self_attn="none", local_self_attn="full",
            global_cross_attn="none", local_cross_attn="full",
        )
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_all_attention_off(self):
        cfg = _make_config(
            global_self_attn="none", local_self_attn="none",
            global_cross_attn="none", local_cross_attn="none",
        )
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_config_type_error(self):
        with pytest.raises(TypeError):
            Spacetimeformer({"d_model": 64})

    def test_repr(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        r = repr(model)
        assert "Spacetimeformer" in r
        assert "d_model" in r

    def test_summary(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        s = model.summary()
        assert "Total" in s

    def test_parameter_count_positive(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        total, trainable = model._count_parameters()
        assert total > 0
        assert trainable == total

    def test_t2v_position_emb(self):
        cfg = _make_config(pos_emb_type="t2v")
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)


# =====================================================================
#  Train / Eval steps
# =====================================================================


class TestTrainEval:

    def _make_batch_dict(self, cfg):
        c = cfg
        x = torch.randn(B, c.seq_len, c.enc_in)
        x_mark = torch.randn(B, c.seq_len, c.d_x)
        y = torch.randn(B, c.pred_len, c.c_out)
        y_mark = torch.randn(B, c.label_len + c.pred_len, c.d_x)
        return {"x": x, "x_mark": x_mark, "y": y, "y_mark": y_mark}

    def test_train_step(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        batch = self._make_batch_dict(cfg)
        loss = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss, float)
        assert loss > 0

    def test_eval_step(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        loss_fn = nn.MSELoss()
        batch = self._make_batch_dict(cfg)
        loss, metrics = model.eval_step(batch, loss_fn)
        assert isinstance(loss, float)
        assert "mse" in metrics
        assert "mae" in metrics

    def test_train_step_temporal(self):
        cfg = _make_config(
            embed_method="temporal",
            local_self_attn="none",
            local_cross_attn="none",
        )
        model = Spacetimeformer(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        batch = self._make_batch_dict(cfg)
        loss = model.train_step(batch, optimizer, loss_fn)
        assert isinstance(loss, float)

    def test_train_decreases_loss(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        torch.manual_seed(42)
        batch = self._make_batch_dict(cfg)
        losses = []
        for _ in range(5):
            loss = model.train_step(batch, optimizer, loss_fn)
            losses.append(loss)
        assert losses[-1] < losses[0], "Loss should decrease after training"


# =====================================================================
#  Numerical stability
# =====================================================================


class TestNumericalStability:

    def test_large_values(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        x_enc = x_enc * 1000
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_small_values(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        x_enc = x_enc * 1e-6
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_zero_input(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        x_enc = torch.zeros(B, SEQ, ENC_IN)
        x_mark_enc = torch.zeros(B, SEQ, D_X)
        x_dec = torch.zeros(B, LABEL + PRED, DEC_IN)
        x_mark_dec = torch.zeros(B, LABEL + PRED, D_X)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert not torch.isnan(out).any()

    def test_nan_in_input(self):
        cfg = _make_config()
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, _ = _make_batch(cfg)
        x_enc[0, 3, 1] = float("nan")
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert not torch.isnan(out).any()


# =====================================================================
#  Variations
# =====================================================================


class TestVariations:

    @pytest.mark.parametrize("norm", ["layer", "batch", "none"])
    def test_norm_types(self, norm):
        cfg = _make_config(norm=norm)
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    @pytest.mark.parametrize("activation", ["gelu", "relu"])
    def test_activations(self, activation):
        cfg = _make_config(activation=activation)
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_no_final_norm(self):
        cfg = _make_config(use_final_norm=False)
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_ablation_no_space(self):
        cfg = _make_config(use_space=False)
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_ablation_no_time(self):
        cfg = _make_config(use_time=False)
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_ablation_no_val(self):
        cfg = _make_config(use_val=False)
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_ablation_no_given(self):
        cfg = _make_config(use_given=False)
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, C_OUT)

    def test_larger_dimensions(self):
        cfg = _make_config(
            seq_len=64, pred_len=32, label_len=32,
            enc_in=7, dec_in=7, c_out=7,
            d_model=128, d_ff=256, d_qk=32, d_v=32, n_heads=8,
        )
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, 32, 7)

    def test_single_variable(self):
        cfg = _make_config(enc_in=1, dec_in=1, c_out=1)
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, PRED, 1)

    def test_windowed_attention(self):
        # Sequence needs to be evenly divisible by windows
        cfg = _make_config(
            seq_len=32, pred_len=16, label_len=16,
            attn_time_windows=2, use_shifted_time_windows=True,
            e_layers=2, d_layers=2,
        )
        model = Spacetimeformer(cfg)
        x_enc, x_mark_enc, x_dec, x_mark_dec, y = _make_batch(cfg)
        out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)
        assert out.shape == (B, 16, C_OUT)
