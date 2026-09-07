"""Unit tests for the Vanilla Transformer model"""

import pytest
import torch
import torch.nn as nn

from s_transformers_lib.models.transformer import VanillaTransformer, TransformerConfig
from s_transformers_lib.models.transformer.embed import (
    DataEmbedding,
    PositionalEmbedding,
    TokenEmbedding,
    TimeFeatureEmbedding,
)
from s_transformers_lib.models.transformer.attention import FullAttention, AttentionLayer
from s_transformers_lib.models.transformer.encoder import EncoderLayer, Encoder
from s_transformers_lib.models.transformer.decoder import DecoderLayer, Decoder
from tests.test_utils import DataGenerator, ModelValidator


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #

def _small_config(**overrides) -> TransformerConfig:
    """Return a lightweight config suitable for CPU tests."""
    defaults = dict(
        seq_len=96,
        label_len=48,
        pred_len=24,
        enc_in=7,
        dec_in=7,
        c_out=7,
        hidden_size=128,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_decoder_layers=1,
        intermediate_size=256,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        hidden_act="relu",
        embed_type="timeF",
        freq="h",
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


def _make_batch(batch_size=2, config: TransformerConfig | None = None):
    """Generate a complete batch for the Vanilla Transformer."""
    c = config or _small_config()
    return DataGenerator.generate_dummy_data(
        batch_size=batch_size,
        seq_len=c.seq_len,
        label_len=c.label_len,
        pred_len=c.pred_len,
        n_features=c.enc_in,
        n_time_features=4,
    )


# =========================================================================== #
#  Config tests
# =========================================================================== #


class TestTransformerConfig:
    def test_default_values(self):
        cfg = TransformerConfig()
        assert cfg.seq_len == 96
        assert cfg.label_len == 48
        assert cfg.pred_len == 24
        assert cfg.enc_in == 7
        assert cfg.dec_in == 7
        assert cfg.c_out == 7
        assert cfg.hidden_size == 512
        assert cfg.num_attention_heads == 8
        assert cfg.num_hidden_layers == 2
        assert cfg.num_decoder_layers == 1
        assert cfg.intermediate_size == 2048
        assert cfg.hidden_act == "relu"
        assert cfg.embed_type == "timeF"
        assert cfg.freq == "h"
        assert cfg.use_gradient_checkpointing is False

    def test_custom_values(self):
        cfg = TransformerConfig(seq_len=192, pred_len=48, hidden_size=256)
        assert cfg.seq_len == 192
        assert cfg.pred_len == 48
        assert cfg.hidden_size == 256

    def test_to_dict(self):
        cfg = TransformerConfig(seq_len=100)
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert d["seq_len"] == 100

    def test_from_dict(self):
        d = {"seq_len": 100, "pred_len": 50}
        cfg = TransformerConfig(**d)
        assert cfg.seq_len == 100
        assert cfg.pred_len == 50


# =========================================================================== #
#  Embedding tests
# =========================================================================== #


class TestEmbeddings:
    def test_positional_embedding_shape(self):
        pe = PositionalEmbedding(d_model=128)
        x = torch.randn(2, 96, 128)
        out = pe(x)
        assert out.shape == (1, 96, 128)

    def test_token_embedding_shape(self):
        te = TokenEmbedding(c_in=7, d_model=128)
        x = torch.randn(2, 96, 7)
        out = te(x)
        assert out.shape == (2, 96, 128)

    def test_time_feature_embedding_shape(self):
        tfe = TimeFeatureEmbedding(d_model=128, freq="h")
        x_mark = torch.randn(2, 96, 4)
        out = tfe(x_mark)
        assert out.shape == (2, 96, 128)

    def test_data_embedding_shape(self):
        emb = DataEmbedding(c_in=7, d_model=128, embed_type="timeF", freq="h")
        x = torch.randn(2, 96, 7)
        x_mark = torch.randn(2, 96, 4)
        out = emb(x, x_mark)
        assert out.shape == (2, 96, 128)

    def test_data_embedding_no_mark(self):
        emb = DataEmbedding(c_in=7, d_model=128, embed_type="timeF", freq="h")
        x = torch.randn(2, 96, 7)
        out = emb(x, None)
        assert out.shape == (2, 96, 128)

    def test_data_embedding_fixed(self):
        emb = DataEmbedding(c_in=7, d_model=128, embed_type="fixed", freq="h")
        x = torch.randn(2, 96, 7)
        x_mark = torch.cat([
            torch.randint(0, 12, (2, 96, 1)).float(),
            torch.randint(0, 31, (2, 96, 1)).float(),
            torch.randint(0, 7, (2, 96, 1)).float(),
            torch.randint(0, 24, (2, 96, 1)).float(),
        ], dim=-1)
        out = emb(x, x_mark)
        assert out.shape == (2, 96, 128)


# =========================================================================== #
#  Attention tests
# =========================================================================== #


class TestAttention:
    def test_full_attention_no_mask(self):
        attn = FullAttention(mask_flag=False)
        q = torch.randn(2, 4, 96, 32)
        k = torch.randn(2, 4, 96, 32)
        v = torch.randn(2, 4, 96, 32)
        out = attn(q, k, v)
        assert out.shape == (2, 4, 96, 32)

    def test_full_attention_causal(self):
        attn = FullAttention(mask_flag=True)
        q = torch.randn(2, 4, 72, 32)
        k = torch.randn(2, 4, 72, 32)
        v = torch.randn(2, 4, 72, 32)
        out = attn(q, k, v)
        assert out.shape == (2, 4, 72, 32)

    def test_attention_layer_self(self):
        inner = FullAttention(mask_flag=False)
        layer = AttentionLayer(inner, d_model=128, n_heads=4)
        x = torch.randn(2, 96, 128)
        out = layer(x, x, x)
        assert out.shape == (2, 96, 128)

    def test_attention_layer_cross(self):
        inner = FullAttention(mask_flag=False)
        layer = AttentionLayer(inner, d_model=128, n_heads=4)
        q = torch.randn(2, 72, 128)
        kv = torch.randn(2, 96, 128)
        out = layer(q, kv, kv)
        assert out.shape == (2, 72, 128)

    def test_attention_no_nan(self):
        inner = FullAttention(mask_flag=False)
        layer = AttentionLayer(inner, d_model=128, n_heads=4)
        x = torch.randn(2, 96, 128)
        out = layer(x, x, x)
        ModelValidator.validate_no_nan_inf(out, "attention output")


# =========================================================================== #
#  Encoder tests
# =========================================================================== #


class TestEncoder:
    def test_encoder_layer_shape(self):
        inner = FullAttention(mask_flag=False)
        attn_layer = AttentionLayer(inner, d_model=128, n_heads=4)
        enc_layer = EncoderLayer(attn_layer, d_model=128, d_ff=256)
        x = torch.randn(2, 96, 128)
        out = enc_layer(x)
        assert out.shape == (2, 96, 128)

    def test_encoder_stack_shape(self):
        layers = []
        for _ in range(2):
            inner = FullAttention(mask_flag=False)
            attn_layer = AttentionLayer(inner, d_model=128, n_heads=4)
            layers.append(EncoderLayer(attn_layer, d_model=128, d_ff=256))
        encoder = Encoder(layers, norm_layer=nn.LayerNorm(128))
        x = torch.randn(2, 96, 128)
        out = encoder(x)
        assert out.shape == (2, 96, 128)

    def test_encoder_gelu_activation(self):
        inner = FullAttention(mask_flag=False)
        attn_layer = AttentionLayer(inner, d_model=128, n_heads=4)
        enc_layer = EncoderLayer(attn_layer, d_model=128, d_ff=256, activation="gelu")
        x = torch.randn(2, 96, 128)
        out = enc_layer(x)
        assert out.shape == (2, 96, 128)

    def test_encoder_gradient_checkpointing(self):
        layers = [
            EncoderLayer(
                AttentionLayer(FullAttention(False), d_model=128, n_heads=4),
                d_model=128, d_ff=256,
            )
            for _ in range(2)
        ]
        encoder = Encoder(layers, norm_layer=nn.LayerNorm(128), use_gradient_checkpointing=True)
        encoder.train()
        x = torch.randn(2, 96, 128, requires_grad=True)
        out = encoder(x)
        assert out.shape == (2, 96, 128)
        out.sum().backward()
        assert x.grad is not None


# =========================================================================== #
#  Decoder tests
# =========================================================================== #


class TestDecoder:
    def test_decoder_layer_shape(self):
        self_attn = AttentionLayer(FullAttention(True), d_model=128, n_heads=4)
        cross_attn = AttentionLayer(FullAttention(False), d_model=128, n_heads=4)
        dec_layer = DecoderLayer(self_attn, cross_attn, d_model=128, d_ff=256)
        x = torch.randn(2, 72, 128)
        cross = torch.randn(2, 96, 128)
        out = dec_layer(x, cross)
        assert out.shape == (2, 72, 128)

    def test_decoder_stack_shape(self):
        layers = []
        for _ in range(2):
            sa = AttentionLayer(FullAttention(True), d_model=128, n_heads=4)
            ca = AttentionLayer(FullAttention(False), d_model=128, n_heads=4)
            layers.append(DecoderLayer(sa, ca, d_model=128, d_ff=256))
        proj = nn.Linear(128, 7)
        decoder = Decoder(layers, norm_layer=nn.LayerNorm(128), projection=proj)
        x = torch.randn(2, 72, 128)
        cross = torch.randn(2, 96, 128)
        out = decoder(x, cross)
        assert out.shape == (2, 72, 7)

    def test_decoder_gradient_checkpointing(self):
        sa = AttentionLayer(FullAttention(True), d_model=128, n_heads=4)
        ca = AttentionLayer(FullAttention(False), d_model=128, n_heads=4)
        layer = DecoderLayer(sa, ca, d_model=128, d_ff=256)
        decoder = Decoder([layer], norm_layer=nn.LayerNorm(128), use_gradient_checkpointing=True)
        decoder.train()
        x = torch.randn(2, 72, 128, requires_grad=True)
        cross = torch.randn(2, 96, 128, requires_grad=True)
        out = decoder(x, cross)
        assert out.shape == (2, 72, 128)
        out.sum().backward()
        assert x.grad is not None


# =========================================================================== #
#  Model initialisation
# =========================================================================== #


class TestVanillaTransformerInit:
    def test_creation_with_config_obj(self):
        cfg = _small_config()
        model = VanillaTransformer(cfg)
        assert isinstance(model, VanillaTransformer)

    def test_creation_with_dict(self):
        d = _small_config().to_dict()
        model = VanillaTransformer(d)
        assert isinstance(model, VanillaTransformer)

    def test_has_required_attributes(self):
        model = VanillaTransformer(_small_config())
        assert hasattr(model, "enc_embedding")
        assert hasattr(model, "dec_embedding")
        assert hasattr(model, "encoder")
        assert hasattr(model, "decoder")

    def test_parameter_count_positive(self):
        model = VanillaTransformer(_small_config())
        total = sum(p.numel() for p in model.parameters())
        assert total > 0

    def test_dict_with_missing_key_uses_default(self):
        d = _small_config().to_dict()
        del d["seq_len"]
        model = VanillaTransformer(d)
        # Falls back to TransformerConfig default
        assert model.seq_len == 96

    def test_custom_decoder_layers(self):
        cfg = _small_config(num_decoder_layers=3)
        model = VanillaTransformer(cfg)
        assert len(model.decoder.layers) == 3


# =========================================================================== #
#  Forward pass
# =========================================================================== #


class TestVanillaTransformerForward:
    @pytest.fixture
    def model(self):
        return VanillaTransformer(_small_config())

    def test_output_shape(self, model):
        batch = _make_batch()
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert out.shape == (2, 24, 7)

    def test_no_nan_inf(self, model):
        batch = _make_batch()
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        ModelValidator.validate_no_nan_inf(out, "forward output")

    def test_variable_batch_sizes(self, model):
        for bs in [1, 2, 4, 8]:
            batch = _make_batch(batch_size=bs)
            out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
            assert out.shape == (bs, 24, 7)

    def test_different_pred_len(self):
        for p in [12, 48, 96]:
            cfg = _small_config(pred_len=p)
            model = VanillaTransformer(cfg)
            batch = _make_batch(config=cfg)
            out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
            assert out.shape == (2, p, 7)

    def test_different_features(self):
        for n in [1, 3, 14]:
            cfg = _small_config(enc_in=n, dec_in=n, c_out=n)
            model = VanillaTransformer(cfg)
            batch = _make_batch(config=cfg)
            out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
            assert out.shape == (2, 24, n)

    def test_gelu_activation(self):
        cfg = _small_config(hidden_act="gelu")
        model = VanillaTransformer(cfg)
        batch = _make_batch()
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert out.shape == (2, 24, 7)

    def test_gradient_checkpointing(self):
        cfg = _small_config(use_gradient_checkpointing=True)
        model = VanillaTransformer(cfg)
        model.train()
        batch = _make_batch()
        out = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert out.shape == (2, 24, 7)
        out.sum().backward()


# =========================================================================== #
#  Train step
# =========================================================================== #


class TestVanillaTransformerTrainStep:
    @pytest.fixture
    def setup(self):
        cfg = _small_config()
        model = VanillaTransformer(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        return model, optimizer, loss_fn

    def test_train_step_returns_float(self, setup):
        model, opt, loss_fn = setup
        batch = _make_batch()
        loss = model.train_step(batch, opt, loss_fn)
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
        assert changed, "Parameters should change after a train step"

    def test_multiple_train_steps(self, setup):
        model, opt, loss_fn = setup
        model.train()
        losses = [model.train_step(_make_batch(), opt, loss_fn) for _ in range(3)]
        assert all(isinstance(l, float) for l in losses)


# =========================================================================== #
#  Eval step
# =========================================================================== #


class TestVanillaTransformerEvalStep:
    @pytest.fixture
    def setup(self):
        cfg = _small_config()
        model = VanillaTransformer(cfg)
        loss_fn = nn.MSELoss()
        return model, loss_fn

    def test_eval_step_returns_loss_and_metrics(self, setup):
        model, loss_fn = setup
        model.eval()
        loss, metrics = model.eval_step(_make_batch(), loss_fn)
        assert isinstance(loss, float)
        assert isinstance(metrics, dict)
        assert "mse" in metrics
        assert "mae" in metrics

    def test_eval_step_no_grad(self, setup):
        model, loss_fn = setup
        model.eval()
        model.eval_step(_make_batch(), loss_fn)
        for p in model.parameters():
            assert p.grad is None


# =========================================================================== #
#  Determinism / Consistency
# =========================================================================== #


class TestConsistency:
    def test_deterministic_eval(self):
        torch.manual_seed(42)
        model = VanillaTransformer(_small_config())
        model.eval()
        batch = _make_batch()
        with torch.no_grad():
            o1 = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
            o2 = model(batch["x"], batch["x_mark"], batch["y_full"], batch["y_mark"])
        assert torch.allclose(o1, o2)


# =========================================================================== #
#  Repr / summary
# =========================================================================== #


class TestVanillaTransformerRepr:
    @pytest.fixture
    def model(self):
        return VanillaTransformer(_small_config(hidden_size=128, num_attention_heads=4))

    def test_repr_starts_with_class(self, model):
        assert repr(model).startswith("VanillaTransformer(")

    def test_repr_contains_task(self, model):
        r = repr(model)
        assert "96 → 24" in r
        assert "7 channels" in r

    def test_repr_contains_arch_params(self, model):
        r = repr(model)
        assert "hidden_size=128" in r
        assert "num_attention_heads=4" in r

    def test_repr_contains_param_count(self, model):
        assert "Parameters:" in repr(model)

    def test_summary_module_list(self, model):
        s = model.summary()
        assert "Module" in s
        assert "Total" in s
        assert "Trainable" in s

    def test_str_equals_repr(self, model):
        assert str(model) == repr(model)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
