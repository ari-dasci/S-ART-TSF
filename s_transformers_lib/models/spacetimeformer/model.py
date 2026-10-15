"""
Spacetimeformer – main model file.

Reference: https://github.com/QData/spacetimeformer
Paper:     https://arxiv.org/abs/2109.12218

Spacetimeformer translates multivariate forecasting into a *spatiotemporal
sequence* formulation where each Transformer input token represents the value
of a **single variable** at a given time step.  The flattened sequence of
length (L × N_vars) lets standard self-attention jointly learn spatial and
temporal dependencies without a predefined graph structure.
"""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import SpacetimeformerConfig
from .embed import (
    SpacetimeformerEmbedding,
    ConvBlock,
    Normalization,
    fold_for_pred,
)
from .attention import AttentionLayer
from .encoder import Encoder, EncoderLayer
from .decoder import Decoder, DecoderLayer


class Spacetimeformer(BaseTransformerModel):
    """
    Spacetimeformer: Long-Range Transformers for Dynamic Spatiotemporal
    Forecasting (Grigsby et al., 2021).

    Encoder-decoder architecture with separate local (per-variable) and
    global (all variables jointly) self/cross attention over a spatiotemporal
    token sequence.
    """

    def __init__(self, config: SpacetimeformerConfig):
        """Validate the configuration and build the model.

        Args:
            config: A :class:`SpacetimeformerConfig`.

        Raises:
            TypeError: If ``config`` is not a :class:`SpacetimeformerConfig`.
            AssertionError: If ``SpacetimeformerConfig.validate()`` rejects a value.
        """
        self.config = config
        self._validate_config()
        super().__init__(config)
        self._build_model()

    # ---------------------------------------------------------------- repr

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("e_layers", c.e_layers),
            ("d_layers", c.d_layers),
            ("d_ff", c.d_ff),
            ("d_qk", c.d_qk),
            ("d_v", c.d_v),
            ("embed_method", c.embed_method),
            ("dropout_ff", c.dropout_ff),
        ]

    # -------------------------------------------------------------- config

    def _validate_config(self) -> None:
        """Check the config type and run its own validation.

        Raises:
            TypeError: If the config is not a :class:`SpacetimeformerConfig`.
            AssertionError: If ``SpacetimeformerConfig.validate()`` rejects a value.
        """
        if not isinstance(self.config, SpacetimeformerConfig):
            raise TypeError(
                f"config must be SpacetimeformerConfig, got {type(self.config)}"
            )
        self.config.validate()

    # --------------------------------------------------------- build model

    def _make_attn(self, attn_str: str) -> AttentionLayer | None:
        """Create an AttentionLayer from a string specifier or ``None``."""
        if attn_str == "none":
            return None
        c = self.config
        return AttentionLayer(
            d_model=c.d_model,
            d_qk=c.d_qk,
            d_v=c.d_v,
            n_heads=c.n_heads,
            dropout_qkv=c.dropout_qkv,
            dropout_attn=0.0,
        )

    def _build_model(self) -> None:
        """Create the encoder/decoder embeddings, the encoder, the decoder and the forecasting, reconstruction and classification heads."""
        c = self.config

        split_length_into = c.enc_in if c.embed_method == "spatio-temporal" else 1

        # --- Embeddings ---
        self.enc_embedding = SpacetimeformerEmbedding(
            d_y=c.enc_in,
            d_x=c.d_x,
            d_model=c.d_model,
            time_emb_dim=c.time_emb_dim,
            method=c.embed_method,
            downsample_convs=c.initial_downsample_convs,
            start_token_len=c.start_token_len,
            is_encoder=True,
            position_emb=c.pos_emb_type,
            max_seq_len=c.max_seq_len,
            use_val=c.use_val,
            use_time=c.use_time,
            use_space=c.use_space,
            use_given=c.use_given,
        )
        self.dec_embedding = SpacetimeformerEmbedding(
            d_y=c.dec_in,
            d_x=c.d_x,
            d_model=c.d_model,
            time_emb_dim=c.time_emb_dim,
            method=c.embed_method,
            downsample_convs=c.initial_downsample_convs,
            start_token_len=c.start_token_len,
            is_encoder=False,
            position_emb=c.pos_emb_type,
            max_seq_len=c.max_seq_len,
            use_val=c.use_val,
            use_time=c.use_time,
            use_space=c.use_space,
            use_given=c.use_given,
        )

        # --- Encoder ---
        self.encoder = Encoder(
            attn_layers=[
                EncoderLayer(
                    global_attention=self._make_attn(c.global_self_attn),
                    local_attention=self._make_attn(c.local_self_attn),
                    d_model=c.d_model,
                    d_yc=c.enc_in if c.embed_method == "spatio-temporal" else 1,
                    time_windows=c.attn_time_windows,
                    time_window_offset=(
                        2 if c.use_shifted_time_windows and (layer_i % 2 == 1) else 0
                    ),
                    d_ff=c.d_ff,
                    dropout_ff=c.dropout_ff,
                    dropout_attn_out=c.dropout_attn_out,
                    activation=c.activation,
                    norm=c.norm,
                )
                for layer_i in range(c.e_layers)
            ],
            conv_layers=[
                ConvBlock(split_length_into, c.d_model)
                for _ in range(c.intermediate_downsample_convs)
            ],
            norm_layer=(
                Normalization(c.norm, c.d_model) if c.use_final_norm else None
            ),
            emb_dropout=c.dropout_emb,
        )

        # --- Decoder ---
        self.decoder = Decoder(
            layers=[
                DecoderLayer(
                    global_self_attention=self._make_attn(c.global_self_attn),
                    local_self_attention=self._make_attn(c.local_self_attn),
                    global_cross_attention=self._make_attn(c.global_cross_attn),
                    local_cross_attention=self._make_attn(c.local_cross_attn),
                    d_model=c.d_model,
                    d_yt=c.dec_in if c.embed_method == "spatio-temporal" else 1,
                    d_yc=c.enc_in if c.embed_method == "spatio-temporal" else 1,
                    time_windows=c.attn_time_windows,
                    time_window_offset=(
                        2 if c.use_shifted_time_windows and (layer_i % 2 == 1) else 0
                    ),
                    d_ff=c.d_ff,
                    dropout_ff=c.dropout_ff,
                    dropout_attn_out=c.dropout_attn_out,
                    activation=c.activation,
                    norm=c.norm,
                )
                for layer_i in range(c.d_layers)
            ],
            norm_layer=(
                Normalization(c.norm, c.d_model) if c.use_final_norm else None
            ),
            emb_dropout=c.dropout_emb,
        )

        # --- Output projections ---
        out_dim = 1 if c.embed_method == "spatio-temporal" else c.dec_in
        recon_dim = 1 if c.embed_method == "spatio-temporal" else c.enc_in
        self.forecaster = nn.Linear(c.d_model, out_dim, bias=True)
        self.reconstructor = nn.Linear(c.d_model, recon_dim, bias=True)
        # Classifier head for auxiliary spatial classification (detached gradient)
        self.classifier = nn.Linear(c.d_model, c.enc_in, bias=True)

    # ------------------------------------------------------------- forward

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor,
        x_dec: torch.Tensor,
        x_mark_dec: torch.Tensor,
        enc_y: torch.Tensor | None = None,
        dec_y: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x_enc:      (B, seq_len, enc_in)         – encoder value input.
            x_mark_enc: (B, seq_len, d_x)            – encoder time features.
            x_dec:      (B, label_len+pred_len, dec_in) – decoder value input.
            x_mark_dec: (B, label_len+pred_len, d_x)   – decoder time features.
            enc_y: Optional override (unused in the standard pipeline).
            dec_y: Optional override (unused in the standard pipeline).
            **kwargs: Ignored.
        Returns:
            forecast: (B, pred_len, c_out)
        """
        c = self.config

        # --- Embed encoder input ---
        enc_vt_emb, enc_s_emb, enc_var_idxs = self.enc_embedding(
            y=x_enc, x=x_mark_enc,
        )

        # --- Encode ---
        enc_out = self.encoder(
            val_time_emb=enc_vt_emb,
            space_emb=enc_s_emb,
            self_mask_seq=None,
        )

        # --- Embed decoder input ---
        dec_vt_emb, dec_s_emb, _ = self.dec_embedding(
            y=x_dec, x=x_mark_dec,
        )

        # --- Decode ---
        dec_out = self.decoder(
            val_time_emb=dec_vt_emb,
            space_emb=dec_s_emb,
            cross=enc_out,
            self_mask_seq=None,
            cross_mask_seq=None,
        )

        # --- Output projections ---
        forecast_out = self.forecaster(dec_out)

        if c.embed_method == "spatio-temporal":
            forecast_out = fold_for_pred(forecast_out, dy=c.dec_in)

        # Discard the start token / label portion, keep only the forecast
        forecast_out = forecast_out[:, -c.pred_len:, :]
        return forecast_out

    # -------------------------------------------------------- train / eval

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """
        Single training step.

        Expected batch format::

            {
                'x':      (B, seq_len, enc_in),
                'x_mark': (B, seq_len, d_x),
                'y':      (B, pred_len, c_out),
                'y_mark': (B, label_len+pred_len, d_x),
            }
        """
        self.train()
        self.to(device)
        c = self.config

        x = batch["x"].float().to(device)
        _xm = batch.get("x_mark")
        x_mark = _xm.float().to(device) if _xm is not None else None
        y = batch["y"].float().to(device)
        _ym = batch.get("y_mark")
        y_mark = _ym.float().to(device) if _ym is not None else None

        # Build decoder input: [label_part | zeros]
        y_full = batch.get("y_full")
        if y_full is not None:
            y_full = y_full.float().to(device)
        else:
            y_full = torch.cat([x[:, -c.label_len:, :], y], dim=1)

        dec_inp = torch.zeros(
            y_full.size(0), c.pred_len, y_full.size(-1), device=device,
        )
        dec_inp = torch.cat([y_full[:, :c.label_len, :], dec_inp], dim=1)

        outputs = self.forward(x, x_mark, dec_inp, y_mark)
        loss = loss_fn(outputs, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """Evaluate the model on ``batch`` without gradients.

        The decoder input is the first ``label_len`` steps of ``y_full`` (built from
        the end of ``x`` and ``y`` when absent) followed by ``pred_len`` zeros.

        Args:
            batch: Dict with ``x``, ``y`` and optionally ``x_mark``, ``y_mark``, ``y_full``.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            ``(loss, {"mse": loss, "mae": ...})``; the ``"mse"`` entry holds the value
            of ``loss_fn``.
        """
        self.eval()
        self.to(device)
        c = self.config

        with torch.no_grad():
            x = batch["x"].float().to(device)
            _xm = batch.get("x_mark")
            x_mark = _xm.float().to(device) if _xm is not None else None
            y = batch["y"].float().to(device)
            _ym = batch.get("y_mark")
            y_mark = _ym.float().to(device) if _ym is not None else None

            y_full = batch.get("y_full")
            if y_full is not None:
                y_full = y_full.float().to(device)
            else:
                y_full = torch.cat([x[:, -c.label_len:, :], y], dim=1)

            dec_inp = torch.zeros(
                y_full.size(0), c.pred_len, y_full.size(-1), device=device,
            )
            dec_inp = torch.cat([y_full[:, :c.label_len, :], dec_inp], dim=1)

            outputs = self.forward(x, x_mark, dec_inp, y_mark)
            loss = loss_fn(outputs, y)
            metrics = {
                "mse": loss.item(),
                "mae": torch.mean(torch.abs(outputs - y)).item(),
            }
        return loss.item(), metrics
