"""Vanilla Transformer model for time series forecasting.

Paper: "Attention Is All You Need"  (Vaswani et al., NeurIPS 2017)
Reference: https://arxiv.org/abs/1706.03762
"""

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import TransformerConfig
from .embed import DataEmbedding
from .attention import FullAttention, AttentionLayer
from .encoder import Encoder, EncoderLayer
from .decoder import Decoder, DecoderLayer


class VanillaTransformer(BaseTransformerModel):
    """
    Vanilla Transformer adapted for long-/short-term time-series forecasting.

    Encoder–decoder architecture with full O(L²) self-attention,
    cross-attention in the decoder, and Conv1d-based feed-forward blocks.
    """

    def __init__(self, config: Dict[str, Any] | TransformerConfig):
        """Build the embeddings, the encoder-decoder and the projection.

        Args:
            config: A :class:`TransformerConfig` or a dict of its fields.
        """
        if isinstance(config, dict):
            config = TransformerConfig(**config)

        super().__init__(config.to_dict())

        self.config_obj = config
        self.seq_len = config.seq_len
        self.label_len = config.label_len
        self.pred_len = config.pred_len

        self._build_model(config)

    # ------------------------------------------------------------------ #
    #  Construction helpers
    # ------------------------------------------------------------------ #

    def _build_model(self, c: TransformerConfig) -> None:
        """Instantiate all sub-modules."""

        d_model = c.hidden_size
        n_heads = c.num_attention_heads
        d_ff = c.intermediate_size
        dropout = c.hidden_dropout_prob
        attn_dropout = c.attention_probs_dropout_prob
        activation = c.hidden_act
        use_ckpt = c.use_gradient_checkpointing

        # ---------- Embeddings ---------- #
        self.enc_embedding = DataEmbedding(
            c_in=c.enc_in, d_model=d_model,
            embed_type=c.embed_type, freq=c.freq, dropout=dropout,
        )
        self.dec_embedding = DataEmbedding(
            c_in=c.dec_in, d_model=d_model,
            embed_type=c.embed_type, freq=c.freq, dropout=dropout,
        )

        # ---------- Encoder ---------- #
        self.encoder = Encoder(
            layers=[
                EncoderLayer(
                    attention=AttentionLayer(
                        FullAttention(mask_flag=False, attention_dropout=attn_dropout),
                        d_model=d_model, n_heads=n_heads,
                    ),
                    d_model=d_model, d_ff=d_ff,
                    dropout=dropout, activation=activation,
                )
                for _ in range(c.num_hidden_layers)
            ],
            norm_layer=nn.LayerNorm(d_model),
            use_gradient_checkpointing=use_ckpt,
        )

        # ---------- Decoder ---------- #
        self.decoder = Decoder(
            layers=[
                DecoderLayer(
                    self_attention=AttentionLayer(
                        FullAttention(mask_flag=True, attention_dropout=attn_dropout),
                        d_model=d_model, n_heads=n_heads,
                    ),
                    cross_attention=AttentionLayer(
                        FullAttention(mask_flag=False, attention_dropout=attn_dropout),
                        d_model=d_model, n_heads=n_heads,
                    ),
                    d_model=d_model, d_ff=d_ff,
                    dropout=dropout, activation=activation,
                )
                for _ in range(c.num_decoder_layers)
            ],
            norm_layer=nn.LayerNorm(d_model),
            projection=nn.Linear(d_model, c.c_out, bias=True),
            use_gradient_checkpointing=use_ckpt,
        )

    # ------------------------------------------------------------------ #
    #  BaseTransformerModel interface
    # ------------------------------------------------------------------ #

    def _validate_config(self) -> None:
        """Check that the required config keys are present.

        Raises:
            ValueError: If a required key is missing.
        """
        required = [
            "seq_len", "label_len", "pred_len",
            "enc_in", "dec_in", "c_out",
            "hidden_size", "num_attention_heads",
            "num_hidden_layers", "num_decoder_layers",
        ]
        for key in required:
            if key not in self.config:
                raise ValueError(f"Missing required config parameter: {key}")

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config_obj
        return [
            ("hidden_size", c.hidden_size),
            ("num_attention_heads", c.num_attention_heads),
            ("num_hidden_layers", c.num_hidden_layers),
            ("num_decoder_layers", c.num_decoder_layers),
            ("intermediate_size", c.intermediate_size),
            ("activation", c.hidden_act),
            ("dropout", c.hidden_dropout_prob),
        ]

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor,
        x_dec: torch.Tensor,
        x_mark_dec: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            x_enc:      (B, seq_len, enc_in)
            x_mark_enc: (B, seq_len, d_mark)
            x_dec:      (B, label_len + pred_len, dec_in)
            x_mark_dec: (B, label_len + pred_len, d_mark)

        Returns:
            output: (B, pred_len, c_out)
        """
        # Encode
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out = self.encoder(enc_out)

        # Decode
        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out)

        return dec_out[:, -self.pred_len:, :]

    # ------------------------------------------------------------------ #
    #  Train / Eval steps
    # ------------------------------------------------------------------ #

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """Run one optimisation step on ``batch``.

        The decoder input is the first ``label_len`` steps of ``y_full`` (the end of
        the history; built from the end of ``x`` if absent) followed by ``pred_len`` zeros.

        Args:
            batch: Dict with ``x``, ``y`` and optionally ``x_mark``, ``y_mark``, ``y_full``.
            optimizer: Optimizer to step.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            The loss value.
        """
        x = batch["x"].float().to(device)
        _xm = batch.get("x_mark")
        x_mark = _xm.float().to(device) if _xm is not None else None
        y = batch["y"].float().to(device)
        _ym = batch.get("y_mark")
        y_mark = _ym.float().to(device) if _ym is not None else None
        # Without y_full the decoder context is the end of the history, as in
        # Scaleformer and TFT. Slicing it from y would show the decoder the target.
        batch_y = batch.get("y_full")
        batch_y = (batch_y.float().to(device) if batch_y is not None
                   else torch.cat([x[:, -self.label_len:, :], y], dim=1))

        # Build decoder input: label_len known context + zeros for pred_len
        dec_inp = torch.zeros(
            [batch_y.shape[0], self.pred_len, batch_y.shape[-1]],
            device=device,
        )
        dec_inp = torch.cat(
            [batch_y[:, : self.label_len, :].float().to(device), dec_inp], dim=1
        )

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

        The decoder input is the first ``label_len`` steps of ``y_full`` (the end of
        the history; built from the end of ``x`` if absent) followed by ``pred_len`` zeros.

        Args:
            batch: Same layout as in :meth:`train_step`.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            ``(loss, {"mse": loss, "mae": ...})``; the ``"mse"`` entry holds the value
            of ``loss_fn``.
        """
        with torch.no_grad():
            x = batch["x"].float().to(device)
            _xm = batch.get("x_mark")
            x_mark = _xm.float().to(device) if _xm is not None else None
            y = batch["y"].float().to(device)
            _ym = batch.get("y_mark")
            y_mark = _ym.float().to(device) if _ym is not None else None
            # Without y_full the decoder context is the end of the history, as in
            # Scaleformer and TFT. Slicing it from y would show the decoder the target.
            batch_y = batch.get("y_full")
            batch_y = (batch_y.float().to(device) if batch_y is not None
                       else torch.cat([x[:, -self.label_len:, :], y], dim=1))

            dec_inp = torch.zeros(
                [batch_y.shape[0], self.pred_len, batch_y.shape[-1]],
                device=device,
            )
            dec_inp = torch.cat(
                [batch_y[:, : self.label_len, :].float().to(device), dec_inp], dim=1
            )

            outputs = self.forward(x, x_mark, dec_inp, y_mark)
            loss = loss_fn(outputs, y)

            metrics = {
                "mse": loss.item(),
                "mae": torch.mean(torch.abs(outputs - y)).item(),
            }

        return loss.item(), metrics
