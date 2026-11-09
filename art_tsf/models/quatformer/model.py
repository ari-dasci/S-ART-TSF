"""Quatformer main model."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import QuatformerConfig
from .attention import DecouplingLearningToRotateAttentionLayer
from .embed import DataEmbeddingWithoutPosition
from .blocks import (
    TrendNorm,
    SeriesDecomp,
    QuatEncoderLayer,
    QuatEncoder,
    QuatDecoderLayer,
    QuatDecoder,
)


class Quatformer(BaseTransformerModel):
    """
    Quatformer: Quaternion Transformer for Complicated Periodical
    Time Series Forecasting.

    Encoder-decoder model that uses quaternion rotation attention
    to capture multi-periodic patterns. Includes learned omega
    (frequency) and theta (phase) parameters with regularization.

    Paper: KDD 2022
    """

    def __init__(self, config) -> None:
        """Build the embeddings, the quaternion encoder-decoder and the projection.

        Args:
            config: A :class:`QuatformerConfig` or a dict of its fields.
        """
        if isinstance(config, dict):
            config = QuatformerConfig(**config)
        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.label_len = config.label_len
        self.pred_len = config.pred_len
        self.lambda_1 = config.lambda_1
        self.lambda_2 = config.lambda_2
        self.output_attention = config.output_attention

        # Decomposition
        self.decomp = SeriesDecomp(config.moving_avg)

        # TrendNorm
        self.trend_norm_enc = TrendNorm(
            config.d_model, config.seq_len,
            order=config.order, kernel_size=config.moving_avg,
        )
        dec_len = config.label_len + config.pred_len
        self.trend_norm_dec = TrendNorm(
            config.d_model, dec_len,
            order=config.order, kernel_size=config.moving_avg,
        )

        # Embedding (without positional encoding — rotation handles it)
        self.enc_embedding = DataEmbeddingWithoutPosition(
            config.enc_in, config.d_model, config.embed, config.freq, config.dropout,
        )
        self.dec_embedding = DataEmbeddingWithoutPosition(
            config.dec_in, config.d_model, config.embed, config.freq, config.dropout,
        )

        # Encoder
        self.encoder = QuatEncoder(
            [
                QuatEncoderLayer(
                    DecouplingLearningToRotateAttentionLayer(
                        config.seq_len, config.seq_len,
                        config.d_model, config.n_heads,
                        period_type=config.period_type,
                        n_periods=config.n_periods,
                        mask_flag=False,
                        attention_dropout=config.dropout,
                        output_attention=config.output_attention,
                    ),
                    config.d_model,
                    seq_len=config.seq_len,
                    d_ff=config.d_ff,
                    moving_avg=config.moving_avg,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(config.e_layers)
            ],
        )

        # Decoder
        self.decoder = QuatDecoder(
            [
                QuatDecoderLayer(
                    DecouplingLearningToRotateAttentionLayer(
                        dec_len, dec_len,
                        config.d_model, config.n_heads,
                        period_type=config.period_type,
                        n_periods=config.n_periods,
                        mask_flag=False,
                        attention_dropout=config.dropout,
                        output_attention=False,
                    ),
                    DecouplingLearningToRotateAttentionLayer(
                        dec_len, config.seq_len,
                        config.d_model, config.n_heads,
                        period_type=config.period_type,
                        n_periods=config.n_periods,
                        mask_flag=False,
                        attention_dropout=config.dropout,
                        output_attention=config.output_attention,
                    ),
                    config.d_model,
                    config.c_out,
                    seq_len=dec_len,
                    d_ff=config.d_ff,
                    moving_avg=config.moving_avg,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(config.d_layers)
            ],
            projection=nn.Linear(config.d_model, config.c_out, bias=True),
        )

    # ------------------------------------------------------------------ #
    #  Repr / validation
    # ------------------------------------------------------------------ #

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config_obj
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("e_layers", c.e_layers),
            ("d_layers", c.d_layers),
            ("n_periods", c.n_periods),
            ("period_type", c.period_type),
            ("lambda_1", c.lambda_1),
            ("lambda_2", c.lambda_2),
        ]

    def _validate_config(self) -> None:
        """Check that the required config keys are present.

        Raises:
            ValueError: If a required key is missing.
        """
        required = [
            "seq_len", "label_len", "pred_len",
            "enc_in", "dec_in", "c_out",
            "d_model", "n_heads",
        ]
        for p in required:
            if p not in self.config:
                raise ValueError(f"Missing required config parameter: {p}")

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor,
        x_dec: Optional[torch.Tensor] = None,
        x_mark_dec: Optional[torch.Tensor] = None,
        enc_self_mask: Optional[torch.Tensor] = None,
        dec_self_mask: Optional[torch.Tensor] = None,
        dec_enc_mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            x_enc: (B, seq_len, enc_in)
            x_mark_enc: (B, seq_len, time_features)
            x_dec: (B, label_len + pred_len, dec_in) — if None, auto-constructed
            x_mark_dec: (B, label_len + pred_len, time_features)

        Returns:
            During training:
                (output, regularization_loss)  — shape (B, pred_len, c_out)
            During eval:
                output (B, pred_len, c_out)
        """
        is_training = self.training

        # Auto-construct decoder input if not provided
        if x_dec is None:
            mean = x_enc.mean(dim=1, keepdim=True).expand(-1, self.pred_len, -1)
            x_dec = torch.cat([x_enc[:, -self.label_len:, :], mean], dim=1)

        if x_mark_dec is None and x_mark_enc is not None:
            # Repeat last marks for pred_len
            x_mark_dec = torch.cat([
                x_mark_enc[:, -self.label_len:, :],
                x_mark_enc[:, -1:, :].expand(-1, self.pred_len, -1),
            ], dim=1)

        # Encoder
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out = self.trend_norm_enc(enc_out)
        enc_out, attns, omegas_pen_enc, thetas_pen_enc = self.encoder(
            enc_out, attn_mask=enc_self_mask, is_training=is_training,
        )

        # Decoder
        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.trend_norm_dec(dec_out)
        dec_out, omegas_pen_dec, thetas_pen_dec = self.decoder(
            dec_out, enc_out,
            x_mask=dec_self_mask, cross_mask=dec_enc_mask,
            is_training=is_training,
        )

        # Residual connection
        dec_out = dec_out + x_dec

        # Regularization loss
        device = dec_out.device
        omegas_loss = torch.tensor(0.0, device=device)
        thetas_loss = torch.tensor(0.0, device=device)
        omegas_penalties = omegas_pen_enc + omegas_pen_dec
        thetas_penalties = thetas_pen_enc + thetas_pen_dec
        for op, tp in zip(omegas_penalties, thetas_penalties):
            omegas_loss = omegas_loss + op
            thetas_loss = thetas_loss + tp

        enc_size = self.seq_len
        dec_size = self.label_len + self.pred_len
        cfg = self.config_obj
        B = x_enc.size(0)
        denom_omega = (
            (cfg.e_layers * 2 * (enc_size - 1) + cfg.d_layers * ((enc_size - 1) + 3 * (dec_size - 1)))
            * cfg.n_heads * cfg.n_periods * max(B, 1)
        )
        denom_theta = (
            (cfg.e_layers * 2 * enc_size + cfg.d_layers * (enc_size + 3 * dec_size))
            * cfg.n_heads * cfg.n_periods * max(B, 1)
        )
        omegas_loss = omegas_loss / max(denom_omega, 1)
        thetas_loss = thetas_loss / max(denom_theta, 1)
        regularization_loss = self.lambda_1 * omegas_loss + self.lambda_2 * thetas_loss

        output = dec_out[:, -self.pred_len:, :]

        if is_training:
            return output, regularization_loss
        return output

    # ------------------------------------------------------------------ #
    #  Training / evaluation helpers
    # ------------------------------------------------------------------ #

    def train_step(
        self,
        batch: Tuple[torch.Tensor, ...],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: torch.device,
    ) -> float:
        """Run one optimisation step on ``batch``.

        Args:
            batch: Dict with ``x`` and ``y`` and optionally ``x_mark`` (zeros of width
                ``d_mark`` when absent), ``x_dec`` and ``x_mark_dec``; or a tuple
                ``(x, x_mark, [x_dec, [x_mark_dec,]] y)``.
            optimizer: Optimizer to step.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            The loss value, including Quatformer's regularisation term. Gradients are
            clipped to norm 1.
        """
        self.train()
        self.to(device)

        if isinstance(batch, dict):
            x_enc = batch["x"].float().to(device)
            _xm = batch.get("x_mark")
            d_mark = self._get_config_value("d_mark", 4)
            x_mark_enc = (_xm.float().to(device) if _xm is not None
                          else torch.zeros(x_enc.shape[0], x_enc.shape[1], d_mark,
                                           device=device, dtype=x_enc.dtype))
            y = batch["y"].float().to(device)
            x_dec = batch.get("x_dec")
            x_mark_dec = batch.get("x_mark_dec")
            if x_dec is not None:
                x_dec = x_dec.float().to(device)
            if x_mark_dec is not None:
                x_mark_dec = x_mark_dec.float().to(device)
        else:
            x_enc = batch[0].float().to(device)
            x_mark_enc = batch[1].float().to(device)
            y = batch[-1].float().to(device)
            x_dec = batch[2].float().to(device) if len(batch) > 3 else None
            x_mark_dec = batch[3].float().to(device) if len(batch) > 4 else None

        optimizer.zero_grad()
        output, reg_loss = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
        loss = loss_fn(output, y) + reg_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        optimizer.step()
        return loss.item()

    def eval_step(
        self,
        batch: Tuple[torch.Tensor, ...],
        loss_fn: nn.Module,
        device: torch.device,
    ) -> Tuple[float, Dict[str, Any]]:
        """Evaluate the model on ``batch`` without gradients.

        Args:
            batch: Same layout as in :meth:`train_step`.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            ``(loss, {"mse": ..., "mae": ...})``.
        """
        self.eval()
        self.to(device)

        if isinstance(batch, dict):
            x_enc = batch["x"].float().to(device)
            _xm = batch.get("x_mark")
            d_mark = self._get_config_value("d_mark", 4)
            x_mark_enc = (_xm.float().to(device) if _xm is not None
                          else torch.zeros(x_enc.shape[0], x_enc.shape[1], d_mark,
                                           device=device, dtype=x_enc.dtype))
            y = batch["y"].float().to(device)
            x_dec = batch.get("x_dec")
            x_mark_dec = batch.get("x_mark_dec")
            if x_dec is not None:
                x_dec = x_dec.float().to(device)
            if x_mark_dec is not None:
                x_mark_dec = x_mark_dec.float().to(device)
        else:
            x_enc = batch[0].float().to(device)
            x_mark_enc = batch[1].float().to(device)
            y = batch[-1].float().to(device)
            x_dec = batch[2].float().to(device) if len(batch) > 3 else None
            x_mark_dec = batch[3].float().to(device) if len(batch) > 4 else None

        with torch.no_grad():
            output = self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
            loss = loss_fn(output, y)

        metrics = {
            "mse": nn.MSELoss()(output, y).item(),
            "mae": nn.L1Loss()(output, y).item(),
        }
        return loss.item(), metrics
