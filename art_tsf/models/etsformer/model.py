"""
ETSformer model implementation.

**ETSformer** replaces standard self-attention with:

* **Exponential Smoothing Attention (ESA)** — captures growth / trend
  via learnable exponential smoothing.
* **Frequency Attention (FA)** — captures seasonality via top-K
  Fourier components.

The architecture decomposes the input into *level*, *growth* and
*season* components following the classical ETS (Error-Trend-Season)
framework from statistical forecasting.

Architecture overview::

    x → ETSEmbedding → Encoder(Growth + Season + Level layers × N)
                                    ↓
                        Decoder(DampingLayer + slice) → pred(growth + season) + level

Based on: https://github.com/salesforce/ETSformer
Paper: "ETSformer: Exponential Smoothing Transformers for Time-series
        Forecasting" (2022)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import ETSformerConfig
from .modules import ETSEmbedding
from .encoder import EncoderLayer, Encoder
from .decoder import DecoderLayer, Decoder


# ======================================================================
# Data augmentation (training-time jitter / scale / shift)
# ======================================================================

class _Transform:
    """Simple training-time noise augmentation (as in the original repo)."""

    def __init__(self, sigma: float):
        """Store the noise level.

        Args:
            sigma: Standard deviation of the scale, shift and jitter noise.
        """
        self.sigma = sigma

    @torch.no_grad()
    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """Apply scale, shift and jitter noise to ``x`` (training-time augmentation)."""
        return self._jitter(self._shift(self._scale(x)))

    def _jitter(self, x: torch.Tensor) -> torch.Tensor:
        """Add Gaussian noise of standard deviation ``sigma`` to every value."""
        return x + torch.randn_like(x) * self.sigma

    def _scale(self, x: torch.Tensor) -> torch.Tensor:
        """Multiply each channel by ``1 + N(0, sigma)``."""
        return x * (torch.randn(x.size(-1), device=x.device) * self.sigma + 1)

    def _shift(self, x: torch.Tensor) -> torch.Tensor:
        """Add ``N(0, sigma)`` to each channel."""
        return x + torch.randn(x.size(-1), device=x.device) * self.sigma


# ======================================================================
# ETSformer
# ======================================================================

class ETSformer(BaseTransformerModel):
    """
    ETSformer: Exponential Smoothing Transformers for Time-series Forecasting.

    The model receives raw encoder input ``(B, seq_len, enc_in)`` and
    produces predictions ``(B, pred_len, c_out)``.  Unlike Informer /
    Autoformer it does **not** require a decoder input or time marks —
    the decoder purely projects the latent growth and season
    representations into the horizon.

    Args:
        config: Dictionary or :class:`ETSformerConfig`.
    """

    def __init__(self, config: Dict[str, Any] | ETSformerConfig):
        """Build the module; see the class docstring for the arguments."""
        if isinstance(config, dict):
            config = ETSformerConfig(**config)

        super().__init__(config.to_dict())
        self.config_obj = config

        assert config.e_layers == config.d_layers, (
            "ETSformer requires e_layers == d_layers "
            f"(got e_layers={config.e_layers}, d_layers={config.d_layers})"
        )

        self.seq_len = config.seq_len
        self.label_len = config.label_len
        self.pred_len = config.pred_len

        # Embedding
        self.enc_embedding = ETSEmbedding(
            config.enc_in, config.d_model, dropout=config.dropout
        )

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    config.d_model,
                    config.n_heads,
                    config.c_out,
                    config.seq_len,
                    config.pred_len,
                    config.K,
                    dim_feedforward=config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(config.e_layers)
            ]
        )

        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    config.d_model,
                    config.n_heads,
                    config.c_out,
                    config.pred_len,
                    dropout=config.dropout,
                )
                for _ in range(config.d_layers)
            ]
        )

        # Training-time augmentation
        self.transform = _Transform(sigma=config.std)

    # ==================================================================
    # repr / validate
    # ==================================================================

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config_obj
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("e_layers", c.e_layers),
            ("d_ff", c.d_ff),
            ("K", c.K),
            ("dropout", c.dropout),
            ("activation", c.activation),
        ]

    def _validate_config(self) -> None:
        """Check that the required config keys are present.

        Raises:
            ValueError: If a required key is missing.
        """
        required = [
            "seq_len", "pred_len", "enc_in", "c_out",
            "d_model", "n_heads", "e_layers", "d_layers", "K",
        ]
        for key in required:
            if key not in self.config:
                raise ValueError(
                    f"Missing required parameter '{key}' in ETSformer config."
                )

    # ==================================================================
    # Forward
    # ==================================================================

    def forward(
        self,
        input_ids: torch.Tensor,
        input_marks: Optional[torch.Tensor] = None,
        decoder_input_ids: Optional[torch.Tensor] = None,
        decoder_input_marks: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: ``(B, seq_len, enc_in)``
            input_marks: Ignored (kept for interface compatibility).
            decoder_input_ids: Ignored.
            decoder_input_marks: Ignored.

        Returns:
            ``(B, pred_len, c_out)``
        """
        x_enc = input_ids

        with torch.no_grad():
            if self.training:
                x_enc = self.transform.transform(x_enc)

        res = self.enc_embedding(x_enc)     # (B, T, d_model)
        level, growths, seasons, _, _ = self.encoder(res, x_enc, attn_mask=None)

        growth, season, _ = self.decoder(growths, seasons)

        preds = level[:, -1:] + growth + season     # (B, pred_len, c_out)
        return preds

    # ==================================================================
    # Training / evaluation
    # ==================================================================

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """Single training step.

        Accepted batch formats:

        * Encoder-only: ``{'x': ..., 'y': ...}``
        * Seq2Seq-compatible: ``{'x': ..., 'x_mark': ..., 'y': ...,
          'y_full': ..., 'y_mark': ...}``

        Only ``x`` and ``y`` are used; the rest are silently ignored.
        """
        self.train()
        x = batch["x"].float().to(device)
        y = batch["y"].float().to(device)

        optimizer.zero_grad()
        pred = self.forward(x)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        return loss.item()

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """Single evaluation step."""
        self.eval()
        with torch.no_grad():
            x = batch["x"].float().to(device)
            y = batch["y"].float().to(device)
            pred = self.forward(x)
            loss = loss_fn(pred, y)
        return loss.item(), {"predictions": pred}
