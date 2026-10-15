"""
iTransformer model implementation.

**iTransformer** inverts the standard Transformer by treating each
variate (channel) as a token rather than each time step.  Self-attention
captures multivariate correlations; the feed-forward network learns
nonlinear representations per variate.

Architecture overview::

    x (B, L, N)  →  [Instance Norm]  →  permute (B, N, L)
                 →  Linear(L, d_model) → (B, N, D)
                 →  Encoder (self-attn over N variate tokens)
                 →  Linear(D, S) → (B, N, S)
                 →  permute → (B, S, N)  →  [Instance Denorm]  →  output

Based on: https://github.com/thuml/iTransformer
Paper: "iTransformer: Inverted Transformers Are Effective for Time Series
        Forecasting" (ICLR 2024)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...data.revin import RevIN
from ...interfaces.base_model import BaseTransformerModel
from .config import iTransformerConfig
from .embed import InvertedEmbedding
from .encoder import EncoderLayer, Encoder


class iTransformer(BaseTransformerModel):
    """
    iTransformer: Inverted Transformers Are Effective for Time Series Forecasting.

    The model receives raw encoder input ``(B, seq_len, enc_in)`` and
    produces predictions ``(B, pred_len, c_out)``.  It does **not**
    require a decoder input or time marks — it is an encoder-only model
    where variates are the tokens.

    Args:
        config: Dictionary or :class:`iTransformerConfig`.
    """

    def __init__(self, config: Dict[str, Any] | iTransformerConfig):
        """Build the module; see the class docstring for the arguments."""
        if isinstance(config, dict):
            config = iTransformerConfig(**config)

        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.use_norm = config.use_norm
        self.output_attention = config.output_attention

        # Inverted embedding: maps (B, L, N) → (B, N, d_model)
        self.enc_embedding = InvertedEmbedding(
            seq_len=config.seq_len,
            d_model=config.d_model,
            dropout=config.dropout,
        )

        # Encoder stack
        self.encoder = Encoder(
            layers=[
                EncoderLayer(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(config.e_layers)
            ],
            norm_layer=nn.LayerNorm(config.d_model),
        )

        # Projector: maps d_model → pred_len per variate
        self.projector = nn.Linear(config.d_model, config.pred_len, bias=True)

        # Instance normalization via RevIN
        if self.use_norm:
            self.revin = RevIN(num_features=config.enc_in, affine=False)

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
            ("dropout", c.dropout),
            ("activation", c.activation),
            ("use_norm", c.use_norm),
        ]

    def _validate_config(self) -> None:
        """Check that the required config keys are present.

        Raises:
            ValueError: If a required key is missing.
        """
        required = [
            "seq_len", "pred_len", "enc_in", "c_out",
            "d_model", "n_heads", "e_layers",
        ]
        for key in required:
            if key not in self.config:
                raise ValueError(
                    f"Missing required parameter '{key}' in iTransformer config."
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
        x_enc = input_ids  # (B, L, N)

        # --- Instance normalization ---
        if self.use_norm:
            x_enc = self.revin(x_enc, "norm")

        # --- Inverted embedding ---
        # (B, L, N) → (B, N, d_model)
        enc_out = self.enc_embedding(x_enc)

        # --- Encoder ---
        # (B, N, d_model) → (B, N, d_model)
        enc_out, attns = self.encoder(enc_out)

        # --- Projection ---
        # (B, N, d_model) → (B, N, pred_len) → (B, pred_len, N)
        dec_out = self.projector(enc_out)  # (B, N, pred_len)
        dec_out = dec_out.permute(0, 2, 1)  # (B, pred_len, N)

        # --- Instance denormalization ---
        if self.use_norm:
            dec_out = self.revin(dec_out, "denorm")

        if self.output_attention:
            return dec_out, attns
        return dec_out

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
        """
        Single training step.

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
