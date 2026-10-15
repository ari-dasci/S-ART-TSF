"""
TimeXer – main model file.

Reference: https://github.com/thuml/TimeXer
Paper:     https://arxiv.org/abs/2402.19072

TimeXer empowers the canonical Transformer with the ability to reconcile
endogenous and exogenous information for time series forecasting.  It uses
patch-level representations for endogenous variables and variate-level
(inverted) representations for exogenous variables, with a learnable global
token as a bridge between the two via cross-attention.
"""

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import TimeXerConfig
from .embed import EnEmbedding, ExEmbedding, FlattenHead
from .encoder import TimeXerEncoderLayer, TimeXerEncoder


class TimeXer(BaseTransformerModel):
    """
    TimeXer (Wang et al., NeurIPS 2024).

    Two forecasting modes:
    - **M** (multivariate): all ``enc_in`` variables are endogenous, and
      the same variables are also used as exogenous context (self-context).
    - **MS** (multivariate-to-single): the last variable is the endogenous
      target; all other ``enc_in - 1`` variables are exogenous.
    """

    def __init__(self, config: TimeXerConfig):
        """Validate the configuration and build the model.

        Args:
            config: A :class:`TimeXerConfig`.

        Raises:
            TypeError: If ``config`` is not a :class:`TimeXerConfig`.
            AssertionError: If ``TimeXerConfig.validate()`` rejects a value.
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
            ("patch_len", c.patch_len),
            ("d_ff", c.d_ff),
            ("features", c.features),
            ("dropout", c.dropout),
        ]

    # -------------------------------------------------------------- config

    def _validate_config(self) -> None:
        """Check the config type and run its own validation.

        Raises:
            TypeError: If the config is not a :class:`TimeXerConfig`.
            AssertionError: If ``TimeXerConfig.validate()`` rejects a value.
        """
        if not isinstance(self.config, TimeXerConfig):
            raise TypeError(
                f"config must be TimeXerConfig, got {type(self.config)}"
            )
        self.config.validate()

    # --------------------------------------------------------- build model

    def _build_model(self) -> None:
        """Create the endogenous and exogenous embeddings, the encoder and the flatten head (with ``features='MS'`` the last channel is the target and the others are exogenous; otherwise every channel is both)."""
        c = self.config
        patch_num = c.seq_len // c.patch_len

        # Determine number of endogenous variables
        if c.features == "MS":
            n_en_vars = 1
        else:
            n_en_vars = c.enc_in
        self.n_en_vars = n_en_vars

        # --- Embeddings ---
        self.en_embedding = EnEmbedding(
            n_en_vars, c.d_model, c.patch_len, c.dropout,
        )
        self.ex_embedding = ExEmbedding(c.seq_len, c.d_model, c.dropout)

        # --- Encoder ---
        self.encoder = TimeXerEncoder(
            layers=[
                TimeXerEncoderLayer(
                    c.d_model, c.n_heads, c.d_ff,
                    dropout=c.dropout, activation=c.activation,
                )
                for _ in range(c.e_layers)
            ],
            d_model=c.d_model,
            use_gradient_checkpointing=c.use_gradient_checkpointing,
        )

        # --- Prediction head ---
        head_nf = c.d_model * (patch_num + 1)
        self.head = FlattenHead(
            n_en_vars, head_nf, c.pred_len, head_dropout=c.dropout,
        )

    # ------------------------------------------------------------- forward

    def _forecast(self, x_enc: torch.Tensor,
                  x_mark_enc: torch.Tensor | None) -> torch.Tensor:
        """
        Core forecasting logic shared by M and MS modes.

        The caller is responsible for slicing the endogenous / exogenous
        variables from ``x_enc`` appropriately.
        """
        c = self.config

        # --- 1. Instance normalization ---
        if c.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(
                x_enc.var(1, keepdim=True, unbiased=False) + 1e-5
            )
            x_enc = x_enc / stdev

        # --- 2. Split endogenous / exogenous ---
        if c.features == "MS":
            x_en = x_enc[:, :, -1:]                  # (B, L, 1)
            x_ex = x_enc[:, :, :-1]                   # (B, L, enc_in-1)
        else:  # "M"
            x_en = x_enc                              # (B, L, enc_in)
            x_ex = x_enc                              # (B, L, enc_in)

        # --- 3. Embed ---
        en_embed, n_vars = self.en_embedding(
            x_en.permute(0, 2, 1),                    # (B, n_en, L)
        )
        ex_embed = self.ex_embedding(x_ex, x_mark_enc)

        # --- 4. Encode ---
        enc_out = self.encoder(en_embed, ex_embed)

        # --- 5. Reshape and project ---
        enc_out = enc_out.reshape(
            -1, n_vars, enc_out.shape[-2], enc_out.shape[-1],
        )
        enc_out = enc_out.permute(0, 1, 3, 2)        # (B, V, D, P+1)
        dec_out = self.head(enc_out)                  # (B, V, pred_len)
        dec_out = dec_out.permute(0, 2, 1)            # (B, pred_len, V)

        # --- 6. De-normalization ---
        if c.use_norm:
            if c.features == "MS":
                dec_out = dec_out * stdev[:, 0, -1:].unsqueeze(1).repeat(
                    1, c.pred_len, 1,
                )
                dec_out = dec_out + means[:, 0, -1:].unsqueeze(1).repeat(
                    1, c.pred_len, 1,
                )
            else:
                dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(
                    1, c.pred_len, 1,
                )
                dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(
                    1, c.pred_len, 1,
                )

        return dec_out

    def forward(self, x_enc: torch.Tensor,
                x_mark_enc: torch.Tensor | None = None,
                **kwargs) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x_enc:      (B, seq_len, enc_in) – all input variables.
            x_mark_enc: (B, seq_len, d_mark) – time features (optional).
        Returns:
            (B, pred_len, c_out)
        """
        return self._forecast(x_enc, x_mark_enc)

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
                'y':      (B, pred_len, c_out),
                'x_mark': (B, seq_len, d_mark),   # optional
            }
        """
        self.train()
        self.to(device)

        x = batch["x"].float().to(device)
        y = batch["y"].float().to(device)
        x_mark = batch.get("x_mark")
        if x_mark is not None:
            x_mark = x_mark.float().to(device)

        outputs = self.forward(x, x_mark)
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

        Args:
            batch: Dict with ``x``, ``y`` and optionally ``x_mark`` (time features, embedded as
                extra exogenous tokens).
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            ``(loss, {"mse": loss, "mae": ...})``; the ``"mse"`` entry holds the value
            of ``loss_fn``.
        """
        self.eval()
        self.to(device)

        with torch.no_grad():
            x = batch["x"].float().to(device)
            y = batch["y"].float().to(device)
            x_mark = batch.get("x_mark")
            if x_mark is not None:
                x_mark = x_mark.float().to(device)

            outputs = self.forward(x, x_mark)
            loss = loss_fn(outputs, y)
            metrics = {
                "mse": loss.item(),
                "mae": torch.mean(torch.abs(outputs - y)).item(),
            }
        return loss.item(), metrics
