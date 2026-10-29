"""Non-stationary Transformer model.

Paper: *Non-stationary Transformers: Exploring the Stationarity in Time
Series Forecasting* (Liu et al., NeurIPS 2022).
https://arxiv.org/abs/2205.14415
"""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import NonstationaryTransformerConfig
from .embed import DataEmbedding
from .attention import DSAttention, AttentionLayer
from .encoder import Encoder, EncoderLayer
from .decoder import Decoder, DecoderLayer


# ---------------------------------------------------------------------------
# Projector – MLP that learns de-stationary factors τ and δ
# ---------------------------------------------------------------------------

class Projector(nn.Module):
    """MLP to learn the de-stationary factors.

    Takes the *raw* (pre-normalisation) input and the normalisation
    statistics and produces a scalar (τ) or vector (δ) output.
    """

    def __init__(
        self,
        enc_in: int,
        seq_len: int,
        hidden_dims: Tuple[int, ...],
        hidden_layers: int,
        output_dim: int,
        kernel_size: int = 3,
    ) -> None:
        """Create the series convolution and the MLP.

        Args:
            enc_in: Number of input channels.
            seq_len: Input length (convolution channels: the time axis is compressed to 1).
            hidden_dims: Widths of the hidden layers.
            hidden_layers: Number of hidden layers.
            output_dim: Output width (1 for tau, ``seq_len`` for delta).
            kernel_size: Kernel size of the series convolution.
        """
        super().__init__()
        # Compress temporal dimension to 1
        self.series_conv = nn.Conv1d(
            in_channels=seq_len,
            out_channels=1,
            kernel_size=kernel_size,
            padding=1,
            padding_mode="circular",
            bias=False,
        )

        # MLP backbone: 2*enc_in → hidden → output_dim
        layers: List[nn.Module] = [nn.Linear(2 * enc_in, hidden_dims[0]), nn.ReLU()]
        for i in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dims[i], hidden_dims[i + 1]), nn.ReLU()]
        layers += [nn.Linear(hidden_dims[-1], output_dim, bias=False)]
        self.backbone = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:     (B, S, E)  raw encoder input.
            stats: (B, 1, E)  normalisation statistics (mean or std).

        Returns:
            (B, output_dim)
        """
        batch_size = x.shape[0]
        x = self.series_conv(x)              # (B, 1, E)
        x = torch.cat([x, stats], dim=1)     # (B, 2, E)
        x = x.view(batch_size, -1)           # (B, 2E)
        return self.backbone(x)              # (B, output_dim)


class NonstationaryDefaultBackbone(nn.Module):
    """Default encoder-decoder backbone used by NonstationaryTransformer."""

    def __init__(self, config: NonstationaryTransformerConfig) -> None:
        """Build the encoder and decoder with de-stationary attention.

        Args:
            config: The model configuration.
        """
        super().__init__()

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        DSAttention(
                            mask_flag=False,
                            attention_dropout=config.dropout,
                            output_attention=config.output_attention,
                        ),
                        d_model=config.d_model,
                        n_heads=config.n_heads,
                    ),
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(config.e_layers)
            ],
            norm_layer=nn.LayerNorm(config.d_model),
        )

        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        DSAttention(
                            mask_flag=True,
                            attention_dropout=config.dropout,
                            output_attention=False,
                        ),
                        d_model=config.d_model,
                        n_heads=config.n_heads,
                    ),
                    AttentionLayer(
                        DSAttention(
                            mask_flag=False,
                            attention_dropout=config.dropout,
                            output_attention=False,
                        ),
                        d_model=config.d_model,
                        n_heads=config.n_heads,
                    ),
                    d_model=config.d_model,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(config.d_layers)
            ],
            norm_layer=nn.LayerNorm(config.d_model),
            projection=nn.Linear(config.d_model, config.c_out, bias=True),
        )

    def forward(
        self,
        enc_emb: torch.Tensor,
        dec_emb: torch.Tensor,
        tau: torch.Tensor,
        delta: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """Encode, then decode with cross-attention to the encoder output.

        Args:
            enc_emb: Encoder embedding ``(B, seq_len, d_model)``.
            dec_emb: Decoder embedding ``(B, label_len + pred_len, d_model)``.
            tau: De-stationary scale factor.
            delta: De-stationary shift.

        Returns:
            ``(decoder_output, encoder_attentions)``.
        """
        enc_out, attns = self.encoder(enc_emb, tau=tau, delta=delta)
        dec_out = self.decoder(dec_emb, enc_out, tau=tau, delta=delta)
        return dec_out, attns


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class NonstationaryTransformer(BaseTransformerModel):
    """Non-stationary Transformer for time-series forecasting.

    The model wraps a standard encoder-decoder Transformer with two
    additions:
    1. **Series Stationarisation** – instance normalisation of the input.
    2. **De-stationary Attention** – learned factors τ (rescale) and δ
       (shift) that are injected into the attention scores to compensate
       for the stationarisation.
    """

    def __init__(
        self,
        config: Any,
        backbone: Optional[nn.Module] = None,
    ) -> None:
        """Build the embeddings, the backbone and the tau / delta projectors.

        Args:
            config: A :class:`NonstationaryTransformerConfig` or a dict of its fields.
            backbone: Optional encoder-decoder replacing the default one.
        """
        if isinstance(config, dict):
            config = NonstationaryTransformerConfig(**config)

        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.label_len = config.label_len
        self.pred_len = config.pred_len
        self.output_attention = config.output_attention
        self._external_backbone = backbone

        # --- Embeddings -------------------------------------------------------
        self.enc_embedding = DataEmbedding(
            c_in=config.enc_in,
            d_model=config.d_model,
            freq=config.freq,
            dropout=config.dropout,
        )
        self.dec_embedding = DataEmbedding(
            c_in=config.dec_in,
            d_model=config.d_model,
            freq=config.freq,
            dropout=config.dropout,
        )

        # --- Encoder-decoder backbone (injectable) ---------------------------
        if self._external_backbone is not None:
            self.backbone = self._external_backbone
        elif config.backbone == "default":
            self.backbone = NonstationaryDefaultBackbone(config)
        else:
            raise ValueError(
                f"Unsupported NonstationaryTransformer backbone: {config.backbone}"
            )

        # Compatibility attributes expected by existing code/tests.
        self.encoder = getattr(self.backbone, "encoder", None)
        self.decoder = getattr(self.backbone, "decoder", None)

        # --- De-stationary Projectors -----------------------------------------
        self.tau_learner = Projector(
            enc_in=config.enc_in,
            seq_len=config.seq_len,
            hidden_dims=config.p_hidden_dims,
            hidden_layers=config.p_hidden_layers,
            output_dim=1,
        )
        self.delta_learner = Projector(
            enc_in=config.enc_in,
            seq_len=config.seq_len,
            hidden_dims=config.p_hidden_dims,
            hidden_layers=config.p_hidden_layers,
            output_dim=config.seq_len,
        )

    # ------------------------------------------------------------------
    # Repr helpers
    # ------------------------------------------------------------------

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config_obj
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("e_layers", c.e_layers),
            ("d_layers", c.d_layers),
            ("d_ff", c.d_ff),
            ("p_hidden_dims", c.p_hidden_dims),
            ("p_hidden_layers", c.p_hidden_layers),
            ("backbone", c.backbone),
            ("dropout", c.dropout),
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
        for key in required:
            if key not in self.config:
                raise ValueError(f"Missing required config parameter: {key}")
        if self.config.get("backbone", "default") not in ("default",):
            raise ValueError(
                "Unsupported 'backbone' in config. Supported values: ['default']"
            )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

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
            input_ids:          (B, seq_len, enc_in) encoder input.
            input_marks:        (B, seq_len, T) time features for encoder.
            decoder_input_ids:  (B, label_len+pred_len, dec_in).
            decoder_input_marks:(B, label_len+pred_len, T).

        Returns:
            (B, pred_len, c_out)
        """
        x_raw = input_ids.clone().detach()

        # --- Series Stationarisation ------------------------------------------
        mean_enc = input_ids.mean(1, keepdim=True).detach()          # (B, 1, E)
        input_ids = input_ids - mean_enc
        std_enc = torch.sqrt(
            torch.var(input_ids, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()                                                    # (B, 1, E)
        input_ids = input_ids / std_enc

        if decoder_input_ids is None:
            decoder_input_ids = torch.zeros(
                input_ids.size(0),
                self.label_len + self.pred_len,
                input_ids.size(-1),
                device=input_ids.device,
                dtype=input_ids.dtype,
            )
        if decoder_input_ids.size(1) < self.pred_len:
            raise ValueError(
                "decoder_input_ids must have length >= pred_len "
                f"(got {decoder_input_ids.size(1)} < {self.pred_len})."
            )

        # Build decoder input: [normalised tail, zeros for prediction]
        x_dec_new = torch.cat(
            [
                input_ids[:, -self.label_len:, :],
                torch.zeros_like(decoder_input_ids[:, -self.pred_len:, :]),
            ],
            dim=1,
        )

        # --- Learn de-stationary factors --------------------------------------
        tau = self.tau_learner(x_raw, std_enc).clamp(-5.0, 5.0).exp()  # (B, 1) positive
        delta = self.delta_learner(x_raw, mean_enc)      # (B, seq_len)

        # --- Backbone (encoder + decoder) ------------------------------------
        enc_emb = self.enc_embedding(input_ids, input_marks)
        dec_emb = self.dec_embedding(x_dec_new, decoder_input_marks)
        backbone_out = self.backbone(enc_emb, dec_emb, tau=tau, delta=delta)
        if isinstance(backbone_out, tuple):
            dec_out, backbone_attns = backbone_out
        else:
            dec_out, backbone_attns = backbone_out, None

        if dec_out.ndim != 3:
            raise ValueError(
                "Nonstationary backbone must return a 3D tensor (B, L, C)."
            )

        # --- De-normalisation -------------------------------------------------
        dec_out = dec_out * std_enc + mean_enc

        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], backbone_attns
        return dec_out[:, -self.pred_len:, :]

    # ------------------------------------------------------------------
    # Train / eval steps
    # ------------------------------------------------------------------

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """
        Expected batch:
            'x':      (B, seq_len, enc_in)
            'x_mark': (B, seq_len, T)
            'y':      (B, pred_len, c_out)
            'y_full': (B, label_len+pred_len, dec_in)  — optional
            'y_mark': (B, label_len+pred_len, T)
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
        dec_inp = torch.zeros(
            [batch_y.shape[0], self.pred_len, batch_y.shape[-1]],
            device=device,
        ).float()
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

        The decoder input is the first ``label_len`` steps of ``y_full`` (the end
        of the history; built from the end of ``x`` if absent) followed by ``pred_len`` zeros.

        Args:
            batch: Dict with ``x``, ``y`` and optionally ``x_mark``, ``y_mark``, ``y_full``.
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
            ).float()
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
