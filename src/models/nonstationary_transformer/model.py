"""Non-stationary Transformer model.

Paper: *Non-stationary Transformers: Exploring the Stationarity in Time
Series Forecasting* (Liu et al., NeurIPS 2022).
https://arxiv.org/abs/2205.14415
"""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.interfaces.base_model import BaseTransformerModel
from src.models.nonstationary_transformer.config import NonstationaryTransformerConfig
from src.models.nonstationary_transformer.embed import DataEmbedding
from src.models.nonstationary_transformer.attention import DSAttention, AttentionLayer
from src.models.nonstationary_transformer.encoder import Encoder, EncoderLayer
from src.models.nonstationary_transformer.decoder import Decoder, DecoderLayer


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

    def __init__(self, config: Any) -> None:
        if isinstance(config, dict):
            config = NonstationaryTransformerConfig(**config)

        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.label_len = config.label_len
        self.pred_len = config.pred_len
        self.output_attention = config.output_attention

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

        # --- Encoder ----------------------------------------------------------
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

        # --- Decoder ----------------------------------------------------------
        self.decoder = Decoder(
            [
                DecoderLayer(
                    # Masked self-attention
                    AttentionLayer(
                        DSAttention(
                            mask_flag=True,
                            attention_dropout=config.dropout,
                            output_attention=False,
                        ),
                        d_model=config.d_model,
                        n_heads=config.n_heads,
                    ),
                    # Cross-attention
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
        c = self.config_obj
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("e_layers", c.e_layers),
            ("d_layers", c.d_layers),
            ("d_ff", c.d_ff),
            ("p_hidden_dims", c.p_hidden_dims),
            ("p_hidden_layers", c.p_hidden_layers),
            ("dropout", c.dropout),
        ]

    def _validate_config(self) -> None:
        required = [
            "seq_len", "label_len", "pred_len",
            "enc_in", "dec_in", "c_out",
            "d_model", "n_heads",
        ]
        for key in required:
            if key not in self.config:
                raise ValueError(f"Missing required config parameter: {key}")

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

        # --- Encoder ----------------------------------------------------------
        enc_out = self.enc_embedding(input_ids, input_marks)
        enc_out, attns = self.encoder(enc_out, tau=tau, delta=delta)

        # --- Decoder ----------------------------------------------------------
        dec_out = self.dec_embedding(x_dec_new, decoder_input_marks)
        dec_out = self.decoder(dec_out, enc_out, tau=tau, delta=delta)

        # --- De-normalisation -------------------------------------------------
        dec_out = dec_out * std_enc + mean_enc

        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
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
        x_mark = batch["x_mark"].float().to(device)
        y = batch["y"].float().to(device)
        y_mark = batch["y_mark"].float().to(device)

        batch_y = batch.get("y_full", y)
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
        with torch.no_grad():
            x = batch["x"].float().to(device)
            x_mark = batch["x_mark"].float().to(device)
            y = batch["y"].float().to(device)
            y_mark = batch["y_mark"].float().to(device)

            batch_y = batch.get("y_full", y)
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
