"""
t-PatchGNN – main model file.

Reference: https://github.com/usail-hkust/t-PatchGNN
Paper:     https://openreview.net/pdf?id=UZlMXUGI6e (ICML 2024)

t-PatchGNN divides each univariate irregular time series into
"transformable patches" with a unified time horizon but varying
numbers of observations.  It combines Transformer (intra-series
temporal modelling) with time-adaptive GNNs (inter-series spatial
modelling) for irregular multivariate time series forecasting.
"""

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from src.interfaces.base_model import BaseTransformerModel
from src.models.tpatchgnn.config import tPatchGNNConfig
from src.models.tpatchgnn.embed import LearnableTimeEncoding
from src.models.tpatchgnn.encoder import tPatchGNNEncoder


class tPatchGNN(BaseTransformerModel):
    """
    t-PatchGNN: Irregular Multivariate Time Series Forecasting via
    Transformable Patching Graph Neural Networks (Zhang et al., ICML 2024).
    """

    def __init__(self, config: tPatchGNNConfig):
        self.config = config
        self._validate_config()
        super().__init__(config)
        self._build_model()

    # ---------------------------------------------------------------- repr

    def _repr_params(self) -> List[Tuple[str, Any]]:
        c = self.config
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("n_layers", c.n_layers),
            ("tf_layers", c.tf_layers),
            ("te_dim", c.te_dim),
            ("node_dim", c.node_dim),
            ("n_patches", c.n_patches),
            ("hop", c.hop),
            ("outlayer", c.outlayer),
            ("dropout", c.dropout),
        ]

    # -------------------------------------------------------------- config

    def _validate_config(self) -> None:
        if not isinstance(self.config, tPatchGNNConfig):
            raise TypeError(
                f"config must be tPatchGNNConfig, got {type(self.config)}"
            )
        self.config.validate()

    # --------------------------------------------------------- build model

    def _build_model(self) -> None:
        c = self.config

        # Encoder
        self.encoder = tPatchGNNEncoder(
            enc_in=c.enc_in,
            n_patches=c.n_patches,
            d_model=c.d_model,
            te_dim=c.te_dim,
            node_dim=c.node_dim,
            n_heads=c.n_heads,
            tf_layers=c.tf_layers,
            n_layers=c.n_layers,
            hop=c.hop,
            outlayer=c.outlayer,
            dropout=c.dropout,
            use_gradient_checkpointing=c.use_gradient_checkpointing,
        )

        # Decoder: encoder output + time encoding → per-variable predictions
        self.dec_time_encoding = LearnableTimeEncoding(c.te_dim)
        self.decoder = nn.Sequential(
            nn.Linear(c.d_model + c.te_dim, c.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(c.d_model, c.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(c.d_model, 1),
        )

        # Output projection when c_out != enc_in
        if c.c_out != c.enc_in:
            self.output_proj = nn.Linear(c.enc_in, c.c_out)
        else:
            self.output_proj = None

    # ------------------------------------------------------------- forward

    def forward(
        self,
        x: torch.Tensor,
        x_time: torch.Tensor,
        x_mask: torch.Tensor,
        pred_time: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass for irregular multivariate time series forecasting.

        Args:
            x:         (B, M, L, N) patched observation values.
            x_time:    (B, M, L, N) timestamps per observation [0, 1].
            x_mask:    (B, M, L, N) binary mask (1=observed, 0=padding).
            pred_time: (B, L_pred) timestamps to predict at [0, 1].
        Returns:
            (B, pred_len, c_out) forecast.
        """
        B = x.shape[0]
        N = self.config.enc_in
        L_pred = pred_time.shape[-1]

        # Encode
        h = self.encoder(x, x_time, x_mask)  # (B, N, d_model)

        # Decode: broadcast h over prediction timesteps
        h = h.unsqueeze(2).expand(-1, -1, L_pred, -1)  # (B, N, L_pred, D)

        # Time encoding for prediction timestamps
        pred_t = pred_time.view(B, 1, L_pred, 1).expand(-1, N, -1, -1)
        te_pred = self.dec_time_encoding(pred_t)  # (B, N, L_pred, te_dim)

        h = torch.cat([h, te_pred], dim=-1)  # (B, N, L_pred, D + te_dim)

        # MLP decoder → (B, N, L_pred, 1) → (B, N, L_pred)
        out = self.decoder(h).squeeze(-1)

        # Transpose to (B, L_pred, N)
        out = out.permute(0, 2, 1)

        # Project to c_out if needed
        if self.output_proj is not None:
            out = self.output_proj(out)

        return out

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
                'x':         (B, M, L, N),
                'x_time':    (B, M, L, N),
                'x_mask':    (B, M, L, N),
                'pred_time': (B, pred_len),
                'y':         (B, pred_len, c_out),
            }
        """
        self.train()
        self.to(device)

        x = batch["x"].float().to(device)
        x_time = batch["x_time"].float().to(device)
        x_mask = batch["x_mask"].float().to(device)
        pred_time = batch["pred_time"].float().to(device)
        y = batch["y"].float().to(device)

        outputs = self.forward(x, x_time, x_mask, pred_time)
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
        self.eval()
        self.to(device)

        with torch.no_grad():
            x = batch["x"].float().to(device)
            x_time = batch["x_time"].float().to(device)
            x_mask = batch["x_mask"].float().to(device)
            pred_time = batch["pred_time"].float().to(device)
            y = batch["y"].float().to(device)

            outputs = self.forward(x, x_time, x_mask, pred_time)
            loss = loss_fn(outputs, y)
            metrics = {
                "mse": loss.item(),
                "mae": torch.mean(torch.abs(outputs - y)).item(),
            }
        return loss.item(), metrics
