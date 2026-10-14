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

from ...interfaces.base_model import BaseTransformerModel
from .config import tPatchGNNConfig
from .embed import LearnableTimeEncoding
from .encoder import tPatchGNNEncoder


class tPatchGNN(BaseTransformerModel):
    """
    t-PatchGNN: Irregular Multivariate Time Series Forecasting via
    Transformable Patching Graph Neural Networks (Zhang et al., ICML 2024).
    """

    def __init__(self, config: tPatchGNNConfig):
        """Validate the configuration and build the model.

        Args:
            config: A :class:`tPatchGNNConfig`.

        Raises:
            TypeError: If ``config`` is not a :class:`tPatchGNNConfig`.
            AssertionError: If ``tPatchGNNConfig.validate()`` rejects a value.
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
        """Check the config type and run its own validation.

        Raises:
            TypeError: If the config is not a :class:`tPatchGNNConfig`.
            AssertionError: If ``tPatchGNNConfig.validate()`` rejects a value.
        """
        if not isinstance(self.config, tPatchGNNConfig):
            raise TypeError(
                f"config must be tPatchGNNConfig, got {type(self.config)}"
            )
        self.config.validate()

    # --------------------------------------------------------- build model

    def _build_model(self) -> None:
        """Create the encoder, the time encoding of the query times, the MLP decoder and, when enc_in != c_out, a channel projection."""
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

    def _prepare_irregular_batch(
        self, batch: Dict[str, torch.Tensor], device: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalise a batch for the forward pass.

        Accepts the canonical ``{x, y}`` dict from ``fit()`` **or** the full
        irregular format ``{x, x_time, x_mask, pred_time, y}``.

        When the irregular keys are absent the method synthesises sensible
        defaults so that the canonical API is usable out of the box:

        * ``x`` with shape ``(B, seq_len, N)`` is reshaped to
          ``(B, n_patches, patch_len, N)`` (requires ``seq_len == n_patches * patch_len``).
        * ``x_time`` – uniform timestamps in ``[0, 1]`` matching the input shape.
        * ``x_mask``  – all-ones (fully observed).
        * ``pred_time`` – uniform timestamps in ``(1, 2]`` of length ``pred_len``.
        """
        n_patches = self.config.n_patches
        pred_len = self.config.pred_len

        x_raw = batch["x"].float().to(device)
        y = batch["y"].float().to(device)

        # ---- reshape canonical (B, T, N) → (B, M, L, N) ----
        if x_raw.ndim == 3:
            B, T, N = x_raw.shape
            if T % n_patches != 0:
                raise ValueError(
                    f"tpatchgnn: seq_len ({T}) must be divisible by n_patches "
                    f"({n_patches}) to use the canonical API."
                )
            patch_len = T // n_patches
            x = x_raw.view(B, n_patches, patch_len, N)
        else:
            # Already in (B, M, L, N) form (custom data loader)
            x = x_raw
            B = x.shape[0]
            N = x.shape[-1]
            patch_len = x.shape[2]

        if "x_time" in batch:
            x_time = batch["x_time"].float().to(device)
        else:
            x_time = torch.linspace(0.0, 1.0, patch_len, device=device)
            x_time = x_time.view(1, 1, patch_len, 1).expand(B, n_patches, patch_len, N)

        if "x_mask" in batch:
            x_mask = batch["x_mask"].float().to(device)
        else:
            x_mask = torch.ones_like(x)

        if "pred_time" in batch:
            pred_time = batch["pred_time"].float().to(device)
        else:
            pred_time = torch.linspace(1.0, 2.0, pred_len, device=device)
            pred_time = pred_time.unsqueeze(0).expand(B, -1)

        return x, x_time, x_mask, pred_time, y

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """
        Single training step.

        Accepts the canonical ``{x, y}`` dict from ``fit()`` or the full
        irregular format ``{x, x_time, x_mask, pred_time, y}``.
        When irregular keys are absent, sensible defaults are generated.
        """
        self.train()
        self.to(device)

        x, x_time, x_mask, pred_time, y = self._prepare_irregular_batch(batch, device)

        optimizer.zero_grad()
        outputs = self.forward(x, x_time, x_mask, pred_time)
        loss = loss_fn(outputs, y)
        loss.backward()
        optimizer.step()
        return loss.item()

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Single evaluation step.

        Accepts the canonical ``{x, y}`` dict from ``fit()`` or the full
        irregular format ``{x, x_time, x_mask, pred_time, y}``.
        """
        self.eval()
        self.to(device)

        with torch.no_grad():
            x, x_time, x_mask, pred_time, y = self._prepare_irregular_batch(batch, device)
            outputs = self.forward(x, x_time, x_mask, pred_time)
            loss = loss_fn(outputs, y)
            metrics = {
                "mse": loss.item(),
                "mae": torch.mean(torch.abs(outputs - y)).item(),
            }
        return loss.item(), metrics
