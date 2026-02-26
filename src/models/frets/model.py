"""
FreTS model implementation.

FreTS (Frequency-domain MLPs for Time Series Forecasting) adapted to the
S-TransformerTS interface via BaseTransformerModel.

Based on: https://github.com/thuml/Time-Series-Library/blob/main/models/FreTS.py
Paper: "FreTS: Frequency-enhanced Time Series Forecasting with Mixture of Experts"
       https://arxiv.org/pdf/2311.06184.pdf

Architecture:
    1. TokenEmbedding: scalar → embed_size via learnable element-wise multiplication.
    2. (Optional) MLPChannel: frequency-domain MLP across the channel dimension.
    3. MLPTemporal: frequency-domain MLP across the temporal dimension.
    4. Residual connection + FC projection → [B, pred_len, C].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Tuple

from src.interfaces.base_model import BaseTransformerModel
from src.models.frets.config import FreTSConfig
from src.models.frets.embed import TokenEmbedding
from src.models.frets.mlp import MLPTemporal, MLPChannel


class FreTS(BaseTransformerModel):
    """
    FreTS: Frequency-enhanced Time Series Forecasting.

    This implementation follows the original architecture faithfully:
    - ``TokenEmbedding``: dimension extension [B, T, N] → [B, N, T, D].
    - ``MLPChannel``: optional channel mixing in the frequency domain.
    - ``MLPTemporal``: temporal mixing in the frequency domain.
    - Residual connection + FC head for forecasting.

    Args:
        config: Dictionary or ``FreTSConfig`` with model hyper-parameters.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize FreTS model.

        Args:
            config: Configuration dictionary or :class:`FreTSConfig` instance
                    with keys ``seq_len``, ``pred_len``, ``enc_in``, etc.
        """
        # Convert dict → FreTSConfig if needed
        if isinstance(config, dict):
            config_obj = FreTSConfig(**config)
        else:
            config_obj = config
        super().__init__(config_obj.to_dict())
        self.config_obj = config_obj

        self.seq_len = config_obj.seq_len
        self.pred_len = config_obj.pred_len
        self.feature_size = config_obj.enc_in
        self.embed_size = config_obj.embed_size
        self.hidden_size = config_obj.hidden_size
        self.channel_independence = config_obj.channel_independence
        self.sparsity_threshold = config_obj.sparsity_threshold
        self.scale = config_obj.scale

        # --- Modules ---
        # 1. Dimension-extension embedding
        self.embedding = TokenEmbedding(embed_size=self.embed_size)

        # 2. Frequency-domain channel mixer (only when channel_independence == '0')
        if self.channel_independence == '0':
            self.mlp_channel = MLPChannel(
                embed_size=self.embed_size,
                feature_size=self.feature_size,
                sparsity_threshold=self.sparsity_threshold,
                scale=self.scale,
            )

        # 3. Frequency-domain temporal mixer
        self.mlp_temporal = MLPTemporal(
            embed_size=self.embed_size,
            seq_len=self.seq_len,
            sparsity_threshold=self.sparsity_threshold,
            scale=self.scale,
        )

        # 4. Output projection: flatten [T, D] → pred_len
        self.fc = nn.Sequential(
            nn.Linear(self.seq_len * self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.pred_len),
        )

    # ------------------------------------------------------------------
    # BaseTransformerModel interface
    # ------------------------------------------------------------------

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config_obj
        return [
            ('embed_size',            c.embed_size),
            ('hidden_size',           c.hidden_size),
            ('channel_independence',  c.channel_independence),
            ('sparsity_threshold',    c.sparsity_threshold),
            ('dropout',               c.dropout),
        ]

    def _validate_config(self) -> None:
        """Validate that required FreTS configuration keys are present."""
        required_keys = ['seq_len', 'pred_len', 'enc_in']
        for key in required_keys:
            if key not in self.config:
                raise ValueError(
                    f"Missing required parameter '{key}' in FreTS configuration."
                )

    def forecast(self, x_enc: torch.Tensor) -> torch.Tensor:
        """
        Forecast future values.

        Args:
            x_enc: Input time series of shape [B, T, N].

        Returns:
            Predictions of shape [B, pred_len, N].
        """
        B, T, N = x_enc.shape

        # Embedding: [B, T, N] → [B, N, T, D]
        x = self.embedding(x_enc)
        bias = x  # for residual connection

        # Channel mixing (optional)
        if self.channel_independence == '0':
            x = self.mlp_channel(x)

        # Temporal mixing
        x = self.mlp_temporal(x)

        # Residual connection
        x = x + bias

        # Flatten [B, N, T, D] → [B, N, T*D] → project → [B, N, pred_len]
        x = self.fc(x.reshape(B, N, -1))

        # [B, N, pred_len] → [B, pred_len, N]
        return x.permute(0, 2, 1)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass for FreTS.

        Args:
            input_ids: Input time series of shape [Batch, Seq_len, Channels].

        Returns:
            Predictions of shape [Batch, Pred_len, Channels].
        """
        dec_out = self.forecast(input_ids)
        return dec_out[:, -self.pred_len:, :]

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """Perform a single training step.

        Args:
            batch: Dictionary with keys ``'x'`` and ``'y'`` containing input
                   and target tensors.
            optimizer: Optimizer instance.
            loss_fn: Loss function module.
            device: Device to move tensors to (default: ``'cpu'``).

        Returns:
            Scalar loss value for this step.
        """
        self.train()
        optimizer.zero_grad()

        x = batch['x'].to(device)
        y = batch['y'].to(device)

        outputs = self(x)

        # Align prediction and target lengths
        if outputs.shape[1] != y.shape[1]:
            y = y[:, -outputs.shape[1]:, :]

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
        """Perform a single evaluation step (no gradient computation).

        Args:
            batch: Dictionary with keys ``'x'`` and ``'y'`` containing input
                   and target tensors.
            loss_fn: Loss function module.
            device: Device to move tensors to (default: ``'cpu'``).

        Returns:
            Tuple of ``(loss, metrics)`` where *metrics* is a dict with
            ``'mse'`` and ``'mae'`` keys.
        """
        self.eval()
        with torch.no_grad():
            x = batch['x'].to(device)
            y = batch['y'].to(device)

            outputs = self(x)

            if outputs.shape[1] != y.shape[1]:
                y = y[:, -outputs.shape[1]:, :]

            loss = loss_fn(outputs, y)

            mse = F.mse_loss(outputs, y).item()
            mae = F.l1_loss(outputs, y).item()

        return loss.item(), {"mse": mse, "mae": mae}
