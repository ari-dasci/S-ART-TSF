"""
CARD model implementation.

CARD (Channel Aligned Robust Blend Transformer) is a patch-based
Transformer for multivariate time series forecasting that combines:

1. **Instance normalisation**: per-channel mean/std normalisation with
   denormalisation at the output.
2. **Patch tokenisation**: overlapping or non-overlapping patches are
   extracted with ``unfold`` and linearly projected to ``d_model``.
3. **Statistic / CLS token**: an extra token is prepended — either a
   learned projection of per-channel mean and standard deviation
   (``use_statistic=True``) or a trainable CLS token.
4. **Dual-path encoder blocks**: each ``CARDBlock`` applies
   channel-aligned attention, token-wise attention (both with EMA
   smoothing and dynamic projection), an MLP and BatchNorm.
5. **Output projection**: all token embeddings are flattened and
   linearly projected to the prediction length.

Adaptation notes
----------------
The original CARD (https://github.com/wxie9/CARD) supports long-term
and short-term forecasting, imputation, anomaly detection and
classification.  This implementation focuses exclusively on the
forecasting task and removes the task branching logic.

Based on: https://github.com/wxie9/CARD
Paper: "CARD: Channel Aligned Robust Blend Transformer for Time Series Forecasting"
       https://arxiv.org/abs/2305.12095
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Tuple

from src.interfaces.base_model import BaseTransformerModel
from src.models.card.config import CARDConfig
from src.models.card.encoder import CARDBlock


class CARD(BaseTransformerModel):
    """
    CARD: Channel Aligned Robust Blend Transformer.

    This implementation faithfully adapts the original CARDformer
    architecture to the S-TransformerTS ``BaseTransformerModel`` interface.

    Architecture overview:

    - **Instance normalisation**: per-channel zero-mean, unit-variance.
    - **Patching** via ``Tensor.unfold``.
    - **Linear projection** + positional embedding.
    - **Statistic token** (or CLS token).
    - **CARDBlock × e_layers**.
    - **Output projection**: flatten → Linear → denormalise.

    Args:
        config: Dictionary or ``CARDConfig`` with model hyper-parameters.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize CARD model.

        Args:
            config: Configuration dictionary or :class:`CARDConfig`
                    instance with keys ``seq_len``, ``pred_len``,
                    ``enc_in``, ``d_model``, etc.
        """
        # Convert dict → CARDConfig if needed
        if isinstance(config, dict):
            config_obj = CARDConfig(**config)
        else:
            config_obj = config
        super().__init__(config_obj.to_dict())
        self.config_obj = config_obj

        # Store key hyper-parameters
        self.seq_len = config_obj.seq_len
        self.pred_len = config_obj.pred_len
        self.enc_in = config_obj.enc_in
        self.c_out = config_obj.c_out
        self.d_model = config_obj.d_model
        self.n_heads = config_obj.n_heads
        self.e_layers = config_obj.e_layers
        self.patch_len = config_obj.patch_len
        self.stride = config_obj.stride
        self.use_statistic = config_obj.use_statistic

        # Derived quantities
        self.patch_num = int(
            (self.seq_len - self.patch_len) / self.stride + 1
        )
        self.total_token_number = self.patch_num + 1  # +1 for CLS / stat

        # --- Embedding ---
        self.W_pos_embed = nn.Parameter(
            torch.randn(self.patch_num, self.d_model) * 1e-2
        )
        self.W_input_projection = nn.Linear(self.patch_len, self.d_model)
        self.input_dropout = nn.Dropout(config_obj.dropout)

        # Statistic token or CLS token
        self.W_statistic = nn.Linear(2, self.d_model)
        self.cls = nn.Parameter(
            torch.randn(1, self.d_model) * 1e-2
        )

        # --- Encoder blocks ---
        self.blocks = nn.ModuleList([
            CARDBlock(
                d_model=self.d_model,
                d_ff=config_obj.d_ff,
                n_heads=self.n_heads,
                enc_in=self.enc_in,
                total_token_number=self.total_token_number,
                dp_rank=config_obj.dp_rank,
                merge_size=config_obj.merge_size,
                alpha=config_obj.alpha,
                dropout=config_obj.dropout,
                momentum=config_obj.momentum,
            )
            for _ in range(self.e_layers)
        ])

        # --- Output projection ---
        self.W_out = nn.Linear(
            self.total_token_number * self.d_model, self.pred_len
        )

    # ------------------------------------------------------------------
    # BaseTransformerModel interface
    # ------------------------------------------------------------------

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config_obj
        return [
            ('d_model', c.d_model),
            ('d_ff', c.d_ff),
            ('n_heads', c.n_heads),
            ('e_layers', c.e_layers),
            ('patch_len', c.patch_len),
            ('stride', c.stride),
            ('dp_rank', c.dp_rank),
            ('merge_size', c.merge_size),
            ('alpha', c.alpha),
            ('use_statistic', c.use_statistic),
            ('dropout', c.dropout),
        ]

    def _validate_config(self) -> None:
        """Validate that required CARD configuration keys are present."""
        required_keys = ['seq_len', 'pred_len', 'enc_in']
        for key in required_keys:
            if key not in self.config:
                raise ValueError(
                    f"Missing required parameter '{key}' in CARD "
                    f"configuration."
                )

    def forecast(self, x_enc: torch.Tensor) -> torch.Tensor:
        """
        Forecast future values.

        Args:
            x_enc: Input time series of shape ``[B, T, N]``.

        Returns:
            Predictions of shape ``[B, pred_len, c_out]``.
        """
        # Permute to channels-first: [B, N, T]
        z = x_enc.permute(0, 2, 1)
        b, c, s = z.shape

        # --- Instance normalisation ---
        z_mean = z.mean(dim=-1, keepdim=True)
        z_std = z.std(dim=-1, keepdim=True)
        z = (z - z_mean) / (z_std + 1e-4)

        # --- Patching ---
        # [B, N, patch_num, patch_len]
        zcube = z.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        # --- Embed patches ---
        # [B, N, patch_num, d_model]
        z_embed = (
            self.input_dropout(self.W_input_projection(zcube))
            + self.W_pos_embed
        )

        # --- Prepend statistic or CLS token ---
        if self.use_statistic:
            z_stat = torch.cat((z_mean, z_std), dim=-1)  # [B, N, 2]
            # Normalise across channels if more than 1
            if z_stat.shape[-2] > 1:
                z_stat = (
                    z_stat
                    - z_stat.mean(dim=-2, keepdim=True)
                ) / (z_stat.std(dim=-2, keepdim=True) + 1e-4)
            z_stat = self.W_statistic(z_stat)  # [B, N, d_model]
            z_embed = torch.cat(
                (z_stat.unsqueeze(-2), z_embed), dim=-2
            )  # [B, N, patch_num+1, d_model]
        else:
            cls_token = self.cls.repeat(b, c, 1, 1)  # [B, N, 1, d_model]
            z_embed = torch.cat(
                (cls_token, z_embed), dim=-2
            )  # [B, N, patch_num+1, d_model]

        # --- Encoder blocks ---
        outputs = z_embed
        for block in self.blocks:
            outputs = block(outputs)

        # --- Output projection ---
        # Flatten tokens: [B, N, total_token_number * d_model]
        z_out = self.W_out(outputs.reshape(b, c, -1))  # [B, N, pred_len]

        # --- Denormalise ---
        z_out = z_out * (z_std + 1e-4) + z_mean

        # Select output channels and permute back: [B, pred_len, c_out]
        z_out = z_out[:, :self.c_out, :].permute(0, 2, 1)

        return z_out

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass for CARD.

        Args:
            input_ids: Input time series of shape
                       ``[Batch, Seq_len, Channels]``.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            Predictions of shape ``[Batch, Pred_len, c_out]``.
        """
        return self.forecast(input_ids)

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """Perform a single training step.

        Args:
            batch: Dictionary with keys ``'x'`` and ``'y'`` containing
                   input and target tensors.
            optimizer: Optimizer instance.
            loss_fn: Loss function module.
            device: Device to move tensors to. Default: ``'cpu'``.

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
            batch: Dictionary with keys ``'x'`` and ``'y'`` containing
                   input and target tensors.
            loss_fn: Loss function module.
            device: Device to move tensors to. Default: ``'cpu'``.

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
