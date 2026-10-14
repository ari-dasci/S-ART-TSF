"""CATS main model."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import CATSConfig
from .modules import DummyEmbedding, Projection
from .decoder import Decoder
from ...data.revin import RevIN


class CATS(BaseTransformerModel):
    """
    CATS: Cross-Attention-only Time Series transformer.

    Eliminates self-attention entirely and uses only cross-attention
    between learnable dummy prediction queries and historical patches.

    Paper: https://arxiv.org/abs/2405.16877 (NeurIPS 2024)
    """

    def __init__(self, config) -> None:
        """Build the patch embedding, the cross-attention decoder and the projection.

        Args:
            config: A :class:`CATSConfig` or a dict of its fields.
        """
        if isinstance(config, dict):
            config = CATSConfig(**config)
        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.n_vars = config.enc_in

        # Patching parameters
        self.patch_len = config.patch_len
        self.stride = config.stride
        self.padding_patch = config.padding_patch

        # Compute patch counts
        effective_seq_len = config.seq_len
        if config.padding_patch == "end":
            effective_seq_len += config.stride
            self.padding_patch_layer = nn.ReplicationPad1d((0, config.stride))
        seq_patch_num = (effective_seq_len - config.patch_len) // config.stride + 1
        pred_patch_num = (config.pred_len + config.patch_len - 1) // config.patch_len

        # RevIN
        self.revin = RevIN(config.enc_in, affine=True, subtract_last=False)

        # Backbone
        self.backbone = DummyEmbedding(
            c_in=config.enc_in,
            seq_patch_num=seq_patch_num,
            patch_len=config.patch_len,
            pred_patch_num=pred_patch_num,
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_layers=config.n_layers,
            d_ff=config.d_ff,
            dropout=config.dropout,
            independence=config.independence,
        )

        # Decoder
        self.decoder = Decoder(
            seq_patch_num=seq_patch_num,
            d_model=config.d_model,
            n_heads=config.n_heads,
            pred_patch_num=pred_patch_num,
            d_ff=config.d_ff,
            attn_dropout=config.attn_dropout,
            dropout=config.dropout,
            qam_start=config.qam_start,
            qam_end=config.qam_end,
            res_attention=config.res_attention,
            n_layers=config.n_layers,
            store_attn=config.store_attn,
        )

        # Output projection
        self.proj = Projection(config.d_model, config.patch_len)

    # ------------------------------------------------------------------ #
    #  Repr
    # ------------------------------------------------------------------ #

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config_obj
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("n_layers", c.n_layers),
            ("d_ff", c.d_ff),
            ("patch_len", c.patch_len),
            ("stride", c.stride),
            ("qam", f"{c.qam_start}-{c.qam_end}"),
            ("dropout", c.dropout),
        ]

    def _validate_config(self) -> None:
        """Check that the required config keys are present.

        Raises:
            ValueError: If a required key is missing.
        """
        required = ["seq_len", "pred_len", "enc_in", "c_out", "d_model", "n_heads"]
        for p in required:
            if p not in self.config:
                raise ValueError(f"Missing required config parameter: {p}")

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_enc: ``(B, seq_len, C)``
            x_mark_enc: ignored (accepted for API compatibility)

        Returns:
            ``(B, pred_len, C)``
        """
        B, L, C = x_enc.shape

        # RevIN normalize
        x = self.revin(x_enc, "norm")  # (B, L, C)
        x = x.permute(0, 2, 1)  # (B, C, L)

        # z-score statistics (kept for denorm)
        mean = x.mean(2, keepdim=True)
        std = torch.sqrt(torch.var(x, dim=2, keepdim=True, unbiased=False) + 1e-5)
        x = (x - mean) / std

        # Patching
        if self.padding_patch == "end":
            x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # x: (B, C, seq_patch_num, patch_len)

        # Backbone: embed + get dummy queries
        seq_patch, pred_patch = self.backbone(x)

        # Decoder: cross-attention only
        z = self.decoder(seq_patch, pred_patch)
        # z: (B*C, pred_patch_num, d_model)

        z = z.reshape(B, C, z.shape[-2], z.shape[-1])
        # z: (B, C, pred_patch_num, d_model)

        # Project back and flatten
        z = self.proj(z)  # (B, C, pred_len_approx)

        # Truncate or pad to exact pred_len
        z = z[:, :, : self.pred_len]

        # Denormalize (internal z-score)
        z = z * std[:, :, 0:1].expand_as(z) + mean[:, :, 0:1].expand_as(z)

        z = z.permute(0, 2, 1)  # (B, pred_len, C)

        # RevIN denormalize
        z = self.revin(z, "denorm")

        return z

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
            batch: Dict with ``x`` ``(B, seq_len, C)`` and ``y`` ``(B, pred_len, C)``
                (other keys are ignored), or a tuple whose first and last items are
                ``x`` and ``y``.
            optimizer: Optimizer to step.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            The loss value. Gradients are clipped to norm 1.
        """
        self.train()
        self.to(device)

        if isinstance(batch, dict):
            x = batch["x"].float().to(device)
            y = batch["y"].float().to(device)
        else:
            x, y = batch[0].float().to(device), batch[-1].float().to(device)

        optimizer.zero_grad()
        output = self.forward(x)
        loss = loss_fn(output, y)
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
            x = batch["x"].float().to(device)
            y = batch["y"].float().to(device)
        else:
            x, y = batch[0].float().to(device), batch[-1].float().to(device)

        with torch.no_grad():
            output = self.forward(x)
            loss = loss_fn(output, y)

        metrics = {
            "mse": nn.MSELoss()(output, y).item(),
            "mae": nn.L1Loss()(output, y).item(),
        }
        return loss.item(), metrics
