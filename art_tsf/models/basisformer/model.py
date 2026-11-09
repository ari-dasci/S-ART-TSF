"""BasisFormer main model."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm

from ...interfaces.base_model import BaseTransformerModel
from .config import BasisFormerConfig
from .blocks import Coefnet, MLPBottleneck


class BasisFormer(BaseTransformerModel):
    """
    BasisFormer: Attention-based Time Series Forecasting with Learnable
    and Interpretable Basis.

    The model learns a set of basis functions and uses bidirectional
    cross-attention to represent each series as a weighted combination of
    those bases for forecasting.

    Paper: https://openreview.net/forum?id=xx3qRKvG0T (NeurIPS 2023)
    """

    def __init__(self, config) -> None:
        """Build the basis generator, the coefficient network and the projections.

        Args:
            config: A :class:`BasisFormerConfig` or a dict of its fields.
        """
        if isinstance(config, dict):
            config = BasisFormerConfig(**config)
        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.d_model = config.d_model
        self.k = config.n_heads
        self.N = config.basis_nums
        self.tau = config.tau
        self.is_ms = config.is_ms
        self.epsilon = 1e-5

        bottle = config.bottle
        seq_len = config.seq_len
        pred_len = config.pred_len

        # Coefficient network
        self.coefnet = Coefnet(
            block_nums=config.block_nums,
            d_model=config.d_model,
            n_heads=config.n_heads,
            d_ff=config.d_ff,
            dropout=config.dropout,
        )

        # Channel MLPs (reshape heads)
        head_seq = self.k * (seq_len // self.k) if seq_len // self.k > 0 else seq_len
        head_pred = self.k * (pred_len // self.k) if pred_len // self.k > 0 else pred_len
        bottle_seq = max(seq_len // bottle, 1)
        bottle_pred = max(pred_len // bottle, 1)

        self.MLP_x = MLPBottleneck(seq_len, head_seq, bottle_seq)
        self.MLP_y = MLPBottleneck(pred_len, head_pred, bottle_pred)
        self.MLP_sx = MLPBottleneck(head_seq, seq_len, bottle_seq)
        self.MLP_sy = MLPBottleneck(head_pred, pred_len, bottle_pred)

        # Projections
        self.project1 = weight_norm(nn.Linear(seq_len, config.d_model))
        self.project2 = weight_norm(nn.Linear(seq_len, config.d_model))
        self.project3 = weight_norm(nn.Linear(pred_len, config.d_model))
        self.project4 = weight_norm(nn.Linear(pred_len, config.d_model))

        # Basis mapping MLP
        self.map_MLP = MLPBottleneck(
            1,
            self.N * (seq_len + pred_len),
            config.map_bottleneck,
            bias=True,
        )

        # Smoothness penalty matrix (registered as buffer for device tracking)
        arr = torch.zeros(seq_len + pred_len - 2, seq_len + pred_len)
        for i in range(seq_len + pred_len - 2):
            arr[i, i] = -1
            arr[i, i + 1] = 2
            arr[i, i + 2] = -1
        self.register_buffer("smooth_arr", arr)

        # Optional multivariate projections
        if self.is_ms:
            self.MLP_MS = weight_norm(nn.Linear(config.enc_in, 1))
            self.mean_MS = weight_norm(nn.Linear(config.enc_in, 1))
            self.std_MS = weight_norm(nn.Linear(config.enc_in, 1))

    # ------------------------------------------------------------------ #
    #  Repr
    # ------------------------------------------------------------------ #

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config_obj
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("basis_nums", c.basis_nums),
            ("block_nums", c.block_nums),
            ("bottle", c.bottle),
            ("tau", c.tau),
            ("dropout", c.dropout),
        ]

    def _validate_config(self) -> None:
        """Check that the required config keys are present.

        Raises:
            ValueError: If a required key is missing.
        """
        required = ["seq_len", "pred_len", "enc_in", "c_out", "d_model", "n_heads", "basis_nums"]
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
        y_enc: Optional[torch.Tensor] = None,
        is_training: bool = False,
    ) -> Any:
        """
        Args:
            x_enc:      ``(B, seq_len, C)``
            x_mark_enc: ``(B, seq_len, T)`` — time features (column 0 used as
                        marker).  If ``None``, a default ``arange`` marker is
                        used.
            y_enc:      ``(B, pred_len, C)`` — ground-truth target (only
                        needed during training for the contrastive loss).
            is_training: whether to compute auxiliary losses.

        Returns:
            If ``is_training``:
                ``(output, l_entropy, l_smooth)``
            Else:
                ``output``  — ``(B, pred_len, C)``
        """
        B, L, C = x_enc.shape

        # z-score normalization
        mean_x = x_enc.mean(dim=1, keepdim=True)
        std_x = x_enc.std(dim=1, keepdim=True)
        feature = (x_enc - mean_x) / (std_x + self.epsilon)
        feature = self.project1(feature.permute(0, 2, 1))  # (B, C, d)

        # Generate basis functions from marker
        if x_mark_enc is not None:
            mark_scalar = x_mark_enc[:, 0, 0].unsqueeze(1)  # (B, 1)
        else:
            mark_scalar = torch.zeros(B, 1, device=x_enc.device, dtype=x_enc.dtype)

        m = self.map_MLP(mark_scalar).reshape(B, self.seq_len + self.pred_len, self.N)
        m = m / (torch.sqrt(torch.sum(m ** 2, dim=1, keepdim=True)) + self.epsilon)

        raw_m1 = m[:, : self.seq_len].permute(0, 2, 1)   # (B, N, L)
        raw_m2 = m[:, self.seq_len :].permute(0, 2, 1)    # (B, N, L')
        m1 = self.project2(raw_m1)                          # (B, N, d)

        # Encoder coefficient network
        score, attn_x1, attn_x2 = self.coefnet(m1, feature)  # (B, H, C, N)

        if self.is_ms:
            score = self.MLP_MS(score.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)

        # Reconstruct forecast
        base = self.MLP_y(raw_m2).reshape(B, self.N, self.k, -1).permute(0, 2, 1, 3)
        out = torch.matmul(score, base).permute(0, 2, 1, 3).reshape(B, score.shape[2], -1)
        out = self.MLP_sy(out).reshape(B, score.shape[2], -1).permute(0, 2, 1)

        # Denormalization
        if self.is_ms:
            std_x = self.std_MS(std_x)
            mean_x = self.mean_MS(mean_x)
        output = out * (std_x + self.epsilon) + mean_x

        if is_training and y_enc is not None:
            # Smoothness loss
            l_smooth = torch.einsum("xl,bln->xbn", self.smooth_arr, m)
            l_smooth = torch.abs(l_smooth).mean()

            # Contrastive loss on decoder side
            mean_y = y_enc.mean(dim=1, keepdim=True)
            std_y = y_enc.std(dim=1, keepdim=True)
            feature_y = (y_enc - mean_y) / (std_y + self.epsilon)
            feature_y = self.project3(feature_y.permute(0, 2, 1))
            m2 = self.project4(raw_m2)
            score_y, _, _ = self.coefnet(m2, feature_y)

            logit_q = score.permute(0, 2, 3, 1)   # (B, C, N, k)
            logit_k = score_y.permute(0, 2, 3, 1)

            l_neg = torch.bmm(
                logit_q.reshape(-1, self.N, self.k),
                logit_k.reshape(-1, self.N, self.k).permute(0, 2, 1),
            ).reshape(-1, self.N)

            labels = (
                torch.arange(0, self.N, dtype=torch.long, device=x_enc.device)
                .unsqueeze(0)
                .repeat(B * score.shape[2], 1)
                .reshape(-1)
            )

            l_entropy = nn.CrossEntropyLoss()(l_neg / self.tau, labels)

            return output, l_entropy, l_smooth

        return output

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
                and optionally ``x_mark``, or a tuple whose first and last items are
                ``x`` and ``y``.
            optimizer: Optimizer to step.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        The loss adds BasisFormer's entropy and smoothness terms.

        Returns:
            The loss value. Gradients are clipped to norm 1.
        """
        self.train()
        self.to(device)

        if isinstance(batch, dict):
            x = batch["x"].float().to(device)
            x_mark = batch.get("x_mark")
            if x_mark is not None:
                x_mark = x_mark.float().to(device)
            y = batch["y"].float().to(device)
        else:
            x, y = batch[0].float().to(device), batch[-1].float().to(device)
            x_mark = batch[1].float().to(device) if len(batch) > 2 else None

        optimizer.zero_grad()
        output, l_entropy, l_smooth = self.forward(x, x_mark, y_enc=y, is_training=True)
        loss = loss_fn(output, y) + l_entropy + l_smooth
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
            x_mark = batch.get("x_mark")
            if x_mark is not None:
                x_mark = x_mark.float().to(device)
            y = batch["y"].float().to(device)
        else:
            x, y = batch[0].float().to(device), batch[-1].float().to(device)
            x_mark = batch[1].float().to(device) if len(batch) > 2 else None

        with torch.no_grad():
            output = self.forward(x, x_mark)
            loss = loss_fn(output, y)

        metrics = {
            "mse": nn.MSELoss()(output, y).item(),
            "mae": nn.L1Loss()(output, y).item(),
        }
        return loss.item(), metrics
