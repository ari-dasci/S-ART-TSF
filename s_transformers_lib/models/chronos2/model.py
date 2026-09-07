"""Chronos-2 inspired forecasting model."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ...data.revin import RevIN
from ...interfaces.base_model import BaseTransformerModel
from .blocks import Chronos2EncoderBlock, Chronos2Patcher, Chronos2ResidualBlock
from .config import Chronos2Config


class Chronos2(BaseTransformerModel):
    """
    Chronos-2 inspired universal forecasting model.

    NOTE ON FIDELITY:
    This is not a strict 1:1 port of Amazon's official Chronos-2 implementation.
    It is an inspired adaptation that preserves core architectural ideas while
    conforming to this repository's unified local API and dependency footprint.

    Main ideas adapted from the official Chronos-2 architecture:
    - Patch historical context into tokens
    - Time-aware patch embedding (time + value + mask channels)
    - Temporal self-attention + group attention blocks
    - Direct multi-step quantile forecasting head

    This implementation keeps the same forecasting API used in this repository,
    returning point forecasts by default and optional quantiles for analysis.
    """

    def __init__(self, config: Dict[str, Any] | Chronos2Config):
        if isinstance(config, dict):
            config = Chronos2Config(**config)
        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.enc_in = config.enc_in
        self.c_out = config.c_out

        self.patch_size = config.input_patch_size
        self.patch_stride = config.input_patch_stride
        self.output_patch_size = config.output_patch_size
        self.use_group_attention = config.use_group_attention
        self.use_ckpt = config.use_gradient_checkpointing
        self.use_time_encoding = config.use_time_encoding

        self.quantiles = torch.tensor(config.quantiles, dtype=torch.float32)
        self.num_quantiles = len(config.quantiles)

        # Optional instance normalization
        self.use_revin = config.use_revin
        if self.use_revin:
            self.revin = RevIN(config.enc_in, affine=True, subtract_last=False)

        # Patching utilities
        self.patcher = Chronos2Patcher(self.patch_size, self.patch_stride)

        # Input embedding for [time_encoding, value_patch, patch_mask]
        self.input_patch_embedding = Chronos2ResidualBlock(
            in_dim=self.patch_size * 3,
            hidden_dim=config.d_ff,
            out_dim=config.d_model,
            dropout=config.dropout,
        )

        # Optional future covariates projection to query tokens
        self.future_cov_proj = None
        if config.n_future_covariates > 0:
            self.future_cov_proj = nn.Linear(config.n_future_covariates, config.d_model)

        # Learnable output query tokens (similar to appending forecast tokens)
        self.output_queries = nn.Parameter(
            torch.randn(1, config.max_output_patches, config.d_model) * 0.02
        )

        # Encoder stack
        self.encoder_blocks = nn.ModuleList(
            [
                Chronos2EncoderBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    use_group_attention=config.use_group_attention,
                )
                for _ in range(config.e_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)

        # Quantile head: token -> (num_quantiles * output_patch_size)
        self.quantile_head = Chronos2ResidualBlock(
            in_dim=config.d_model,
            hidden_dim=config.d_ff,
            out_dim=self.num_quantiles * self.output_patch_size,
            dropout=config.dropout,
        )

    # ------------------------------------------------------------------ #
    #  Base interface
    # ------------------------------------------------------------------ #

    def _validate_config(self) -> None:
        required = [
            "seq_len",
            "pred_len",
            "enc_in",
            "c_out",
            "d_model",
            "n_heads",
            "e_layers",
        ]
        for key in required:
            if key not in self.config:
                raise ValueError(f"Missing required config parameter: {key}")

    def _repr_params(self) -> List[Tuple[str, Any]]:
        c = self.config_obj
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("e_layers", c.e_layers),
            ("d_ff", c.d_ff),
            ("patch", f"{c.input_patch_size}/{c.input_patch_stride}"),
            ("output_patch", c.output_patch_size),
            ("group_attn", c.use_group_attention),
            ("quantiles", c.quantiles),
        ]

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def _build_patch_tokens(self, context_1d: torch.Tensor) -> tuple[torch.Tensor, int]:
        """
        Build patch tokens with time encoding and binary validity mask.

        Args:
            context_1d: (B*, L)

        Returns:
            patch_tokens: (B*, N, D_in)
            num_patches: N
        """
        patched_values = self.patcher(context_1d)
        bsz, n_patches, patch_size = patched_values.shape

        valid_mask = torch.isfinite(patched_values).to(patched_values.dtype)
        patched_values = torch.nan_to_num(patched_values, nan=0.0)

        if self.use_time_encoding:
            time_index = torch.arange(
                start=-(n_patches * patch_size),
                end=0,
                device=patched_values.device,
                dtype=patched_values.dtype,
            )
            time_index = time_index.view(n_patches, patch_size).unsqueeze(0).expand(bsz, -1, -1)
            time_index = time_index / max(float(self.config_obj.time_encoding_scale), 1.0)
        else:
            time_index = torch.zeros_like(patched_values)

        patch_tokens = torch.cat([time_index, patched_values, valid_mask], dim=-1)
        return patch_tokens, n_patches

    def _pinball_loss(self, quantile_preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            quantile_preds: (B, Q, H, C)
            target: (B, H, C)
        """
        q = self.quantiles.to(quantile_preds.device).view(1, -1, 1, 1)
        err = target.unsqueeze(1) - quantile_preds
        return torch.maximum(q * err, (q - 1.0) * err).mean()

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_enc: (B, seq_len, C)
            x_mark_enc: optional time features
            x_future_covariates: optional (B, pred_len, n_future_covariates)
            group_ids: optional grouping ids for ICL sharing, shape (B,) or (B*C,)
            return_quantiles: whether to also return quantile forecasts

        Returns:
            point forecast (B, pred_len, C)
            optionally (point, quantiles) where quantiles is (B, Q, pred_len, C)
        """
        if len(args) == 0 and "x_enc" not in kwargs:
            raise ValueError("Chronos2.forward expects x_enc as the first positional argument")

        x_enc = kwargs.pop("x_enc", args[0] if len(args) > 0 else None)
        x_mark_enc = kwargs.pop("x_mark_enc", args[1] if len(args) > 1 else None)
        x_future_covariates = kwargs.pop("x_future_covariates", None)
        group_ids = kwargs.pop("group_ids", None)
        return_quantiles = bool(kwargs.pop("return_quantiles", False))

        if x_future_covariates is None and len(args) > 2:
            x_future_covariates = args[2]
        if group_ids is None and len(args) > 3:
            group_ids = args[3]
        if len(args) > 4:
            return_quantiles = bool(args[4])

        if not torch.is_tensor(x_enc):
            raise ValueError("x_enc must be a tensor with shape (B, seq_len, C)")

        bsz, seq_len, n_vars = x_enc.shape

        if self.use_revin:
            x_enc = self.revin(x_enc, "norm")

        # Treat each variable as a separate series, as in Chronos-family patching
        x_series = x_enc.permute(0, 2, 1).reshape(bsz * n_vars, seq_len)

        patch_tokens, _ = self._build_patch_tokens(x_series)
        hidden = self.input_patch_embedding(patch_tokens)

        # If explicit future covariates are missing, optionally reuse x_mark
        # when it matches the configured future-covariate dimensionality.
        if (
            x_future_covariates is None
            and x_mark_enc is not None
            and self.config_obj.n_future_covariates > 0
            and x_mark_enc.shape[-1] == self.config_obj.n_future_covariates
        ):
            x_future_covariates = x_mark_enc[:, -self.pred_len :, :]

        # Number of output patches needed for horizon
        n_out = (self.pred_len + self.output_patch_size - 1) // self.output_patch_size
        if n_out > self.config_obj.max_output_patches:
            raise ValueError(
                f"pred_len={self.pred_len} requires {n_out} output patches, "
                f"but max_output_patches={self.config_obj.max_output_patches}"
            )

        # Append output query tokens
        q_tokens = self.output_queries[:, :n_out, :].expand(bsz * n_vars, -1, -1)

        # Optional future covariates conditioning into query tokens
        if self.future_cov_proj is not None and x_future_covariates is not None:
            cov = x_future_covariates
            if cov.shape[1] < self.pred_len:
                pad_len = self.pred_len - cov.shape[1]
                cov = torch.cat([cov, cov[:, -1:, :].expand(-1, pad_len, -1)], dim=1)
            cov = cov[:, : self.pred_len, :]
            cov = cov.reshape(bsz, n_out, self.output_patch_size, -1).mean(dim=2)
            cov = self.future_cov_proj(cov)  # (B, n_out, D)
            cov = cov.unsqueeze(1).expand(-1, n_vars, -1, -1).reshape(bsz * n_vars, n_out, -1)
            q_tokens = q_tokens + cov

        hidden = torch.cat([hidden, q_tokens], dim=1)  # (B*C, n_ctx+n_out, D)

        # Default grouping: share information among channels of the same sample
        if group_ids is None:
            sample_ids = torch.arange(bsz, device=hidden.device, dtype=torch.long)
            group_ids_expanded = sample_ids.unsqueeze(1).expand(-1, n_vars).reshape(-1)
        else:
            if group_ids.shape[0] == bsz:
                group_ids_expanded = group_ids.unsqueeze(1).expand(-1, n_vars).reshape(-1)
            elif group_ids.shape[0] == bsz * n_vars:
                group_ids_expanded = group_ids
            else:
                raise ValueError("group_ids must have shape (B,) or (B*C,)")
            group_ids_expanded = group_ids_expanded.to(hidden.device).long()

        for block in self.encoder_blocks:
            if self.use_ckpt and self.training:
                hidden = checkpoint(block, hidden, group_ids_expanded, use_reentrant=False)
            else:
                hidden = block(hidden, group_ids_expanded)

        hidden = self.final_norm(hidden)

        forecast_tokens = hidden[:, -n_out:, :]  # (B*C, n_out, D)
        q_logits = self.quantile_head(forecast_tokens)
        q_logits = q_logits.view(bsz * n_vars, n_out, self.num_quantiles, self.output_patch_size)
        q_logits = q_logits.permute(0, 2, 1, 3).reshape(bsz * n_vars, self.num_quantiles, n_out * self.output_patch_size)
        q_logits = q_logits[:, :, : self.pred_len]  # (B*C, Q, pred_len)

        # Rebuild (B, Q, pred_len, C)
        quantile_preds = q_logits.reshape(bsz, n_vars, self.num_quantiles, self.pred_len).permute(0, 2, 3, 1)

        # Point forecast from median quantile if available, else mean over quantiles
        quantile_list = list(self.config_obj.quantiles)
        if 0.5 in quantile_list:
            mid_idx = quantile_list.index(0.5)
            point = quantile_preds[:, mid_idx, :, :]
        else:
            point = quantile_preds.mean(dim=1)

        if self.use_revin:
            point = self.revin(point, "denorm")
            # Denormalize each quantile independently for output consistency
            q_denorm = []
            for q_idx in range(self.num_quantiles):
                q_denorm.append(self.revin(quantile_preds[:, q_idx, :, :], "denorm"))
            quantile_preds = torch.stack(q_denorm, dim=1)

        if return_quantiles:
            return point, quantile_preds
        return point

    # ------------------------------------------------------------------ #
    #  Train / Eval
    # ------------------------------------------------------------------ #

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        self.train()
        self.to(device)

        x = batch["x"].float().to(device)
        y = batch["y"].float().to(device)

        x_mark = batch.get("x_mark")
        if x_mark is not None:
            x_mark = x_mark.float().to(device)

        x_future_cov = batch.get("future_covariates")
        if x_future_cov is not None:
            x_future_cov = x_future_cov.float().to(device)

        group_ids = batch.get("group_ids")
        if group_ids is not None:
            group_ids = group_ids.to(device)

        optimizer.zero_grad()
        point, qpred = self.forward(
            x,
            x_mark_enc=x_mark,
            x_future_covariates=x_future_cov,
            group_ids=group_ids,
            return_quantiles=True,
        )
        loss = loss_fn(point, y)

        if self.config_obj.use_pinball_loss:
            qloss = self._pinball_loss(qpred, y)
            loss = loss + self.config_obj.pinball_weight * qloss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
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

        x = batch["x"].float().to(device)
        y = batch["y"].float().to(device)

        x_mark = batch.get("x_mark")
        if x_mark is not None:
            x_mark = x_mark.float().to(device)

        x_future_cov = batch.get("future_covariates")
        if x_future_cov is not None:
            x_future_cov = x_future_cov.float().to(device)

        group_ids = batch.get("group_ids")
        if group_ids is not None:
            group_ids = group_ids.to(device)

        with torch.no_grad():
            point = self.forward(
                x,
                x_mark_enc=x_mark,
                x_future_covariates=x_future_cov,
                group_ids=group_ids,
                return_quantiles=False,
            )
            loss = loss_fn(point, y)

        metrics = {
            "mse": nn.MSELoss()(point, y).item(),
            "mae": nn.L1Loss()(point, y).item(),
        }
        return loss.item(), metrics
