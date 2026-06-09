"""Lag-Llama style forecasting model."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ...interfaces.base_model import BaseTransformerModel
from .attention import RMSNorm
from .blocks import LagLlamaBlock
from .config import LagLlamaConfig


class LagLlama(BaseTransformerModel):
    """
    Lag-Llama inspired decoder-only forecasting model.

    NOTE ON FIDELITY:
    This is an inspired adaptation, not a strict 1:1 port of the official
    implementation. It preserves key ideas from the paper/repo:
    - lagged target covariates as decoder inputs,
    - causal decoder-only Transformer with RMSNorm and RoPE-ready attention,
    - probabilistic forecasting via quantile outputs.

    It is adapted to this repository's unified forecasting API.
    """

    def __init__(self, config: Dict[str, Any] | LagLlamaConfig):
        if isinstance(config, dict):
            config = LagLlamaConfig(**config)
        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.enc_in = config.enc_in
        self.c_out = config.c_out

        self.lags_seq = list(config.lags_seq)
        self.max_lag = max(self.lags_seq)
        self.num_quantiles = len(config.quantiles)
        self.quantiles = torch.tensor(config.quantiles, dtype=torch.float32)
        self.use_ckpt = config.use_gradient_checkpointing

        self.d_model = config.n_head * config.n_embd_per_head
        input_dim = len(self.lags_seq) + 2  # lag features + static [loc, scale]

        self.input_proj = nn.Linear(input_dim, self.d_model)
        self.blocks = nn.ModuleList(
            [
                LagLlamaBlock(
                    d_model=self.d_model,
                    n_head=config.n_head,
                    dropout=config.dropout,
                    multiple_of=config.d_ff_multiple_of,
                    use_rope=config.use_rope,
                    rope_theta=config.rope_theta,
                )
                for _ in range(config.n_layer)
            ]
        )
        self.final_norm = RMSNorm(self.d_model)
        self.quantile_head = nn.Linear(self.d_model, self.num_quantiles)

    # ------------------------------------------------------------------ #
    # Base interface
    # ------------------------------------------------------------------ #

    def _validate_config(self) -> None:
        required = ["seq_len", "pred_len", "enc_in", "c_out", "n_layer", "n_head", "n_embd_per_head"]
        for key in required:
            if key not in self.config:
                raise ValueError(f"Missing required config parameter: {key}")

    def _repr_params(self) -> List[Tuple[str, Any]]:
        c = self.config_obj
        return [
            ("layers", c.n_layer),
            ("heads", c.n_head),
            ("head_dim", c.n_embd_per_head),
            ("lags", c.lags_seq),
            ("scaling", c.scaling),
            ("quantiles", c.quantiles),
        ]

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _compute_loc_scale(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # context: (B*, L)
        if self.config_obj.scaling == "none":
            loc = torch.zeros(context.shape[0], 1, device=context.device, dtype=context.dtype)
            scale = torch.ones_like(loc)
            return loc, scale

        loc = context.mean(dim=1, keepdim=True)
        centered = context - loc

        if self.config_obj.scaling == "mean":
            scale = centered.abs().mean(dim=1, keepdim=True)
        else:
            scale = centered.pow(2).mean(dim=1, keepdim=True).sqrt()

        scale = torch.clamp(scale, min=1e-5)
        return loc, scale

    def _make_lag_features(self, series: torch.Tensor) -> torch.Tensor:
        # series: (B*, T)
        bsz, t = series.shape
        feats = []
        for lag in self.lags_seq:
            if lag >= t:
                lag_feat = torch.zeros(bsz, t, device=series.device, dtype=series.dtype)
            else:
                lag_feat = torch.cat(
                    [
                        torch.zeros(bsz, lag, device=series.device, dtype=series.dtype),
                        series[:, : t - lag],
                    ],
                    dim=1,
                )
            feats.append(lag_feat)
        return torch.stack(feats, dim=-1)

    def _decode(self, seq: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        # seq: (B*, T), returns quantiles for each token (B*, T, Q)
        lag_feats = self._make_lag_features(seq)

        static = torch.cat([loc.abs().log1p(), scale.log()], dim=-1)
        static = static.unsqueeze(1).expand(-1, seq.shape[1], -1)

        tokens = torch.cat([lag_feats, static], dim=-1)
        hidden = self.input_proj(tokens)

        for block in self.blocks:
            if self.use_ckpt and self.training:
                hidden = checkpoint(block, hidden, use_reentrant=False)
            else:
                hidden = block(hidden)

        hidden = self.final_norm(hidden)
        return self.quantile_head(hidden)

    def _autoregressive_predict(
        self,
        context_norm: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        # Returns normalized quantile predictions: (B*, Q, pred_len)
        quantile_preds = []
        generated = context_norm

        quantile_list = list(self.config_obj.quantiles)
        mid_idx = quantile_list.index(0.5) if 0.5 in quantile_list else None

        for _ in range(self.pred_len):
            q_all = self._decode(generated, loc, scale)
            step_q = q_all[:, -1, :]  # (B*, Q)
            quantile_preds.append(step_q)

            if mid_idx is not None:
                step_point = step_q[:, mid_idx]
            else:
                step_point = step_q.mean(dim=-1)
            generated = torch.cat([generated, step_point.unsqueeze(1)], dim=1)

        q = torch.stack(quantile_preds, dim=-1)  # (B*, Q, pred_len)
        return q

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_enc: (B, seq_len, C)
            return_quantiles: if True returns (point, quantiles)

        Returns:
            point forecast (B, pred_len, C)
            optional quantiles (B, Q, pred_len, C)
        """
        if len(args) == 0 and "x_enc" not in kwargs:
            raise ValueError("LagLlama.forward expects x_enc as the first positional argument")

        x_enc = kwargs.pop("x_enc", args[0] if len(args) > 0 else None)
        return_quantiles = bool(kwargs.pop("return_quantiles", False))

        if len(args) > 1:
            maybe_flag = args[-1]
            if isinstance(maybe_flag, bool):
                return_quantiles = maybe_flag

        if not torch.is_tensor(x_enc):
            raise ValueError("x_enc must be a tensor with shape (B, seq_len, C)")

        bsz, seq_len, n_vars = x_enc.shape
        if seq_len != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {seq_len}")

        series = x_enc.permute(0, 2, 1).reshape(bsz * n_vars, seq_len)
        loc, scale = self._compute_loc_scale(series)
        context_norm = (series - loc) / scale

        q_norm = self._autoregressive_predict(context_norm, loc, scale)  # (B*C, Q, pred_len)

        q = q_norm * scale.unsqueeze(1) + loc.unsqueeze(1)
        q = q.reshape(bsz, n_vars, self.num_quantiles, self.pred_len).permute(0, 2, 3, 1)

        quantile_list = list(self.config_obj.quantiles)
        if 0.5 in quantile_list:
            point = q[:, quantile_list.index(0.5), :, :]
        else:
            point = q.mean(dim=1)

        if return_quantiles:
            return point, q
        return point

    # ------------------------------------------------------------------ #
    # Train / Eval
    # ------------------------------------------------------------------ #

    def _pinball_loss(self, quantile_preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        q = self.quantiles.to(quantile_preds.device).view(1, -1, 1, 1)
        err = target.unsqueeze(1) - quantile_preds
        return torch.maximum(q * err, (q - 1.0) * err).mean()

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

        optimizer.zero_grad()
        point, quantiles = self.forward(x, return_quantiles=True)
        loss = loss_fn(point, y)

        if self.config_obj.use_pinball_loss:
            loss = loss + self.config_obj.pinball_weight * self._pinball_loss(quantiles, y)

        loss.backward()
        optimizer.step()

        return float(loss.item())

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

        with torch.no_grad():
            point = self.forward(x)
            loss = loss_fn(point, y)

        metrics = {
            "mse": loss.item(),
            "mae": torch.mean(torch.abs(point - y)).item(),
        }
        return float(loss.item()), metrics
