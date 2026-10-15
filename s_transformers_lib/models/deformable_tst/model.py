"""DeformableTST main model."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import DeformableTSTConfig
from .modules import (
    LayerNormProxy,
    FlattenHead,
)
from .blocks import Stage
from ...data.revin import RevIN


class DeformableTST(BaseTransformerModel):
    """
    DeformableTST: Deformable Transformer for Time Series Forecasting.

    Hierarchical encoder with deformable attention that learns to attend
    to the most informative time positions without hard patching.

    Paper: NeurIPS 2024
    """

    def __init__(self, config) -> None:
        """Build RevIN, the stem, the deformable-attention stages and the flatten head.

        Args:
            config: A :class:`DeformableTSTConfig` or a dict of its fields.
        """
        if isinstance(config, dict):
            config = DeformableTSTConfig(**config)
        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.n_vars = config.enc_in

        # RevIN
        self.use_rev = config.revin
        if self.use_rev:
            self.revin = RevIN(
                config.enc_in,
                affine=config.revin_affine,
                subtract_last=config.revin_subtract_last,
            )

        num_stage = len(config.depths)
        self.num_stage = num_stage
        dims = config.dims
        depths = config.depths
        stem_ratio = config.stem_ratio
        down_ratio = config.down_ratio

        # ---- Stem + downsampling layers ---- #
        self.downsample_layers = nn.ModuleList()
        if stem_ratio > 1:
            stem = nn.Sequential(
                nn.Conv1d(1, dims[0] // 2, kernel_size=3, stride=2, padding=1),
                LayerNormProxy(dims[0] // 2),
                nn.GELU(),
                nn.Conv1d(dims[0] // 2, dims[0],
                          kernel_size=max(stem_ratio // 2, 1),
                          stride=max(stem_ratio // 2, 1)),
                LayerNormProxy(dims[0]),
            )
        else:
            stem = nn.Sequential(
                nn.Conv1d(1, dims[0], kernel_size=1, stride=1),
                LayerNormProxy(dims[0]),
            )
        self.downsample_layers.append(stem)

        if num_stage > 1:
            for i in range(num_stage - 1):
                ds = nn.Sequential(
                    nn.Conv1d(dims[i], dims[i + 1],
                              kernel_size=down_ratio, stride=down_ratio),
                    LayerNormProxy(dims[i + 1]),
                )
                self.downsample_layers.append(ds)

        # ---- Stages ---- #
        dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, sum(depths))]
        fmap_size = config.seq_len // stem_ratio if stem_ratio > 1 else config.seq_len

        self.stages = nn.ModuleList()
        for i in range(num_stage):
            self.stages.append(
                Stage(
                    fmap_size=fmap_size,
                    dim_embed=dims[i],
                    depths=depths[i],
                    drop_path_rate=dpr[sum(depths[:i]): sum(depths[:i + 1])],
                    layer_scale_value=config.layer_scale_value[i],
                    use_pe=config.use_pe[i],
                    use_lpu=config.use_lpu[i],
                    local_kernel_size=config.local_kernel_size[i],
                    expansion=config.expansion,
                    drop=config.dropout,
                    use_dwc_mlp=config.use_dwc_mlp[i],
                    heads=config.heads[i],
                    attn_drop=config.dropout,
                    proj_drop=config.dropout,
                    stage_spec=config.stage_spec[i],
                    window_size=config.window_size[i],
                    nat_ksize=config.nat_ksize[i],
                    ksize=config.ksize[i],
                    stride=config.stride[i],
                    n_groups=config.n_groups[i],
                    offset_range_factor=config.offset_range_factor[i],
                    no_off=config.no_off[i],
                    dwc_pe=config.dwc_pe[i],
                    fixed_pe=config.fixed_pe[i],
                    log_cpb=config.log_cpb[i],
                )
            )
            fmap_size = fmap_size // down_ratio if i < num_stage - 1 else fmap_size

        # ---- Head ---- #
        self.use_head_norm = config.use_head_norm
        if config.use_head_norm:
            self.head_norm = LayerNormProxy(dims[-1])

        # Compute flattened feature size
        L = config.seq_len
        S = 1
        for i in range(num_stage):
            S = S * stem_ratio if i == 0 else S * down_ratio
        N = L // S if L % S == 0 else L // S + 1
        nf = N * dims[-1]

        self.head = FlattenHead(
            n_vars=config.enc_in,
            nf=nf,
            target_window=config.pred_len,
            head_dropout=config.head_dropout,
        )

    # ------------------------------------------------------------------ #
    #  Repr
    # ------------------------------------------------------------------ #

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config_obj
        return [
            ("dims", c.dims),
            ("depths", c.depths),
            ("heads", c.heads),
            ("stem_ratio", c.stem_ratio),
            ("expansion", c.expansion),
            ("dropout", c.dropout),
        ]

    def _validate_config(self) -> None:
        """Check that the required config keys are present.

        Raises:
            ValueError: If a required key is missing.
        """
        required = ["seq_len", "pred_len", "enc_in", "c_out", "dims", "depths", "heads"]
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
            x_enc: ``(B, seq_len, M)``

        Returns:
            ``(B, pred_len, M)``
        """
        if self.use_rev:
            x_enc = self.revin(x_enc, "norm")

        B, L, M = x_enc.shape
        # Variate-independent: treat each channel separately
        x = x_enc.permute(0, 2, 1).reshape(B * M, L).unsqueeze(1)  # (B*M, 1, L)

        # Stem
        x = self.downsample_layers[0](x)

        # Stages + downsampling
        for i in range(self.num_stage):
            x = self.stages[i](x)
            if i < self.num_stage - 1:
                x = self.downsample_layers[i + 1](x)

        # Head norm
        if self.use_head_norm:
            x = self.head_norm(x)

        _, D, N = x.shape
        x = x.reshape(B, M, D, N)
        x = self.head(x)       # (B, M, pred_len)
        x = x.permute(0, 2, 1)  # (B, pred_len, M)

        if self.use_rev:
            x = self.revin(x, "denorm")

        return x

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
            batch: Dict with ``x`` ``(B, seq_len, C)`` and ``y`` ``(B, pred_len, C)``,
                or a tuple whose first and last items are ``x`` and ``y``.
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
