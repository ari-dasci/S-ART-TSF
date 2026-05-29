"""
Crossformer model implementation.

**Crossformer** is a Transformer architecture that explicitly captures
*cross-dimension* (i.e. cross-variate) dependencies for multivariate
time series forecasting.  Its key contributions are:

1. **Dimension-Segment-Wise (DSW) Embedding** – each univariate series
   is split into non-overlapping segments and embedded independently.
2. **Two-Stage Attention (TSA) Layers** – first *Cross-Time* attention
   is applied per-dimension, then a *Cross-Dimension* stage uses a
   learned router to exchange information across variates.
3. **Hierarchical Encoder-Decoder (HED)** – the encoder progressively
   merges adjacent segments to capture multi-scale temporal patterns;
   the decoder predicts at each scale and sums all contributions.

Adaptation notes
----------------
The original implementation uses ``einops`` for tensor rearrangements.
This version replaces all ``einops`` calls with native PyTorch
``reshape`` / ``permute`` / ``expand`` operations.

Based on: https://github.com/Thinklab-SJTU/Crossformer
Paper: "Crossformer: Transformer Utilizing Cross-Dimension Dependency
        for Multivariate Time Series Forecasting" — ICLR 2023
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...interfaces.base_model import BaseTransformerModel
from .config import CrossformerConfig
from .decoder import Decoder
from .embed import DSWEmbedding
from .encoder import Encoder


class Crossformer(BaseTransformerModel):
    """
    Crossformer: Transformer Utilizing Cross-Dimension Dependency.

    Architecture overview:

    1. Pad the input to a multiple of ``seg_len``.
    2. Apply :class:`DSWEmbedding` + learnable positional embedding.
    3. Hierarchical :class:`Encoder` (multi-scale TSA blocks).
    4. :class:`Decoder` with per-scale cross-attention; predictions summed.
    5. Optionally add back input-mean baseline.

    Args:
        config: Dictionary or :class:`CrossformerConfig` with model
                hyper-parameters.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize Crossformer model.

        Args:
            config: Configuration dictionary or :class:`CrossformerConfig`.
        """
        if isinstance(config, dict):
            config_obj = CrossformerConfig(**config)
        else:
            config_obj = config
        super().__init__(config_obj.to_dict())
        self.config_obj = config_obj

        # Store key hyper-parameters
        self.data_dim = config_obj.enc_in
        self.in_len = config_obj.seq_len
        self.out_len = config_obj.pred_len
        self.seg_len = config_obj.seg_len
        self.win_size = config_obj.win_size
        self.factor = config_obj.factor
        self.d_model = config_obj.d_model
        self.d_ff = config_obj.d_ff
        self.n_heads = config_obj.n_heads
        self.e_layers = config_obj.e_layers
        self.dropout_rate = config_obj.dropout
        self.c_out = config_obj.c_out
        self.baseline = config_obj.baseline

        # Derived lengths (pad to multiple of seg_len)
        self.pad_in_len = math.ceil(self.in_len / self.seg_len) * self.seg_len
        self.pad_out_len = math.ceil(self.out_len / self.seg_len) * self.seg_len
        self.in_len_add = self.pad_in_len - self.in_len

        self.in_seg_num = self.pad_in_len // self.seg_len
        self.out_seg_num = self.pad_out_len // self.seg_len

        # --- Embedding ---
        self.enc_value_embedding = DSWEmbedding(self.seg_len, self.d_model)
        self.enc_pos_embedding = nn.Parameter(
            torch.randn(1, self.data_dim, self.in_seg_num, self.d_model)
        )
        self.pre_norm = nn.LayerNorm(self.d_model)

        # --- Encoder ---
        self.encoder = Encoder(
            e_blocks=self.e_layers,
            win_size=self.win_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            block_depth=1,
            dropout=self.dropout_rate,
            in_seg_num=self.in_seg_num,
            factor=self.factor,
        )

        # --- Decoder ---
        self.dec_pos_embedding = nn.Parameter(
            torch.randn(1, self.data_dim, self.out_seg_num, self.d_model)
        )
        self.decoder = Decoder(
            seg_len=self.seg_len,
            d_layers=self.e_layers + 1,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            dropout=self.dropout_rate,
            out_seg_num=self.out_seg_num,
            factor=self.factor,
        )

    # ------------------------------------------------------------------
    # BaseTransformerModel interface
    # ------------------------------------------------------------------

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config_obj
        return [
            ("d_model", c.d_model),
            ("d_ff", c.d_ff),
            ("n_heads", c.n_heads),
            ("e_layers", c.e_layers),
            ("seg_len", c.seg_len),
            ("win_size", c.win_size),
            ("factor", c.factor),
            ("baseline", c.baseline),
            ("dropout", c.dropout),
        ]

    def _validate_config(self) -> None:
        """Validate that required Crossformer configuration keys exist."""
        required = ["seq_len", "pred_len", "enc_in"]
        for key in required:
            if key not in self.config:
                raise ValueError(
                    f"Missing required parameter '{key}' in Crossformer "
                    f"configuration."
                )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forecast(self, x_enc: torch.Tensor) -> torch.Tensor:
        """Forecast future values.

        Args:
            x_enc: Input time series ``[B, T, D]``.

        Returns:
            Predictions ``[B, pred_len, c_out]``.
        """
        batch = x_enc.shape[0]

        if self.baseline:
            base = x_enc.mean(dim=1, keepdim=True)  # [B, 1, D]
        else:
            base = 0

        # Pad input to pad_in_len by repeating first time-step (prepend)
        if self.in_len_add > 0:
            x_pad = x_enc[:, :1, :].expand(-1, self.in_len_add, -1)
            x_enc = torch.cat([x_pad, x_enc], dim=1)

        # DSW Embedding → [B, D, in_seg_num, d_model]
        x_enc = self.enc_value_embedding(x_enc)
        x_enc = x_enc + self.enc_pos_embedding
        x_enc = self.pre_norm(x_enc)

        # Encode → list of [B, D, seg_num_i, d_model]
        enc_out = self.encoder(x_enc)

        # Decoder positional embedding → [B, D, out_seg_num, d_model]
        dec_in = self.dec_pos_embedding.expand(batch, -1, -1, -1)

        # Decode → [B, pad_out_len, D]
        predict_y = self.decoder(dec_in, enc_out)

        # Truncate to pred_len and add baseline
        return base + predict_y[:, : self.out_len, :]

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: Input tensor ``[B, seq_len, enc_in]``.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            Predictions ``[B, pred_len, c_out]``.
        """
        return self.forecast(input_ids)

    # ------------------------------------------------------------------
    # Training / evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack_batch(batch: Dict[str, torch.Tensor] | Tuple[torch.Tensor, ...] | List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract ``(x, y)`` from canonical or legacy batch formats."""
        if isinstance(batch, dict):
            if "x" in batch and "y" in batch:
                return batch["x"], batch["y"]
            if "input" in batch and "target" in batch:
                return batch["input"], batch["target"]
            raise KeyError(
                "Crossformer batch must provide ('x', 'y') or legacy ('input', 'target')."
            )

        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            return batch[0], batch[1]

        raise TypeError(
            "Crossformer batch must be a dict or tuple/list with at least 2 tensors."
        )

    def train_step(
        self,
        batch: Dict[str, torch.Tensor] | Tuple[torch.Tensor, ...] | List[torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """Perform a single training step.

        Args:
            batch: Canonical batch (``x``, ``y``), legacy batch
                (``input``, ``target``), or tuple/list ``(x, y, ...)``.
            optimizer: Optimizer instance.
            loss_fn: Loss function.
            device: Device string.

        Returns:
            Scalar loss value.
        """
        self.train()
        x, y = self._unpack_batch(batch)
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        pred = self.forward(x)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        return loss.item()

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor] | Tuple[torch.Tensor, ...] | List[torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """Perform a single evaluation step.

        Args:
            batch: Canonical batch (``x``, ``y``), legacy batch
                (``input``, ``target``), or tuple/list ``(x, y, ...)``.
            loss_fn: Loss function.
            device: Device string.

        Returns:
            Tuple of (loss_value, metrics_dict).
        """
        self.eval()
        with torch.no_grad():
            x, y = self._unpack_batch(batch)
            x = x.to(device)
            y = y.to(device)
            pred = self.forward(x)
            loss = loss_fn(pred, y)
        return loss.item(), {"predictions": pred}
