"""Pathformer: Multi-Scale Transformers with Adaptive Pathways.

Main model combining RevIN, per-channel embedding, stacked AMS layers
(Mixture-of-Experts with multi-scale routing), and a flattened projection
head.

Reference: https://github.com/decisionintelligence/pathformer
Paper:     https://arxiv.org/abs/2402.05956 (ICLR 2024)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...interfaces.base_model import BaseTransformerModel
from .config import PathformerConfig
from .embed import RevIN
from .encoder import AMS


class Pathformer(BaseTransformerModel):
    """Pathformer: Multi-Scale Transformer with Adaptive Pathways.

    Input:   ``(B, seq_len, enc_in)``
    Output:  ``(B, pred_len, c_out)``

    The model stacks *AMS* (Adaptive Multi-Scale) layers, each routing
    samples to top-K experts (TransformerLayers with different patch sizes)
    via a noisy top-k gating mechanism.  An auxiliary *balance loss*
    encourages uniform expert utilisation during training.

    Batch format: ``{'x': (B, seq_len, enc_in), 'y': (B, pred_len, c_out)}``
    """

    def __init__(self, config: PathformerConfig) -> None:
        """Build the model and validate the configuration.

        Args:
            config: A :class:`PathformerConfig`.

        Raises:
            TypeError: If ``config`` is not a :class:`PathformerConfig`.
            ValueError: If ``layer_nums`` differs from the number of patch-size
                groups, ``d_model`` is odd, ``k`` exceeds the experts of a layer,
                or a patch size does not divide ``seq_len``.
        """
        self.config = config
        self._validate_config()
        super().__init__(config)
        self._build_model()
        self._balance_loss: torch.Tensor = torch.tensor(0.0)

    # ==================================================================
    # Config
    # ==================================================================

    def _validate_config(self) -> None:
        """Check that the required config keys are present.

        Raises:
            ValueError: If a required key is missing.
        """
        if not isinstance(self.config, PathformerConfig):
            raise TypeError(
                f"config must be PathformerConfig, got {type(self.config)}"
            )
        c = self.config
        if c.layer_nums != len(c.patch_size_list):
            raise ValueError(
                f"layer_nums ({c.layer_nums}) must equal "
                f"len(patch_size_list) ({len(c.patch_size_list)})"
            )
        if c.d_model % 2 != 0:
            raise ValueError(f"d_model ({c.d_model}) must be even (n_heads=2)")
        for layer_idx, ps_tuple in enumerate(c.patch_size_list):
            if c.k > len(ps_tuple):
                raise ValueError(
                    f"k ({c.k}) > num experts ({len(ps_tuple)}) at layer {layer_idx}"
                )
            for ps in ps_tuple:
                if c.seq_len % ps != 0:
                    raise ValueError(
                        f"seq_len ({c.seq_len}) not divisible by patch_size "
                        f"{ps} in layer {layer_idx}"
                    )

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config
        return [
            ("d_model", c.d_model),
            ("d_ff", c.d_ff),
            ("layers", c.layer_nums),
            ("k", c.k),
            ("experts", [len(ps) for ps in c.patch_size_list]),
            ("revin", c.revin),
            ("dropout", c.dropout),
        ]

    # ==================================================================
    # Model construction
    # ==================================================================

    def _build_model(self) -> None:
        """Create RevIN (optional), the per-channel input projection, the stacked AMS layers and the final seq_len * d_model -> pred_len projection."""
        c = self.config

        # RevIN
        if c.revin:
            self.rev = RevIN(num_features=c.enc_in)

        # Per-channel scalar → d_model
        self.start_fc = nn.Linear(1, c.d_model)

        # Stacked AMS layers
        self.ams_layers = nn.ModuleList()
        for layer_idx in range(c.layer_nums):
            self.ams_layers.append(
                AMS(
                    seq_len=c.seq_len,
                    pred_len=c.pred_len,
                    d_model=c.d_model,
                    d_ff=c.d_ff,
                    num_nodes=c.enc_in,
                    patch_sizes=c.patch_size_list[layer_idx],
                    k=c.k,
                    noisy_gating=c.noisy_gating,
                    batch_norm=c.batch_norm,
                    dropout=c.dropout,
                    fourier_k=c.fourier_k,
                    decomp_kernels=c.decomp_kernels,
                    balance_loss_coef=c.balance_loss_coef,
                    residual_connection=c.residual_connection,
                )
            )

        # Projection: flatten temporal × d_model → pred_len
        self.projection = nn.Linear(c.seq_len * c.d_model, c.pred_len)

    # ==================================================================
    # Forward
    # ==================================================================

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """
        Args:
            input_ids: (B, seq_len, enc_in)
        Returns:
            predictions: (B, pred_len, c_out)
        """
        x = input_ids  # (B, T, N)

        # --- RevIN normalisation ---
        if self.config.revin:
            x = self.rev(x, mode="norm")

        # --- Scalar → d_model per timestep per channel ---
        x = self.start_fc(x.unsqueeze(-1))  # (B, T, N, d_model)

        # --- AMS layers ---
        total_balance_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        for ams in self.ams_layers:
            x, bloss = ams(x, training=self.training)
            total_balance_loss = total_balance_loss + bloss

        self._balance_loss = total_balance_loss

        # --- Projection ---
        # (B, T, N, D) → (B, N, T, D) → (B, N, T*D)
        B, T, N, D = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, N, T * D)
        x = self.projection(x)  # (B, N, pred_len)
        x = x.transpose(2, 1)   # (B, pred_len, N)

        # --- RevIN denorm ---
        if self.config.revin:
            x = self.rev(x, mode="denorm")

        return x

    # ==================================================================
    # Training / evaluation
    # ==================================================================

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """Single training step (includes MoE balance loss)."""
        self.train()
        x = batch["x"].float().to(device)
        y = batch["y"].float().to(device)

        optimizer.zero_grad()
        pred = self.forward(x)
        loss = loss_fn(pred, y) + self._balance_loss
        loss.backward()
        optimizer.step()
        return loss.item()

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """Single evaluation step."""
        self.eval()
        with torch.no_grad():
            x = batch["x"].float().to(device)
            y = batch["y"].float().to(device)
            pred = self.forward(x)
            loss = loss_fn(pred, y)
        return loss.item(), {"predictions": pred}
