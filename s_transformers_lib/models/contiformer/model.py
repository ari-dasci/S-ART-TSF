"""
ContiFormer model implementation.

ContiFormer (Continuous-Time Transformer) extends the standard Transformer
to handle irregularly-sampled time series by replacing discrete
attention with a Neural ODE-driven continuous-time mechanism.

Architecture overview:

1. **Input projection**: linear layer ``enc_in → d_model``.
2. **Encoder**: stack of :class:`EncoderLayer` blocks, each containing
   ODE-based multi-head attention (``ODELinear`` for K/V,
   ``InterpLinear`` for Q) and a feed-forward network.  Temporal
   sinusoidal encoding is added at every layer using actual timestamps.
3. **Output projection**: linear layer ``d_model → pred_len * c_out``
   applied to the last encoder output.

The model operates on inputs of shape ``[B, seq_len, enc_in]`` and
produces forecasts of shape ``[B, pred_len, c_out]``.

Based on: https://github.com/microsoft/physiopro
          (physiopro/network/contiformer.py → class ContiFormer)
Paper: "ContiFormer: Continuous-Time Transformer for Irregular Time
        Series Modeling" — https://arxiv.org/abs/2402.10635  (NeurIPS 2023)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...interfaces.base_model import BaseTransformerModel
from .config import ContiFormerConfig
from .encoder import Encoder


class _AttrDict(dict):
    """Simple dictionary subclass that allows attribute-style access.

    Used internally to pass ODE configuration to sub-modules.
    """

    def __getattr__(self, key: str):
        """Return ``self[key]``.

        Raises:
            AttributeError: If the key is missing.
        """
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key: str, value):
        """Set ``self[key] = value``."""
        self[key] = value


class ContiFormer(BaseTransformerModel):
    """ContiFormer: Continuous-Time Transformer for Irregular Time Series.

    This implementation faithfully adapts the original ContiFormer
    architecture to the S-TransformerTS :class:`BaseTransformerModel`
    interface, using a purely native ODE solver (no ``torchdiffeq``
    dependency).

    Args:
        config: A :class:`ContiFormerConfig` instance or a plain dict
            with the model hyper-parameters.

    Example::

        from ...models.contiformer import ContiFormer, ContiFormerConfig

        cfg = ContiFormerConfig(seq_len=96, pred_len=24, enc_in=7)
        model = ContiFormer(cfg)
        x = torch.randn(2, 96, 7)
        y = model(x)  # [2, 24, 7]
    """

    # Configuration class used to build the config from a plain dict;
    # subclasses (e.g. ContiFormerFast) override it to change the defaults.
    config_class = ContiFormerConfig

    def __init__(self, config: Dict[str, Any]):
        """Initialize ContiFormer model.

        Args:
            config: Configuration dictionary or :class:`ContiFormerConfig`
                instance.
        """
        if isinstance(config, dict):
            config_obj = self.config_class(**config)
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

        # Build ODE args dict for sub-modules
        args_ode = _AttrDict(
            actfn=config_obj.actfn_ode,
            layer_type=config_obj.layer_type_ode,
            zero_init=config_obj.zero_init_ode,
            atol=config_obj.atol_ode,
            rtol=config_obj.rtol_ode,
            method=config_obj.method_ode,
            linear_type=config_obj.linear_type_ode,
            regularize=config_obj.regularize,
            approximate_method=config_obj.approximate_method,
            nlinspace=config_obj.nlinspace,
            itol=config_obj.atol_ode,  # InterpLinear uses `itol`
            gradient_checkpointing=config_obj.use_gradient_checkpointing,
            trajectory_mode=config_obj.trajectory_mode,
            steps_per_interval=config_obj.steps_per_interval,
            use_cuda_graphs=config_obj.use_cuda_graphs,
        )

        # Input projection
        self.input_proj = nn.Linear(config_obj.enc_in, config_obj.d_model)

        # Encoder
        self.encoder = Encoder(
            d_model=config_obj.d_model,
            d_inner=config_obj.d_inner,
            n_layers=config_obj.n_layers,
            n_head=config_obj.n_head,
            d_k=config_obj.d_k,
            d_v=config_obj.d_v,
            dropout=config_obj.dropout,
            args_ode=args_ode,
            add_pe=config_obj.add_pe,
            normalize_before=config_obj.normalize_before,
        )

        # Output projection: from the last time step's hidden state
        self.output_proj = nn.Linear(
            config_obj.d_model, config_obj.pred_len * config_obj.c_out,
        )

    # ------------------------------------------------------------------
    # BaseTransformerModel interface
    # ------------------------------------------------------------------

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config_obj
        return [
            ('d_model', c.d_model),
            ('d_inner', c.d_inner),
            ('n_layers', c.n_layers),
            ('n_head', c.n_head),
            ('d_k', c.d_k),
            ('d_v', c.d_v),
            ('method_ode', c.method_ode),
            ('linear_type_ode', c.linear_type_ode),
            ('approximate_method', c.approximate_method),
            ('trajectory_mode', c.trajectory_mode),
            ('dropout', c.dropout),
        ]

    def _validate_config(self) -> None:
        """Validate that required ContiFormer configuration keys are present."""
        required_keys = ['seq_len', 'pred_len', 'enc_in']
        for key in required_keys:
            if key not in self.config:
                raise ValueError(
                    f"Missing required parameter '{key}' in ContiFormer "
                    f"configuration."
                )
        d_model = self.config.get('d_model', 64)
        n_head = self.config.get('n_head', 4)
        d_k = self.config.get('d_k', d_model // n_head)
        d_v = self.config.get('d_v', d_model // n_head)
        if d_model != n_head * d_k:
            raise ValueError(
                f"d_model ({d_model}) must equal n_head * d_k "
                f"({n_head} * {d_k})."
            )
        if d_model != n_head * d_v:
            raise ValueError(
                f"d_model ({d_model}) must equal n_head * d_v "
                f"({n_head} * {d_v})."
            )

    # ------------------------------------------------------------------
    # Forward / Forecast
    # ------------------------------------------------------------------

    def forecast(
        self,
        x_enc: torch.Tensor,
        t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forecast future values.

        Args:
            x_enc: Input time series ``[B, seq_len, enc_in]``.
            t: Optional timestamps ``[B, seq_len]``.  When ``None``,
                time stamps are created as a uniform linspace on [0, 1].

        Returns:
            Predictions ``[B, pred_len, c_out]``.
        """
        B, T_len, _ = x_enc.shape

        # Default timestamps: uniform [0, 1]
        if t is None:
            t = torch.linspace(0, 1, T_len, device=x_enc.device)
            t = t.unsqueeze(0).expand(B, -1)

        # Project input to d_model
        h = self.input_proj(x_enc)  # [B, T, d_model]

        # Encode
        enc_output, _ = self.encoder(h, t)  # [B, T, d_model]

        # Use last time step for prediction
        last_hidden = enc_output[:, -1, :]  # [B, d_model]

        # Project to forecast
        out = self.output_proj(last_hidden)  # [B, pred_len * c_out]
        out = out.view(B, self.pred_len, self.c_out)

        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Forward pass for ContiFormer.

        Args:
            input_ids: Input time series ``[B, seq_len, enc_in]``.
            **kwargs: Optional ``t`` for timestamps ``[B, seq_len]``.

        Returns:
            Predictions ``[B, pred_len, c_out]``.
        """
        t = kwargs.get('t', None)
        return self.forecast(input_ids, t=t)

    # ------------------------------------------------------------------
    # Training / Evaluation steps
    # ------------------------------------------------------------------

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
        t = batch.get('t', None)
        if t is not None:
            t = t.to(device)

        predictions = self.forecast(x, t=t)

        if predictions.shape[1] != y.shape[1]:
            y = y[:, -predictions.shape[1]:, :]

        loss = loss_fn(predictions, y)
        loss.backward()
        optimizer.step()

        return loss.item()

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """Perform a single evaluation step.

        Args:
            batch: Dictionary with keys ``'x'`` and ``'y'`` containing
                input and target tensors.
            loss_fn: Loss function module.
            device: Device to move tensors to. Default: ``'cpu'``.

        Returns:
            Tuple of ``(loss, metrics)`` where *metrics* is a dict
            with ``'mse'`` and ``'mae'`` keys.
        """
        self.eval()
        with torch.no_grad():
            x = batch['x'].to(device)
            y = batch['y'].to(device)
            t = batch.get('t', None)
            if t is not None:
                t = t.to(device)

            predictions = self.forecast(x, t=t)

            if predictions.shape[1] != y.shape[1]:
                y = y[:, -predictions.shape[1]:, :]

            loss = loss_fn(predictions, y)
            mse = F.mse_loss(predictions, y).item()
            mae = F.l1_loss(predictions, y).item()

        return loss.item(), {"mse": mse, "mae": mae}
