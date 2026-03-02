"""
AirFormer model implementation.

AirFormer is a spatio-temporal Transformer for time series forecasting
that combines:

1. **Causal Temporal MSA (CT-MSA)**: windowed causal self-attention
   along the time axis.
2. **Spatial MSA (S-MSA)**: cross-channel self-attention enabling
   inter-variate information exchange.
3. **Stochastic latent variables**: optional top-down generative model
   for probabilistic forecasting.

The deterministic encoder stacks multiple ``AirFormerBlock`` layers,
each containing an optional spatial sub-layer, a temporal sub-layer,
and batch normalisation.  After encoding, the hidden states are
projected to the forecast horizon through a two-layer MLP.

Adaptation notes
----------------
The original AirFormer (https://github.com/yoshall/AirFormer) is designed
for air-quality prediction with dartboard spatial partitioning, weather
embeddings, and graph adjacency matrices.  This implementation removes
domain-specific components and replaces them with general-purpose
counterparts so the model can be applied to any multivariate time series.

Based on: https://github.com/yoshall/AirFormer
Paper: "AirFormer: Predicting Nationwide Air Quality in China with Transformers"
       https://arxiv.org/abs/2211.15979
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Tuple

from src.interfaces.base_model import BaseTransformerModel
from src.models.airformer.config import AirFormerConfig
from src.models.airformer.embed import TokenEmbedding
from src.models.airformer.encoder import AirFormerBlock, StochasticModel


class AirFormer(BaseTransformerModel):
    """
    AirFormer: Spatio-Temporal Transformer for Time Series Forecasting.

    This implementation faithfully adapts the original AirFormer
    architecture to the S-TransformerTS ``BaseTransformerModel`` interface.

    Architecture overview:

    - ``TokenEmbedding``: Conv2d projection + positional embedding →
      ``[B, d_model, N, T]``.
    - ``AirFormerBlock × e_layers``: each block = (optional DS-MSA) +
      CT-MSA + BatchNorm2d.
    - (Optional) ``StochasticModel``: top-down latent variable layers.
    - Output MLP: ``Conv2d → ReLU → Conv2d`` projecting
      ``[B, d_model, N, T] → [B, pred_len, N]``.

    Args:
        config: Dictionary or ``AirFormerConfig`` with model hyper-parameters.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize AirFormer model.

        Args:
            config: Configuration dictionary or :class:`AirFormerConfig`
                    instance with keys ``seq_len``, ``pred_len``, ``enc_in``,
                    ``d_model``, ``n_heads``, ``e_layers``, etc.
        """
        # Convert dict → AirFormerConfig if needed
        if isinstance(config, dict):
            config_obj = AirFormerConfig(**config)
        else:
            config_obj = config
        super().__init__(config_obj.to_dict())
        self.config_obj = config_obj

        # Store key hyper-parameters for convenience
        self.seq_len = config_obj.seq_len
        self.pred_len = config_obj.pred_len
        self.enc_in = config_obj.enc_in
        self.c_out = config_obj.c_out
        self.d_model = config_obj.d_model
        self.n_heads = config_obj.n_heads
        self.e_layers = config_obj.e_layers
        self.dropout_rate = config_obj.dropout
        self.spatial_flag = config_obj.spatial_flag
        self.stochastic_flag = config_obj.stochastic_flag

        # --- Token embedding ---
        self.embedding = TokenEmbedding(
            enc_in=self.enc_in,
            d_model=self.d_model,
            seq_len=self.seq_len,
        )

        # --- Encoder blocks ---
        self.blocks = nn.ModuleList([
            AirFormerBlock(
                d_model=self.d_model,
                n_heads=self.n_heads,
                mlp_expansion=config_obj.mlp_expansion,
                dropout=self.dropout_rate,
                spatial_flag=self.spatial_flag,
                window_size=config_obj.window_size,
            )
            for _ in range(self.e_layers)
        ])

        # --- Stochastic model (optional) ---
        if self.stochastic_flag:
            self.stochastic_model = StochasticModel(
                d_model=self.d_model,
                num_layers=self.e_layers,
            )

        # --- Output projection ---
        # end_conv projects [B, d_model, N, T] → [B, pred_len * c_out, N, 1]
        end_channels = config_obj.end_channels
        self.end_conv_1 = nn.Conv2d(
            in_channels=self.d_model,
            out_channels=end_channels,
            kernel_size=(1, 1),
            bias=True,
        )
        self.end_conv_2 = nn.Conv2d(
            in_channels=end_channels,
            out_channels=self.pred_len,
            kernel_size=(1, 1),
            bias=True,
        )

    # ------------------------------------------------------------------
    # BaseTransformerModel interface
    # ------------------------------------------------------------------

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config_obj
        return [
            ('d_model', c.d_model),
            ('n_heads', c.n_heads),
            ('e_layers', c.e_layers),
            ('d_ff', c.d_ff),
            ('spatial', c.spatial_flag),
            ('stochastic', c.stochastic_flag),
            ('window_size', c.window_size),
            ('end_channels', c.end_channels),
            ('dropout', c.dropout),
        ]

    def _validate_config(self) -> None:
        """Validate that required AirFormer configuration keys are present."""
        required_keys = ['seq_len', 'pred_len', 'enc_in']
        for key in required_keys:
            if key not in self.config:
                raise ValueError(
                    f"Missing required parameter '{key}' in AirFormer "
                    f"configuration."
                )

    def forecast(
        self,
        x_enc: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forecast future values.

        Args:
            x_enc: Input time series of shape ``[B, T, N]``.

        Returns:
            Tuple of ``(predictions, kl_loss)`` where *predictions* has
            shape ``[B, pred_len, c_out]`` and *kl_loss* is a scalar tensor
            (zero when ``stochastic_flag`` is ``False``).
        """
        B, T, N = x_enc.shape

        # Embedding: [B, T, N] → [B, d_model, N, T]
        x = self.embedding(x_enc)

        # Encoder blocks — collect deterministic states for stochastic model
        det_states: list = []
        for block in self.blocks:
            x = block(x)
            det_states.append(x)

        # Stochastic model (optional)
        kl_loss = torch.tensor(0.0, device=x.device)
        if self.stochastic_flag:
            z, kl_loss = self.stochastic_model(det_states)
            x = x + z

        # Output projection: [B, d_model, N, T] → [B, pred_len, N, 1]
        x = F.relu(self.end_conv_1(x))         # [B, end_channels, N, T]
        x = self.end_conv_2(x)                  # [B, pred_len, N, T]

        # Average pool over the temporal dimension and squeeze
        x = x.mean(dim=-1)                      # [B, pred_len, N]

        # Select output channels
        x = x[:, :, :self.c_out]                # [B, pred_len, c_out]

        return x, kl_loss

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass for AirFormer.

        Args:
            input_ids: Input time series of shape ``[Batch, Seq_len, Channels]``.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            Predictions of shape ``[Batch, Pred_len, c_out]``.
        """
        dec_out, _ = self.forecast(input_ids)
        return dec_out[:, -self.pred_len:, :]

    def forward_with_kl(
        self, input_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning both predictions and KL loss.

        This is useful during training when the stochastic latent
        variable model is enabled and the KL divergence should be
        included in the loss.

        Args:
            input_ids: Input time series of shape ``[B, T, N]``.

        Returns:
            Tuple of ``(predictions, kl_loss)``.
        """
        return self.forecast(input_ids)

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
        kl_weight: float = 0.01,
    ) -> float:
        """Perform a single training step.

        If the stochastic model is enabled, the total loss is::

            loss = reconstruction_loss + kl_weight * kl_divergence

        Args:
            batch: Dictionary with keys ``'x'`` and ``'y'`` containing input
                   and target tensors.
            optimizer: Optimizer instance.
            loss_fn: Loss function module (e.g. ``nn.MSELoss``).
            device: Device to move tensors to. Default: ``'cpu'``.
            kl_weight: Weight for the KL divergence term. Default: 0.01

        Returns:
            Scalar loss value for this step.
        """
        self.train()
        optimizer.zero_grad()

        x = batch['x'].to(device)
        y = batch['y'].to(device)

        predictions, kl_loss = self.forecast(x)

        # Align prediction and target lengths
        if predictions.shape[1] != y.shape[1]:
            y = y[:, -predictions.shape[1]:, :]

        recon_loss = loss_fn(predictions, y)
        loss = recon_loss + kl_weight * kl_loss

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
