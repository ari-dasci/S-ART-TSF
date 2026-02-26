"""
PatchTST: Time Series Forecasting with Patch Embeddings.

Main model implementation combining patch embeddings with transformer encoder
for efficient time series forecasting.

Reference: https://github.com/yuqonie98/PatchTST (ICLR 2023)
Paper: A Time Series is Worth 64 Words: Long-range Dependencies Discovery with Transformers
"""

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from src.interfaces.base_model import BaseTransformerModel
from src.models.patchtst.config import PatchTSTConfig
from src.models.patchtst.modules import (
    RevIN, PatchEmbedding, PositionalEmbedding,
    SeriesDecomposition, Transpose
)
from src.models.patchtst.encoder import TransformerEncoder
from src.models.patchtst.decoder import PatchTSTDecoder


class PatchTST(BaseTransformerModel):
    """
    PatchTST: Patch-based Transformer for Time Series Forecasting.
    
    Divides time series into patches, embeds them, applies transformer encoder,
    and predicts future values. Optionally includes series decomposition and
    reversible instance normalization.
    
    Key Features:
    - Patch-based tokenization for efficient processing
    - Optional series decomposition (trend + residual)
    - RevIN normalization for stability
    - Multi-head self-attention mechanism
    - Individual channel heads support (channel independence)
    """
    
    def __init__(self, config: PatchTSTConfig):
        """
        Args:
            config: PatchTSTConfig instance with model hyperparameters
        """
        self.config = config
        self._validate_config()
        
        super().__init__(config)
        self._build_model()
    
    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config  # PatchTSTConfig object
        return [
            ('d_model',    c.d_model),
            ('n_heads',    c.n_heads),
            ('n_layers',   c.n_layers),
            ('d_ff',       c.d_ff),
            ('patch_len',  c.patch_len),
            ('stride',     c.stride),
            ('dropout',    c.dropout),
        ]

    def _validate_config(self) -> None:
        """Validate configuration specific to PatchTST."""
        if not isinstance(self.config, PatchTSTConfig):
            raise TypeError(f"config must be PatchTSTConfig, got {type(self.config)}")
        
        # Delegate to config's validate method
        self.config.validate()
    
    def _build_model(self) -> None:
        """Build PatchTST architecture."""
        config = self.config
        
        # Series decomposition (optional)
        if config.decomposition:
            self.decomposition = SeriesDecomposition(kernel_size=config.kernel_size)
        
        # RevIN normalization
        self.revin = RevIN(
            num_features=config.enc_in,
            affine=config.affine,
            subtract_last=config.subtract_last
        )
        
        # Patch embedding
        self.patch_embedding = PatchEmbedding(
            patch_len=config.patch_len,
            d_model=config.d_model,
            in_channels=config.enc_in,
            stride=config.stride,
            padding_patch=config.padding_patch,
            dropout=config.dropout
        )
        
        # Positional embedding
        self.positional_embedding = PositionalEmbedding(
            d_model=config.d_model,
            n_patches=config.n_patches,
            pos_encoding=config.pe,
            trainable=config.learn_pe
        )
        
        # Transformer encoder
        self.encoder = TransformerEncoder(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_layers=config.n_layers,
            d_ff=config.d_ff,
            dropout=config.dropout,
            activation=config.activation,
            norm_type='LayerNorm',
            pre_norm=True
        )
        
        # Prediction decoder
        self.decoder = PatchTSTDecoder(
            d_model=config.d_model,
            n_patches=config.n_patches,
            pred_len=config.pred_len,
            c_out=config.c_out,
            dropout=config.dropout,
            head_dropout=config.head_dropout,
            individual=config.individual
        )
        
        # Transpose utility for dimension permutations
        self.transpose = Transpose()
    
    def forward(self, x_enc: torch.Tensor,
                x_mark_enc: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass for PatchTST.
        
        Args:
            x_enc: Encoder input (batch, seq_len, enc_in)
            x_mark_enc: Temporal marks (ignored, for API compatibility)
            
        Returns:
            predictions: Forecasted values (batch, pred_len, c_out)
        """
        batch_size = x_enc.shape[0]
        
        # Optional series decomposition
        if self.config.decomposition:
            residual, trend = self.decomposition(x_enc)
            # Forecast residual part
            x = residual
        else:
            x = x_enc
        
        # RevIN normalization
        x = self.revin(x, 'norm')
        
        # Patch embedding: (batch, seq_len, enc_in) -> (batch, n_patches, d_model)
        x = self.patch_embedding(x)
        
        # Positional embedding: (batch, n_patches, d_model) -> (batch, n_patches, d_model)
        x = self.positional_embedding(x)
        
        # Transformer encoder: (batch, n_patches, d_model) -> (batch, n_patches, d_model)
        x = self.encoder(x)
        
        # Prediction head: (batch, n_patches, d_model) -> (batch, pred_len, c_out)
        predictions = self.decoder(x)
        
        # RevIN denormalization
        predictions = self.revin(predictions, 'denorm')
        
        # If decomposition was used, add back trend component
        if self.config.decomposition:
            # For trend: repeat last value or zero-pad to prediction horizon
            # Simple approach: use last trend value
            trend_last = trend[:, -1:, :]  # (batch, 1, enc_in)
            trend_forecast = trend_last.repeat(1, self.config.pred_len, 1)
            predictions = predictions + trend_forecast
        
        return predictions
    
    def train_step(
        self,
        batch: Tuple[torch.Tensor, ...],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: torch.device
    ) -> float:
        """
        Training step for PatchTST.
        
        Args:
            batch: Tuple of (x_enc, y) or extended tuple with temporal marks
            optimizer: Optimizer instance
            loss_fn: Loss function
            device: Device to use
            
        Returns:
            loss: Batch loss value
        """
        self.train()
        self.to(device)
        
        # Handle different batch formats
        if len(batch) == 2:
            x_enc, y = batch
            x_mark_enc = None
        elif len(batch) >= 3:
            x_enc, x_mark_enc, y = batch[0], batch[1], batch[2]
        else:
            raise ValueError(f"Unexpected batch format with {len(batch)} elements")
        
        x_enc = x_enc.to(device).float()
        y = y.to(device).float()
        
        optimizer.zero_grad()
        
        # Forward pass
        predictions = self.forward(x_enc, x_mark_enc)
        
        # Compute loss
        loss = loss_fn(predictions, y)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        return loss.item()
    
    def eval_step(
        self,
        batch: Tuple[torch.Tensor, ...],
        loss_fn: nn.Module,
        device: torch.device
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Evaluation step for PatchTST.
        
        Args:
            batch: Tuple of (x_enc, y) or extended tuple with temporal marks
            loss_fn: Loss function
            device: Device to use
            
        Returns:
            (loss, metrics): Loss value and metrics dictionary
        """
        self.eval()
        self.to(device)
        
        # Handle different batch formats
        if len(batch) == 2:
            x_enc, y = batch
            x_mark_enc = None
        elif len(batch) >= 3:
            x_enc, x_mark_enc, y = batch[0], batch[1], batch[2]
        else:
            raise ValueError(f"Unexpected batch format with {len(batch)} elements")
        
        x_enc = x_enc.to(device).float()
        y = y.to(device).float()
        
        with torch.no_grad():
            predictions = self.forward(x_enc, x_mark_enc)
            loss = loss_fn(predictions, y)
        
        # Compute metrics
        mse = nn.MSELoss()(predictions, y).item()
        mae = nn.L1Loss()(predictions, y).item()
        
        metrics = {
            'mse': mse,
            'mae': mae,
        }
        
        return loss.item(), metrics
    
    def get_predictions(self, x_enc: torch.Tensor,
                       device: torch.device = 'cpu') -> torch.Tensor:
        """
        Generate predictions without gradients.
        
        Args:
            x_enc: Input tensor (batch, seq_len, enc_in)
            device: Device to use
            
        Returns:
            predictions: Forecasted tensor (batch, pred_len, c_out)
        """
        self.eval()
        self.to(device)
        x_enc = x_enc.to(device).float()
        
        with torch.no_grad():
            predictions = self.forward(x_enc)
        
        return predictions
