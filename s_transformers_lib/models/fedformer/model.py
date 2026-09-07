"""
FEDformer model implementation.

This module implements the FEDformer model, which uses frequency/wavelet domain
attention mechanisms for efficient time series forecasting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple

from ...interfaces.base_model import BaseTransformerModel
from .config import FEDformerConfig
from .embed import (
    DataEmbedding_wo_pos, SeriesDecomp, SeriesDecompMulti
)
from .encoder import Encoder, EncoderLayer, Decoder, DecoderLayer
from .attention import (
    FourierBlock, FourierCrossAttention,
    MultiWaveletTransform, MultiWaveletCross
)


class FEDformer(BaseTransformerModel):
    """
    FEDformer: Fourier EnhanceD transformer for time series forecasting.
    
    Supports two attention mechanisms:
    - Fourier: Frequency domain filtering
    - Wavelets: Multi-resolution wavelet decomposition
    """
    
    def __init__(self, config: FEDformerConfig):
        """
        Initialize FEDformer model.
        
        Args:
            config: FEDformerConfig instance
        """
        super(FEDformer, self).__init__(config)
        self.config = config
        
        # Validate config parameters
        self.seq_len = config.seq_len
        self.label_len = config.label_len
        self.pred_len = config.pred_len
        self.enc_in = config.enc_in
        self.dec_in = config.dec_in
        self.c_out = config.c_out
        self.version = config.version
        
        # Series decomposition for trend/seasonal split
        self.decomp = SeriesDecomp(config.moving_avg)
        
        # Embedding layer
        self.enc_embedding = DataEmbedding_wo_pos(
            c_in=config.enc_in,
            d_model=config.hidden_size,
            embed_type=config.embed_type,
            freq=config.freq,
            dropout=config.hidden_dropout_prob
        )
        self.dec_embedding = DataEmbedding_wo_pos(
            c_in=config.dec_in,
            d_model=config.hidden_size,
            embed_type=config.embed_type,
            freq=config.freq,
            dropout=config.hidden_dropout_prob
        )
        
        # Build encoder layers
        encoder_layers = self._build_encoder_layers(config)
        self.encoder = Encoder(encoder_layers, norm=nn.LayerNorm(config.hidden_size))
        
        # Build decoder layers
        decoder_layers = self._build_decoder_layers(config)
        self.decoder = Decoder(
            decoder_layers,
            norm=nn.LayerNorm(config.hidden_size),
            projection=None
        )
        
        # Trend projection from input channels to output channels
        self.trend_projection = nn.Linear(config.enc_in, config.c_out)
        
        # Output projection from hidden_size to output channels
        self.projection = nn.Linear(config.hidden_size, config.c_out)
    
    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config  # FEDformerConfig object
        return [
            ('version',             c.version),
            ('hidden_size',         c.hidden_size),
            ('num_hidden_layers',   c.num_hidden_layers),
            ('d_layers',            c.d_layers),
            ('num_attention_heads', c.num_attention_heads),
            ('intermediate_size',   c.intermediate_size),
            ('modes',               c.modes),
            ('moving_avg',          c.moving_avg),
            ('dropout',             c.hidden_dropout_prob),
            ('activation',          c.activation),
        ]

    def _validate_config(self) -> None:
        """Validate configuration parameters."""
        if not isinstance(self.config, FEDformerConfig):
            raise TypeError("config must be an instance of FEDformerConfig")
        
        if self.config.seq_len <= 0:
            raise ValueError("seq_len must be positive")
        
        if self.config.pred_len <= 0:
            raise ValueError("pred_len must be positive")
        
        if self.config.enc_in <= 0:
            raise ValueError("enc_in must be positive")
        
        if self.config.c_out <= 0:
            raise ValueError("c_out must be positive")
    
    def _build_encoder_layers(self, config: FEDformerConfig) -> nn.ModuleList:
        """Build encoder layers with appropriate attention mechanism."""
        layers = nn.ModuleList()
        
        for _ in range(config.num_hidden_layers):
            if config.version == "Fourier":
                attention = FourierBlock(
                    in_channels=config.hidden_size,
                    out_channels=config.hidden_size,
                    seq_len=config.seq_len,
                    modes=config.modes,
                    dropout=config.hidden_dropout_prob,
                    mode_select=config.mode_select
                )
            else:  # Wavelets
                attention = MultiWaveletTransform(
                    in_channels=config.hidden_size,
                    out_channels=config.hidden_size,
                    seq_len=config.seq_len,
                    L=config.L,
                    base=config.base,
                    dropout=config.hidden_dropout_prob
                )
            
            layer = EncoderLayer(
                attention=attention,
                attention_type=config.version,
                d_model=config.hidden_size,
                d_ff=config.intermediate_size,
                dropout=config.hidden_dropout_prob,
                activation=config.activation,
                decomposition=None
            )
            layers.append(layer)
        
        return layers
    
    def _build_decoder_layers(self, config: FEDformerConfig) -> nn.ModuleList:
        """Build decoder layers with appropriate attention mechanism."""
        layers = nn.ModuleList()
        
        for _ in range(config.d_layers):
            # Self-attention
            if config.version == "Fourier":
                self_attention = FourierBlock(
                    in_channels=config.hidden_size,
                    out_channels=config.hidden_size,
                    seq_len=config.label_len + config.pred_len,
                    modes=config.modes,
                    dropout=config.hidden_dropout_prob,
                    mode_select=config.mode_select
                )
                # Cross-attention
                cross_attention = FourierCrossAttention(
                    in_channels=config.hidden_size,
                    out_channels=config.hidden_size,
                    seq_len=config.label_len + config.pred_len,
                    modes=config.modes,
                    dropout=config.hidden_dropout_prob,
                    activation=config.cross_activation
                )
            else:  # Wavelets
                self_attention = MultiWaveletTransform(
                    in_channels=config.hidden_size,
                    out_channels=config.hidden_size,
                    seq_len=config.label_len + config.pred_len,
                    L=config.L,
                    base=config.base,
                    dropout=config.hidden_dropout_prob
                )
                cross_attention = MultiWaveletCross(
                    in_channels=config.hidden_size,
                    out_channels=config.hidden_size,
                    seq_len=config.label_len + config.pred_len,
                    L=config.L,
                    base=config.base,
                    dropout=config.hidden_dropout_prob,
                    activation=config.cross_activation
                )
            
            layer = DecoderLayer(
                self_attention=self_attention,
                cross_attention=cross_attention,
                d_model=config.hidden_size,
                d_ff=config.intermediate_size,
                dropout=config.hidden_dropout_prob,
                activation=config.activation,
                decomposition=None
            )
            layers.append(layer)
        
        return layers
    
    def forward(self, x_enc: torch.Tensor, x_mark_enc: Optional[torch.Tensor] = None,
                x_dec: Optional[torch.Tensor] = None, x_mark_dec: Optional[torch.Tensor] = None,
                enc_self_mask: Optional[torch.Tensor] = None,
                dec_self_mask: Optional[torch.Tensor] = None,
                dec_enc_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through FEDformer.
        
        Args:
            x_enc: Encoder input (batch_size, seq_len, enc_in)
            x_mark_enc: Encoder time features (batch_size, seq_len, num_features)
            x_dec: Decoder input (batch_size, label_len + pred_len, dec_in)
            x_mark_dec: Decoder time features
            enc_self_mask: Encoder self-attention mask
            dec_self_mask: Decoder self-attention mask
            dec_enc_mask: Decoder cross-attention mask
            
        Returns:
            Output tensor (batch_size, pred_len, c_out)
        """
        batch_size = x_enc.shape[0]
        
        # Series decomposition to separate trend and seasonal
        trend_init, seasonal_init = self.decomp(x_enc)
        
        # Prepare trend component for decoder
        # Use mean of trend for future periods
        mean_trend = torch.mean(trend_init, dim=1, keepdim=True).repeat(1, self.pred_len, 1)
        trend = torch.cat([trend_init[:, -self.label_len:, :], mean_trend], dim=1)
        
        # Prepare seasonal component initial state - pad to decoder length
        seasonal_init = F.pad(seasonal_init[:, -self.label_len:, :], (0, 0, 0, self.pred_len))
        
        # Encoder embedding and processing
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, enc_attns = self.encoder(enc_out, attn_mask=enc_self_mask)
        
        # Decoder embedding
        dec_out = self.dec_embedding(seasonal_init, x_mark_dec)
        
        # Decoder processing
        dec_seasonal, _ = self.decoder(
            dec_out, enc_out,
            x_mask=dec_self_mask,
            cross_mask=dec_enc_mask,
            trend=None
        )
        
        # Project seasonal component to output space
        dec_seasonal_out = self.projection(dec_seasonal)
        
        # Project trend to output space
        trend_out = self.trend_projection(trend)
        
        # Combine trend and seasonal components
        dec_out = dec_seasonal_out + trend_out
        
        # Extract prediction horizon
        dec_out = dec_out[:, -self.pred_len:, :]  # (batch_size, pred_len, c_out)
        
        return dec_out
    
    def train_step(self, batch: Dict[str, torch.Tensor], optimizer: torch.optim.Optimizer, 
                   loss_fn: torch.nn.Module, device: str = "cpu") -> float:
        """
        Execute a single training step.
        
        Args:
            batch: Dictionary containing 'x', 'y' tensors
            optimizer: Optimizer instance
            loss_fn: Loss function
            device: Device to train on
            
        Returns:
            Loss value as float
        """
        self.train()
        
        x = batch['x'].to(device)  # (batch_size, seq_len, features)
        y = batch['y'].to(device)  # (batch_size, pred_len, features)
        
        # Extract mark features if available, otherwise None
        x_mark = batch.get('x_mark', None)
        if x_mark is not None:
            x_mark = x_mark.to(device)
        
        # Prepare decoder input: concatenate labels with zero padding
        x_dec = torch.cat([x[:, -self.label_len:, :], 
                          torch.zeros(x.shape[0], self.pred_len, x.shape[2], 
                                    device=device)], dim=1)

        # Build decoder temporal marks to match x_dec shape (label_len + pred_len)
        if x_mark is not None:
            x_mark_dec = torch.cat(
                [x_mark[:, -self.label_len:, :],
                 torch.zeros(x.shape[0], self.pred_len, x_mark.shape[2], device=device)],
                dim=1,
            )
        else:
            x_mark_dec = None

        # Forward pass
        optimizer.zero_grad()
        pred = self.forward(x, x_mark, x_dec, x_mark_dec)
        
        # Compute loss
        loss = loss_fn(pred, y)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        optimizer.step()
        
        return loss.item()
    
    def eval_step(self, batch: Dict[str, torch.Tensor], loss_fn: torch.nn.Module, 
                  device: str = "cpu") -> Tuple[float, Dict[str, Any]]:
        """
        Execute a single evaluation step.
        
        Args:
            batch: Dictionary containing 'x', 'y' tensors
            loss_fn: Loss function
            device: Device to eval on
            
        Returns:
            Tuple of (loss value as float, metrics dictionary)
        """
        self.eval()
        
        with torch.no_grad():
            x = batch['x'].to(device)
            y = batch['y'].to(device)
            x_mark = batch.get('x_mark', None)
            if x_mark is not None:
                x_mark = x_mark.to(device)
            
            # Prepare decoder input
            x_dec = torch.cat([x[:, -self.label_len:, :],
                              torch.zeros(x.shape[0], self.pred_len, x.shape[2],
                                        device=device)], dim=1)

            # Build decoder temporal marks to match x_dec shape
            if x_mark is not None:
                x_mark_dec = torch.cat(
                    [x_mark[:, -self.label_len:, :],
                     torch.zeros(x.shape[0], self.pred_len, x_mark.shape[2], device=device)],
                    dim=1,
                )
            else:
                x_mark_dec = None

            # Forward pass
            pred = self.forward(x, x_mark, x_dec, x_mark_dec)
            
            # Compute loss
            loss = loss_fn(pred, y)
            
            # Compute additional metrics
            mse = ((pred - y) ** 2).mean().item()
            mae = (torch.abs(pred - y)).mean().item()
            
            metrics = {
                'mse': mse,
                'mae': mae,
            }
        
        return loss.item(), metrics
