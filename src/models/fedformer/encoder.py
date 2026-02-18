"""
FEDformer encoder and decoder modules.

This module implements the encoder/decoder architecture used in FEDformer
for processing sequences through multiple layers of attention.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class EncoderLayer(nn.Module):
    """Single encoder layer with series decomposition and attention."""
    
    def __init__(self, attention: nn.Module, attention_type: str, d_model: int,
                 d_ff: int, dropout: float = 0.1, activation: str = "gelu",
                 decomposition: Optional[nn.Module] = None):
        """
        Initialize encoder layer.
        
        Args:
            attention: Attention module (FourierBlock, MultiWaveletTransform, etc.)
            attention_type: Type of attention for masking purposes
            d_model: Model dimension
            d_ff: Feed-forward dimension
            dropout: Dropout rate
            activation: Activation function name
            decomposition: Optional decomposition module for trend/seasonal split
        """
        super(EncoderLayer, self).__init__()
        
        self.attention = attention
        self.attention_type = attention_type
        self.decomposition = decomposition
        
        # Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None,
                decomp_init: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through encoder layer.
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            attn_mask: Attention mask
            decomp_init: Optional decomposition initialization (trend, seasonal)
            
        Returns:
            Tuple of (output tensor, attention weights or None)
        """
        # Attention with residual connection and layer norm
        att_out = self.attention(x)
        x = x + att_out
        x = self.norm1(x)
        
        # Feed-forward with residual connection and layer norm
        ff_out = self.ff(x)
        x = x + ff_out
        x = self.norm2(x)
        
        return x, None


class Encoder(nn.Module):
    """Encoder consisting of multiple encoder layers."""
    
    def __init__(self, layers: nn.ModuleList, norm: Optional[nn.Module] = None):
        """
        Initialize encoder.
        
        Args:
            layers: List of EncoderLayer modules
            norm: Optional normalization layer
        """
        super(Encoder, self).__init__()
        self.layers = layers
        self.norm = norm
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, list]:
        """
        Forward pass through encoder.
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            attn_mask: Attention mask
            
        Returns:
            Tuple of (output tensor, list of attention weights)
        """
        attns = []
        
        for layer in self.layers:
            x, attn = layer(x, attn_mask=attn_mask)
            if attn is not None:
                attns.append(attn)
        
        if self.norm is not None:
            x = self.norm(x)
        
        return x, attns


class DecoderLayer(nn.Module):
    """Single decoder layer with self-attention, cross-attention, and decomposition."""
    
    def __init__(self, self_attention: nn.Module, cross_attention: nn.Module,
                 d_model: int, d_ff: int, dropout: float = 0.1,
                 activation: str = "gelu", decomposition: Optional[nn.Module] = None):
        """
        Initialize decoder layer.
        
        Args:
            self_attention: Self-attention module
            cross_attention: Cross-attention module
            d_model: Model dimension
            d_ff: Feed-forward dimension
            dropout: Dropout rate
            activation: Activation function name
            decomposition: Optional decomposition module
        """
        super(DecoderLayer, self).__init__()
        
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.decomposition = decomposition
        
        # Normalization layers
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor,
                x_mask: Optional[torch.Tensor] = None,
                cross_mask: Optional[torch.Tensor] = None,
                trend: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through decoder layer.
        
        Args:
            x: Decoder input (seasonal component)
            encoder_output: Encoder output for cross-attention
            x_mask: Self-attention mask
            cross_mask: Cross-attention mask
            trend: Optional trend component (concatenated separately)
            
        Returns:
            Tuple of (seasonal_out, trend_out, attention_weights or None)
        """
        # Self-attention in seasonal component
        att_out = self.self_attention(x)
        x = x + att_out
        x = self.norm1(x)
        
        # Cross-attention with encoder output
        cross_out = self.cross_attention(x, encoder_output)
        x = x + cross_out
        x = self.norm2(x)
        
        # Feed-forward in seasonal component
        ff_out = self.ff(x)
        x = x + ff_out
        x = self.norm3(x)
        
        return x, trend, None


class Decoder(nn.Module):
    """Decoder consisting of multiple decoder layers."""
    
    def __init__(self, layers: nn.ModuleList, norm: Optional[nn.Module] = None,
                 projection: Optional[nn.Module] = None):
        """
        Initialize decoder.
        
        Args:
            layers: List of DecoderLayer modules
            norm: Optional normalization layer
            projection: Optional projection layer for final output
        """
        super(Decoder, self).__init__()
        self.layers = layers
        self.norm = norm
        self.projection = projection
    
    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor,
                x_mask: Optional[torch.Tensor] = None,
                cross_mask: Optional[torch.Tensor] = None,
                trend: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through decoder.
        
        Args:
            x: Decoder input (seasonal component)
            encoder_output: Encoder output
            x_mask: Self-attention mask
            cross_mask: Cross-attention mask
            trend: Optional trend component
            
        Returns:
            Tuple of (seasonal_output, trend_output)
        """
        attns = []
        
        # Track trend through layers (typically unchanged)
        current_trend = trend
        
        for layer in self.layers:
            x, current_trend, attn = layer(
                x, encoder_output,
                x_mask=x_mask,
                cross_mask=cross_mask,
                trend=current_trend
            )
            if attn is not None:
                attns.append(attn)
        
        if self.norm is not None:
            x = self.norm(x)
        
        return x, current_trend
