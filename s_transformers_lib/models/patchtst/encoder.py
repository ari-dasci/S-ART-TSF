"""Transformer encoder for PatchTST."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TransformerEncoder(nn.Module):
    """
    Transformer encoder stack for PatchTST.
    
    Consists of multiple transformer encoder layers with multi-head self-attention
    and feed-forward networks.
    """
    
    def __init__(self, d_model: int, n_heads: int, n_layers: int, 
                 d_ff: int = None, dropout: float = 0.1,
                 activation: str = 'gelu', norm_type: str = 'LayerNorm',
                 pre_norm: bool = False, **kwargs):
        """
        Args:
            d_model: Model dimension.
            n_heads: Number of attention heads.
            n_layers: Number of transformer layers.
            d_ff: Feed-forward network dimension (default: 4 * d_model).
            dropout: Dropout rate.
            activation: Activation function.
            norm_type: Type of normalization.
            pre_norm: If True, normalizes before attention/FFN (pre-norm).
                     If False, normalizes after (post-norm).
        """
        super(TransformerEncoder, self).__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        
        # Stack of transformer encoder layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                activation=activation,
                norm_type=norm_type,
                pre_norm=pre_norm
            )
            for _ in range(n_layers)
        ])
        
        # Layer normalization
        self.norm = _get_norm_layer(norm_type, d_model)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask
        
        Returns:
            Encoded tensor of shape (batch, seq_len, d_model)
        """
        for layer in self.layers:
            x = layer(x, mask=mask)
        
        x = self.norm(x)
        
        return x


class TransformerEncoderLayer(nn.Module):
    """Single transformer encoder layer."""
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int = 2048,
                 dropout: float = 0.1, activation: str = 'gelu',
                 norm_type: str = 'BatchNorm', pre_norm: bool = False):
        """
        Args:
            d_model: Model dimension.
            n_heads: Number of attention heads.
            d_ff: Feed-forward network dimension.
            dropout: Dropout rate.
            activation: Activation function ('gelu', 'relu', etc).
            norm_type: Type of normalization.
            pre_norm: Pre-norm or post-norm.
        """
        super(TransformerEncoderLayer, self).__init__()
        
        self.d_model = d_model
        self.pre_norm = pre_norm
        
        # Multi-head self-attention
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        
        # Feed-forward network
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout, activation)
        
        # Normalization layers (always LayerNorm for sequence data)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask
        
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        if self.pre_norm:
            # Pre-norm: norm -> attention -> residual
            x_norm = self.norm1(x)
            attn_output, _ = self.self_attn(x_norm, x_norm, x_norm, attn_mask=mask)
            x = x + self.dropout1(attn_output)
            
            # Pre-norm: norm -> FFN -> residual
            x_norm = self.norm2(x)
            ffn_output = self.ffn(x_norm)
            x = x + self.dropout2(ffn_output)
        else:
            # Post-norm: attention -> residual -> norm
            attn_output, _ = self.self_attn(x, x, x, attn_mask=mask)
            x = self.norm1(x + self.dropout1(attn_output))
            
            # Post-norm: FFN -> residual -> norm
            ffn_output = self.ffn(x)
            x = self.norm2(x + self.dropout2(ffn_output))
        
        return x


class FeedForwardNetwork(nn.Module):
    """Feed-forward network with two linear layers."""
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1,
                 activation: str = 'gelu'):
        """
        Args:
            d_model: Input/output dimension.
            d_ff: Hidden layer dimension.
            dropout: Dropout rate.
            activation: Activation function.
        """
        super(FeedForwardNetwork, self).__init__()
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        
        # Activation function
        if activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
        
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        
        return x


def _get_norm_layer(norm_type: str, d_model: int):
    """Get a normalization layer."""
    if norm_type == 'BatchNorm':
        return nn.BatchNorm1d(d_model)
    elif norm_type == 'LayerNorm':
        return nn.LayerNorm(d_model)
    else:
        raise ValueError(f"Unknown norm type: {norm_type}")
