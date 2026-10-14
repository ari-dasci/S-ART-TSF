"""
FEDformer embedding and decomposition utilities.

This module provides embedding layers and decomposition functions used by FEDformer
for processing time series data.
"""

import torch
import torch.nn as nn
import numpy as np
from datetime import datetime
from typing import Optional


class PositionalEmbedding(nn.Module):
    """Learnable positional encoding."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        """Initialize learnable positional embedding.

        Args:
            d_model: Model dimensionality.
            max_len: Maximum sequence length supported.
        """
        super(PositionalEmbedding, self).__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the learned positional embeddings to ``x``.

        If ``x`` is longer than the table, the table is extended with new random
        entries.

        Args:
            x: Input ``(B, L, d_model)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        seq_len = x.shape[1]
        if seq_len > self.pe.shape[1]:
            # Extend positional embedding if needed
            new_pe = nn.Parameter(torch.randn(1, seq_len, x.shape[2]))
            new_pe.data[:, :self.pe.shape[1], :] = self.pe
            self.pe = new_pe
        return x + self.pe[:, :seq_len, :]


class TokenEmbedding(nn.Module):
    """Embedding layer for token/channel projection."""
    
    def __init__(self, c_in: int, d_model: int):
        """Initialize 1-D convolution token embedding.

        Args:
            c_in: Number of input channels.
            d_model: Model dimensionality (output channels).
        """
        super(TokenEmbedding, self).__init__()
        self.tokenConv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=1, padding_mode='circular')
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project the input channels to ``d_model`` with a 1D convolution over time.

        Args:
            x: Input ``(B, L, channels)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        # x: (batch, seq_len, channels)
        x = x.permute(0, 2, 1)  # (batch, channels, seq_len)
        x = self.tokenConv(x)   # (batch, d_model, seq_len)
        x = x.permute(0, 2, 1)  # (batch, seq_len, d_model)
        return x


class TimeFeatureEmbedding(nn.Module):
    """Embedding for time features (month, hour, day of week, etc.)."""
    
    def __init__(self, d_model: int, embed_type: str = 'timeF', freq: str = 'h'):
        """Initialize linear time-feature embedding.

        Args:
            d_model: Output embedding dimensionality.
            embed_type: Embedding type identifier.
            freq: Frequency granularity determining input dimension.
        """
        super(TimeFeatureEmbedding, self).__init__()
        
        frequency_map = {
            'y': 1, 'm': 12, 'w': 52, 'd': 365, 'b': 250, 'h': 24, 't': 1440, 's': 86400
        }
        
        if freq == 't':
            freq = 'm'
        
        self.freq = freq
        self.embed_type = embed_type
        
        if embed_type == 'timeF':
            self.freq_map = frequency_map
            d_inp = 4  # year, month, day, hour for most frequencies
            if freq == 'y':
                d_inp = 1
            elif freq == 'm':
                d_inp = 2
            elif freq == 'w' or freq == 'd':
                d_inp = 3
            
            self.embed = nn.Linear(d_inp, d_model)
        elif embed_type == 'fixed':
            self.embed = nn.Embedding(10, d_model)
        elif embed_type == 'learned':
            self.embed = nn.Embedding(10, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Embed time features.
        
        Args:
            x: Time indices or feature tensor
            
        Returns:
            Embedded time features
        """
        if self.embed_type == 'timeF':
            # x should be time indices; here we create simple features from sequence position
            batch_size, seq_len, _ = x.shape
            device = x.device
            # Create cyclical time features
            features = torch.zeros(batch_size, seq_len, 4, device=device)
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            features[:, :, 0] = torch.sin(2 * np.pi * t / 365)  # year cycle
            features[:, :, 1] = torch.cos(2 * np.pi * t / 365)
            features[:, :, 2] = torch.sin(2 * np.pi * t / 24)   # day cycle
            features[:, :, 3] = torch.cos(2 * np.pi * t / 24)
            features = features[:, :, :4]
            return self.embed(features)
        else:
            return self.embed(x.long() % 10)


class DataEmbedding_wo_pos(nn.Module):
    """Data embedding without positional encoding (as used in FEDformer)."""
    
    def __init__(self, c_in: int, d_model: int, embed_type: str = 'fixed',
                 freq: str = 'h', dropout: float = 0.1):
        """
        Initialize embedding layer.
        
        Args:
            c_in: Number of input channels
            d_model: Embedding dimension
            embed_type: Type of embedding ('fixed', 'learned', 'timeF')
            freq: Frequency of time features
            dropout: Dropout rate
        """
        super(DataEmbedding_wo_pos, self).__init__()
        
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.temporal_embedding = TimeFeatureEmbedding(d_model, embed_type, freq)
        
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor, x_mark: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Value tensor (batch_size, seq_len, channels)
            x_mark: Time feature tensor (batch_size, seq_len, num_features)
            
        Returns:
            Embedded tensor (batch_size, seq_len, d_model)
        """
        # Value embedding
        x = self.value_embedding(x)  # (batch, seq_len, d_model)
        
        # Add positional embedding
        x = self.position_embedding(x)
        
        # Add temporal embedding
        if x_mark is not None:
            x = x + self.temporal_embedding(x_mark)
        else:
            # If no marks provided, use default time features based on sequence position
            x = x + self.temporal_embedding(x)
        
        x = self.dropout(x)
        return x


class SeriesDecomp(nn.Module):
    """Series decomposition module for trend and seasonal separation."""
    
    def __init__(self, kernel_size: int):
        """
        Initialize series decomposition.
        
        Args:
            kernel_size: Window size for moving average (determines trend smoothness)
        """
        super(SeriesDecomp, self).__init__()
        self.kernel_size = kernel_size
        self.moving_avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
    
    def forward(self, x: torch.Tensor) -> tuple:
        """
        Decompose series into trend and seasonal components.
        
        Args:
            x: Input time series (batch_size, seq_len, channels)
            
        Returns:
            Tuple of (trend, seasonal) components
        """
        # Padding for causal/consistent decomposition
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x_padded = torch.cat([front, x, end], dim=1)
        
        # Permute for pooling: (batch, channels, seq_len)
        x_padded = x_padded.permute(0, 2, 1)
        
        # Moving average (trend)
        trend = self.moving_avg(x_padded)
        
        # Permute back and ensure same length as input
        trend = trend.permute(0, 2, 1)
        
        # Pad if necessary to match original length
        if trend.shape[1] < x.shape[1]:
            pad_size = x.shape[1] - trend.shape[1]
            trend = torch.cat([trend, trend[:, -1:, :].repeat(1, pad_size, 1)], dim=1)
        elif trend.shape[1] > x.shape[1]:
            trend = trend[:, :x.shape[1], :]
        
        # Seasonal = original - trend
        seasonal = x - trend
        
        return trend, seasonal


class SeriesDecompMulti(nn.Module):
    """Multi-scale series decomposition."""
    
    def __init__(self, kernel_size: list):
        """
        Initialize multi-scale decomposition.
        
        Args:
            kernel_size: List of window sizes for different scales
        """
        super(SeriesDecompMulti, self).__init__()
        self.decomps = nn.ModuleList([SeriesDecomp(k) for k in kernel_size])
    
    def forward(self, x: torch.Tensor) -> tuple:
        """
        Perform multi-scale decomposition.
        
        Args:
            x: Input time series
            
        Returns:
            Tuple of trend and seasonal components (averaged across scales)
        """
        trends = []
        seasonals = []
        
        for decomp in self.decomps:
            trend, seasonal = decomp(x)
            trends.append(trend)
            seasonals.append(seasonal)
        
        trend_avg = torch.stack(trends, dim=0).mean(dim=0)
        seasonal_avg = torch.stack(seasonals, dim=0).mean(dim=0)
        
        return trend_avg, seasonal_avg
