"""
Embedding modules for Pyraformer model.

Includes:
- PositionalEmbedding: Standard positional encoding
- TokenEmbedding: Token embedding via 1D convolution
- TimeFeatureEmbedding: Temporal features (day, month, etc.) embedding
- DataEmbedding: Combined embedding for ETT-like datasets
- CustomEmbedding: Custom embedding for univariate datasets with covariates

Reference: https://github.com/ant-research/Pyraformer (ICLR 2022)
"""

import math
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    """Positional encoding inspired by Transformer."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Args:
            d_model: Model dimension
            max_len: Maximum sequence length
        """
        super().__init__()
        
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False
        
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * 
                   -(math.log(10000.0) / d_model)).exp()
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, ...)
            
        Returns:
            Positional embeddings (batch, seq_len, d_model)
        """
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    """Token embedding using 1D convolution."""
    
    def __init__(self, c_in: int, d_model: int):
        """
        Args:
            c_in: Number of input channels
            d_model: Model dimension
        """
        super().__init__()
        
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                    kernel_size=3, padding=padding, padding_mode='circular')
        
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, c_in)
            
        Returns:
            Token embeddings (batch, seq_len, d_model)
        """
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class TimeFeatureEmbedding(nn.Module):
    """Temporal feature embedding (month, day, hour, etc.)."""
    
    def __init__(self, d_model: int, freq_order: int = 4):
        """
        Args:
            d_model: Model dimension
            freq_order: Number of time features (default: 4 for month, day, weekday, hour)
        """
        super().__init__()
        self.embed = nn.Linear(freq_order, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Time features (batch, seq_len, freq_order)
            
        Returns:
            Time embeddings (batch, seq_len, d_model)
        """
        return self.embed(x)


class DataEmbedding(nn.Module):
    """Combined embedding for standard time series datasets."""
    
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.1):
        """
        Args:
            c_in: Number of input channels
            d_model: Model dimension
            dropout: Dropout probability
        """
        super().__init__()
        
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TimeFeatureEmbedding(d_model)
        
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor, x_mark: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input values (batch, seq_len, c_in)
            x_mark: Time features (batch, seq_len, freq_order)
            
        Returns:
            Combined embeddings (batch, seq_len, d_model)
        """
        x = (self.value_embedding(x) + 
             self.position_embedding(x) + 
             self.temporal_embedding(x_mark))
        
        return self.dropout(x)


class CustomEmbedding(nn.Module):
    """Custom embedding for univariate datasets with covariate information."""
    
    def __init__(self, c_in: int, d_model: int, temporal_size: int, 
                 seq_num: int, dropout: float = 0.1):
        """
        Args:
            c_in: Number of input channels (usually 1 for univariate)
            d_model: Model dimension
            temporal_size: Number of temporal features
            seq_num: Number of sequence IDs/series
            dropout: Dropout probability
        """
        super().__init__()
        
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = nn.Linear(temporal_size, d_model)
        self.seqid_embedding = nn.Embedding(seq_num, d_model)
        
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor, x_mark: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input values (batch, seq_len, c_in)
            x_mark: Combined marks: [temporal_features, ..., seq_id] 
                   (batch, seq_len, temporal_size + 1)
            
        Returns:
            Combined embeddings (batch, seq_len, d_model)
        """
        value_emb = self.value_embedding(x)
        pos_emb = self.position_embedding(x)
        
        # Extract temporal features and sequence IDs
        temporal_emb = self.temporal_embedding(x_mark[:, :, :-1])
        seqid_emb = self.seqid_embedding(x_mark[:, :, -1].long())
        
        x = value_emb + pos_emb + temporal_emb + seqid_emb
        
        return self.dropout(x)


class ConvLayer(nn.Module):
    """Convolution layer for downsampling (used in CSCM)."""
    
    def __init__(self, c_in: int, window_size: int):
        """
        Args:
            c_in: Number of input channels
            window_size: Stride/kernel size for downsampling
        """
        super().__init__()
        
        self.downConv = nn.Conv1d(in_channels=c_in,
                                   out_channels=c_in,
                                   kernel_size=window_size,
                                   stride=window_size)
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input (batch, seq_len, c_in)
            
        Returns:
            Downsampled output (batch, seq_len // window_size, c_in)
        """
        x = x.permute(0, 2, 1)
        x = self.downConv(x)
        x = self.norm(x)
        x = self.activation(x)
        x = x.permute(0, 2, 1)
        return x
