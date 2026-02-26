"""Embedding layers for Informer model"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEmbedding(nn.Module):
    """Standard positional encoding (sin/cos)"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        """Initialize sinusoidal positional embedding.

        Args:
            d_model: Model dimensionality.
            max_len: Maximum sequence length supported.
        """
        super().__init__()
        
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * 
            -(math.log(10000.0) / d_model)
        ).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, ...)
        Returns:
            Positional embeddings of shape (1, seq_len, d_model)
        """
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    """Token embedding using conv1d"""
    
    def __init__(self, c_in: int, d_model: int):
        """Initialize 1-D convolution token embedding.

        Args:
            c_in: Number of input channels.
            d_model: Model dimensionality (output channels).
        """
        super().__init__()
        
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode='circular'
        )
        
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu'
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, n_features)
        Returns:
            Embedded tensor of shape (batch_size, seq_len, d_model)
        """
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    """Fixed positional embedding (non-trainable)"""
    
    def __init__(self, c_in: int, d_model: int):
        """Initialize fixed (non-trainable) sinusoidal embedding.

        Args:
            c_in: Number of input categories.
            d_model: Embedding dimensionality.
        """
        super().__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * 
            -(math.log(10000.0) / d_model)
        ).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len)
        Returns:
            Embedded tensor of shape (batch_size, seq_len, d_model)
        """
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    """Temporal/calendar embedding"""
    
    def __init__(self, d_model: int, embed_type: str = 'fixed', freq: str = 'h'):
        """Initialize temporal embedding for calendar features.

        Args:
            d_model: Embedding dimensionality.
            embed_type: ``'fixed'`` for non-trainable, otherwise trainable.
            freq: Frequency granularity (``'h'``, ``'t'``, ``'d'``, etc.).
        """
        super().__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Time features tensor of shape (batch_size, seq_len, n_time_features)
        Returns:
            Embedded tensor of shape (batch_size, seq_len, d_model)
        """
        x = x.long()

        minute_x = (
            self.minute_embed(x[:, :, 4]) if hasattr(self, 'minute_embed') 
            else 0.0
        )
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    """Time feature embedding using linear layer"""
    
    def __init__(self, d_model: int, embed_type: str = 'timeF', freq: str = 'h'):
        """Initialize linear time-feature embedding.

        Args:
            d_model: Output embedding dimensionality.
            embed_type: Embedding type identifier.
            freq: Frequency granularity determining input dimension.
        """
        super().__init__()
        
        freq_map = {'h': 4, 't': 5, 's': 6, 'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Time features tensor
        Returns:
            Embedded tensor of shape (batch_size, seq_len, d_model)
        """
        return self.embed(x)


class DataEmbedding(nn.Module):
    """
    Combines token, positional, and temporal embeddings.
    """
    
    def __init__(
        self, 
        c_in: int, 
        d_model: int, 
        embed_type: str = 'fixed', 
        freq: str = 'h', 
        dropout: float = 0.1
    ):
        """Initialize combined data embedding.

        Args:
            c_in: Number of input channels.
            d_model: Model dimensionality.
            embed_type: Type of temporal embedding (``'fixed'``, ``'timeF'``, etc.).
            freq: Frequency granularity for temporal embedding.
            dropout: Dropout rate.
        """
        super().__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        
        if embed_type == 'timeF':
            self.temporal_embedding = TimeFeatureEmbedding(
                d_model=d_model, embed_type=embed_type, freq=freq
            )
        else:
            self.temporal_embedding = TemporalEmbedding(
                d_model=d_model, embed_type=embed_type, freq=freq
            )

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, n_features)
            x_mark: Time features of shape (batch_size, seq_len, n_time_features)
        Returns:
            Embedded tensor of shape (batch_size, seq_len, d_model)
        """
        x = (
            self.value_embedding(x) + 
            self.position_embedding(x) + 
            self.temporal_embedding(x_mark)
        )
        return self.dropout(x)
