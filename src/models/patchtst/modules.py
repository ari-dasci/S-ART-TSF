"""Basic building blocks for PatchTST."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class RevIN(nn.Module):
    """
    Reversible Instance Normalization (RevIN).
    
    Normalizes each channel independently and can be reversed, which improves
    the model's ability to preserve the scale of input features.
    
    From: "Reversible Instance Normalization for Accurate Time-Series Forecasting
    against Distribution Shift" (https://openreview.net/forum?id=cGDAkQo1C0p)
    """
    
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True, 
                 subtract_last: bool = False):
        """
        Args:
            num_features: Number of channels/features.
            eps: Small value for numerical stability.
            affine: If True, learns affine parameters (scale and shift).
            subtract_last: If True, subtracts last value instead of mean.
        """
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
    
    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, num_features)
            mode: 'norm' for normalization, 'denorm' for denormalization
        
        Returns:
            Normalized or denormalized tensor
        """
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise ValueError(f"Invalid mode: {mode}. Must be 'norm' or 'denorm'")
        return x
    
    def _get_statistics(self, x: torch.Tensor):
        """Compute statistics for normalization."""
        dim2reduce = tuple(range(1, x.ndim - 1))
        
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()
    
    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Apply normalization."""
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        
        x = x / self.stdev
        
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        
        return x
    
    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Reverse normalization."""
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        
        x = x * self.stdev
        
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        
        return x


class PatchEmbedding(nn.Module):
    """
    Patch embedding layer for time series.
    
    Divides the input time series into patches (subseries) and embeds each patch
    using a 1D convolution.
    """
    
    def __init__(self, patch_len: int, d_model: int, in_channels: int = 1, 
                 stride: int = 8, padding_patch: Optional[str] = 'end', 
                 dropout: float = 0.0):
        """
        Args:
            patch_len: Length of each patch.
            d_model: Embedding dimension.
            in_channels: Number of input channels.
            stride: Stride for patching.
            padding_patch: Padding strategy ('end', 'start', or None).
            dropout: Dropout rate.
        """
        super(PatchEmbedding, self).__init__()
        
        self.patch_len = patch_len
        self.d_model = d_model
        self.in_channels = in_channels
        self.stride = stride
        self.padding_patch = padding_patch
        
        # 1D Convolution to embed patches
        self.value_embedding = nn.Conv1d(
            in_channels, d_model, kernel_size=patch_len, stride=stride, bias=False
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, in_channels)
        
        Returns:
            Embedded patches of shape (batch, n_patches, d_model)
        """
        # x: (batch, seq_len, in_channels)
        # Transpose to (batch, in_channels, seq_len) for Conv1d
        x = x.transpose(1, 2)  # (batch, in_channels, seq_len)
        
        # Apply convolution to create patches
        x = self.value_embedding(x)  # (batch, d_model, n_patches)
        
        # Transpose back to (batch, n_patches, d_model)
        x = x.transpose(1, 2)  # (batch, n_patches, d_model)
        
        x = self.dropout(x)
        
        return x


def _get_positional_encoding(q_len: int, d_model: int, pe_type: str = 'sincos',
                             normalize: bool = True) -> torch.Tensor:
    """
    Generate positional encoding for Transformer.
    
    Args:
        q_len: Sequence length (number of patches/tokens).
        d_model: Embedding dimension.
        pe_type: Type of positional encoding ('sincos', 'zeros', 'lin1d', 'exp1d', etc).
        normalize: Whether to normalize the encoding.
    
    Returns:
        Positional encoding tensor of shape (q_len, d_model)
    """
    if pe_type in ['zero', 'zeros']:
        W_pos = torch.zeros(q_len, d_model)
    elif pe_type == 'sincos':
        # Sinusoidal positional encoding
        W_pos = torch.zeros(q_len, d_model)
        position = torch.arange(0, q_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )
        W_pos[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 != 0:
            W_pos[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            W_pos[:, 1::2] = torch.cos(position * div_term)
    else:
        raise ValueError(f"Unknown positional encoding type: {pe_type}")
    
    if normalize:
        W_pos = W_pos - W_pos.mean()
        W_pos = W_pos / (W_pos.std() * 10 + 1e-8)
    
    return W_pos


class PositionalEmbedding(nn.Module):
    """Learnable or fixed positional embeddings for Transformer."""
    
    def __init__(self, d_model: int, n_patches: int, pos_encoding: str = 'sincos',
                 trainable: bool = True):
        """
        Args:
            d_model: Embedding dimension.
            n_patches: Number of patches/sequence length.
            pos_encoding: Type of positional encoding.
            trainable: Whether to learn the positional encoding.
        """
        super(PositionalEmbedding, self).__init__()
        
        W_pos = _get_positional_encoding(n_patches, d_model, pe_type=pos_encoding)
        self.register_parameter('W_pos', nn.Parameter(W_pos, requires_grad=trainable))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input of shape (batch, seq_len, d_model)
        
        Returns:
            x + positional_embedding of shape (batch, seq_len, d_model)
        """
        return x + self.W_pos


class SeriesDecomposition(nn.Module):
    """
    Series decomposition using moving average.
    
    Decomposes input time series into trend and residual components.
    """
    
    def __init__(self, kernel_size: int):
        """
        Args:
            kernel_size: Size of the moving average kernel.
        """
        super(SeriesDecomposition, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
    
    def forward(self, x: torch.Tensor) -> tuple:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, channels)
        
        Returns:
            Tuple of (residual, trend) both of shape (batch, seq_len, channels)
        """
        # Handle both (batch, seq_len, channels) and (batch, channels, seq_len) formats
        if x.dim() == 3 and x.size(1) != self.kernel_size:
            # Assume (batch, seq_len, channels) format, transpose to (batch, channels, seq_len)
            x_transposed = x.transpose(1, 2)  # (batch, channels, seq_len)
        else:
            x_transposed = x
        
        # Padding on both ends
        front = x_transposed[:, :, :1].repeat(1, 1, (self.kernel_size - 1) // 2)
        end = x_transposed[:, :, -1:].repeat(1, 1, self.kernel_size // 2)
        x_padded = torch.cat([front, x_transposed, end], dim=2)
        
        # Apply moving average
        trend = self.avg(x_padded)
        
        # Residual
        residual = x_transposed - trend
        
        # Transpose back to original format if needed
        if x.dim() == 3 and x.size(1) != self.kernel_size:
            residual = residual.transpose(1, 2)
            trend = trend.transpose(1, 2)
        
        return residual, trend


class Transpose(nn.Module):
    """Simple transpose module."""
    
    def __init__(self, *dims: int, contiguous: bool = False):
        """Initialize transpose module.

        Args:
            *dims: Dimensions to transpose.
            contiguous: Whether to make the result contiguous in memory.
        """
        super(Transpose, self).__init__()
        self.dims = dims
        self.contiguous = contiguous
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transpose the specified dimensions of ``x``."""
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)
