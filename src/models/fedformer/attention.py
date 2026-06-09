"""
FEDformer attention mechanisms.

This module implements efficient Fourier-based and Wavelet-based attention mechanisms
used in the FEDformer model for efficient frequency-domain sequence modeling.
"""

import random
import torch
import torch.nn as nn
import torch.fft
import numpy as np
from typing import Optional, Tuple


class FourierBlock(nn.Module):
    """
    Efficient Fourier-based self-attention block operating in the frequency domain.
    
    Uses vectorized PyTorch operations for fast frequency-domain filtering.
    """
    
    def __init__(self, in_channels: int, out_channels: int, seq_len: int, modes: int,
                 dropout: float = 0.1, mode_select: str = "random"):
        """
        Initialize Fourier attention block.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            seq_len: Sequence length
            modes: Number of Fourier modes to keep
            dropout: Dropout probability
            mode_select: Mode selection strategy ('random' or others)
        """
        super(FourierBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.seq_len = seq_len
        self.modes = modes
        self.mode_select = mode_select
        
        # Complex-valued weights (vectorized)
        # Shape: (modes, in_channels, out_channels)
        self.weight_real = nn.Parameter(torch.randn(modes, in_channels, out_channels) * 0.01)
        self.weight_imag = nn.Parameter(torch.randn(modes, in_channels, out_channels) * 0.01)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply Fourier-based attention.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, in_channels)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, out_channels)
        """
        B, L, C = x.shape  # batch_size, seq_len, in_channels
        
        # FFT: (B, C, L) -> (B, C, L//2+1)
        x_fft = torch.fft.rfft(x.transpose(1, 2), dim=-1)
        
        # Select modes — random during training (paper's stochastic regularisation)
        n_fft = x_fft.shape[-1]
        if self.mode_select == 'random' and self.training and n_fft > 1:
            index = sorted(random.sample(range(1, n_fft), min(self.modes, n_fft - 1)))
        else:
            index = list(range(min(self.modes, n_fft)))
        modes = len(index)
        x_fft = x_fft[:, :, index]  # (B, C, modes)

        # Create complex weights (sequential weight slots, not keyed by freq index)
        w = torch.complex(self.weight_real[:modes], self.weight_imag[:modes])  # (modes, C_in, C_out)
        
        # Vectorized multiplication using einsum
        # x_fft: (B, C_in, modes) * w: (modes, C_in, C_out) -> (B, C_out, modes)
        out_fft = torch.einsum('bim,mio->bom', x_fft, w)
        
        # Reconstruct full spectrum for inverse FFT
        freq_bins = L // 2 + 1
        out_full = torch.zeros(B, self.out_channels, freq_bins,
                              dtype=torch.complex64, device=x.device)
        idx_t = torch.tensor(index, device=x.device)
        out_full[:, :, idx_t] = out_fft

        # IFFT: (B, C_out, freq) -> (B, C_out, L)
        out_time = torch.fft.irfft(out_full, n=L, dim=-1)

        # Transpose back: (B, C_out, L) -> (B, L, C_out)
        out = out_time.transpose(1, 2)
        out = self.dropout(out)
        
        return out


class FourierCrossAttention(nn.Module):
    """
    Efficient Fourier-based cross-attention block for encoder-decoder attention.
    
    Performs cross-attention between encoder and decoder in the frequency domain using
    vectorized operations.
    """
    
    def __init__(self, in_channels: int, out_channels: int, seq_len: int, modes: int,
                 dropout: float = 0.1, activation: str = "tanh"):
        """
        Initialize Fourier cross-attention.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            seq_len: Sequence length
            modes: Number of Fourier modes to keep
            dropout: Dropout probability
            activation: Activation function name
        """
        super(FourierCrossAttention, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        
        # Query, key, value projections in Fourier domain
        # Shape: (modes, in_channels, out_channels)
        self.weight_q_real = nn.Parameter(torch.randn(modes, in_channels, out_channels) * 0.01)
        self.weight_q_imag = nn.Parameter(torch.randn(modes, in_channels, out_channels) * 0.01)
        self.weight_k_real = nn.Parameter(torch.randn(modes, in_channels, out_channels) * 0.01)
        self.weight_k_imag = nn.Parameter(torch.randn(modes, in_channels, out_channels) * 0.01)
        self.weight_v_real = nn.Parameter(torch.randn(modes, in_channels, out_channels) * 0.01)
        self.weight_v_imag = nn.Parameter(torch.randn(modes, in_channels, out_channels) * 0.01)
        
        self.dropout = nn.Dropout(dropout)
        
        # Activation function
        if activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            self.activation = nn.Identity()
    
    def forward(self, x: torch.Tensor, cross: torch.Tensor) -> torch.Tensor:
        """
        Apply Fourier-based cross-attention.
        
        Args:
            x: Query tensor of shape (batch_size, seq_len, in_channels)
            cross: Key/Value tensor of shape (batch_size, cross_seq_len, in_channels)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, out_channels)
        """
        B, L_q, C = x.shape
        B_c, L_kv, C_c = cross.shape
        
        # FFT
        # (B, L, C) -> (B, C, L) -> (B, C, freq)
        x_fft = torch.fft.rfft(x.transpose(1, 2), dim=-1)
        cross_fft = torch.fft.rfft(cross.transpose(1, 2), dim=-1)
        
        # Select modes — random during training (paper's stochastic regularisation)
        n_fft = min(x_fft.shape[-1], cross_fft.shape[-1])
        if self.training and n_fft > 1:
            index = sorted(random.sample(range(1, n_fft), min(self.modes, n_fft - 1)))
        else:
            index = list(range(min(self.modes, n_fft)))
        modes = len(index)
        x_fft = x_fft[:, :, index]
        cross_fft = cross_fft[:, :, index]

        # Create complex weights (sequential weight slots)
        w_q = torch.complex(self.weight_q_real[:modes], self.weight_q_imag[:modes])
        w_k = torch.complex(self.weight_k_real[:modes], self.weight_k_imag[:modes])
        w_v = torch.complex(self.weight_v_real[:modes], self.weight_v_imag[:modes])
        
        # Project to Q, K, V using einsum (vectorized)
        q = torch.einsum('bim,mio->bom', x_fft, w_q)  # (B, C_out, modes)
        k = torch.einsum('bim,mio->bom', cross_fft, w_k)  # (B, C_out, modes)
        v = torch.einsum('bim,mio->bom', cross_fft, w_v)  # (B, C_out, modes)
        
        # Attention: correlation in frequency domain
        scale = (self.out_channels) ** 0.25
        q = q / scale
        k = k / scale
        
        # Correlation: element-wise multiplication in frequency domain
        attn = q * torch.conj(k)  # (B, C_out, modes)
        attn = self.activation(torch.abs(attn))
        
        # Apply attention to values
        out = attn * v  # (B, C_out, modes)
        
        # Reconstruct full spectrum
        freq_bins = L_q // 2 + 1
        out_full = torch.zeros(B, self.out_channels, freq_bins,
                              dtype=torch.complex64, device=x.device)
        idx_t = torch.tensor(index, device=x.device)
        out_full[:, :, idx_t] = out

        # Inverse FFT
        out_time = torch.fft.irfft(out_full, n=L_q, dim=-1)  # (B, C_out, L_q)
        
        # Transpose back to (B, L_q, C_out)
        out = out_time.transpose(1, 2)
        out = self.dropout(out)
        
        return out



class MultiWaveletTransform(nn.Module):
    """
    Efficient multi-wavelet transform self-attention using vectorized operations.
    
    Performs self-attention using multi-resolution wavelet decomposition.
    """
    
    def __init__(self, in_channels: int, out_channels: int, seq_len: int,
                 L: int = 1, base: str = "legendre", dropout: float = 0.1):
        """
        Initialize multi-wavelet transform.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            seq_len: Sequence length
            L: Number of wavelet decomposition levels
            base: Orthogonal polynomial basis ('legendre' or 'chebyshev')
            dropout: Dropout probability
        """
        super(MultiWaveletTransform, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.L = L
        self.base = base
        
        # Learnable wavelet filters for each level
        # Shape: (L, in_channels, out_channels)
        self.weight_real = nn.ParameterList([
            nn.Parameter(torch.randn(in_channels, out_channels) * 0.01)
            for _ in range(L)
        ])
        self.weight_imag = nn.ParameterList([
            nn.Parameter(torch.randn(in_channels, out_channels) * 0.01)
            for _ in range(L)
        ])
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply multi-wavelet transform attention.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, in_channels)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, out_channels)
        """
        B, L_seq, C_in = x.shape
        
        # Initialize output
        out = torch.zeros(B, L_seq, self.out_channels, device=x.device, dtype=x.dtype)
        
        # Process each wavelet level
        for level in range(self.L):
            # Create complex weight
            w = torch.complex(self.weight_real[level], self.weight_imag[level])  # (C_in, C_out)
            
            # Convert x to complex for matrix multiplication
            x_complex = x.to(torch.complex64)
            
            # Project using matrix multiplication (vectorized)
            # (B, L_seq, C_in) @ (C_in, C_out) -> (B, L_seq, C_out)
            level_out = torch.matmul(x_complex, w)
            
            # Take real part and accumulate
            # Convert back to real for accumulation
            out = out + level_out.real
        
        # Normalize by number of levels
        out = out / max(self.L, 1)
        out = self.dropout(out)
        
        return out


class MultiWaveletCross(nn.Module):
    """
    Efficient multi-wavelet cross-attention using vectorized operations.
    
    Performs cross-attention using wavelet decomposition with efficient matrix operations.
    """
    
    def __init__(self, in_channels: int, out_channels: int, seq_len: int,
                 L: int = 1, base: str = "legendre", dropout: float = 0.1,
                 activation: str = "tanh"):
        """
        Initialize multi-wavelet cross-attention.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            seq_len: Sequence length
            L: Number of wavelet decomposition levels
            base: Orthogonal polynomial basis ('legendre' or 'chebyshev')
            dropout: Dropout probability
            activation: Activation function name
        """
        super(MultiWaveletCross, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.L = L
        self.base = base
        
        # Query, key, value projections for each wavelet level
        # Shape: (L, in_channels, out_channels)
        self.weight_q = nn.ParameterList([
            nn.Parameter(torch.randn(in_channels, out_channels) * 0.01)
            for _ in range(L)
        ])
        self.weight_k = nn.ParameterList([
            nn.Parameter(torch.randn(in_channels, out_channels) * 0.01)
            for _ in range(L)
        ])
        self.weight_v = nn.ParameterList([
            nn.Parameter(torch.randn(in_channels, out_channels) * 0.01)
            for _ in range(L)
        ])
        
        self.dropout = nn.Dropout(dropout)
        
        if activation == "tanh":
            self.activation = nn.Tanh()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            self.activation = nn.Identity()
    
    def forward(self, x: torch.Tensor, cross: torch.Tensor) -> torch.Tensor:
        """
        Apply multi-wavelet cross-attention.
        
        Args:
            x: Query tensor of shape (batch_size, seq_len_q, in_channels)
            cross: Key/Value tensor of shape (batch_size, seq_len_kv, in_channels)
            
        Returns:
            Output tensor of shape (batch_size, seq_len_q, out_channels)
        """
        B, L_q, C_in = x.shape
        B_c, L_kv, C_c = cross.shape
        
        # Initialize output
        out = torch.zeros(B, L_q, self.out_channels, device=x.device, dtype=x.dtype)
        
        # Process each wavelet level
        for level in range(self.L):
            # Project Q, K, V using matrix multiplication (vectorized)
            # All operations are: (B, L, C_in) @ (C_in, C_out) -> (B, L, C_out)
            q = torch.matmul(x, self.weight_q[level])  # (B, L_q, C_out)
            k = torch.matmul(cross, self.weight_k[level])  # (B, L_kv, C_out)
            v = torch.matmul(cross, self.weight_v[level])  # (B, L_kv, C_out)
            
            # Standard attention: Q @ K^T -> attention weights
            # (B, L_q, C_out) @ (B, C_out, L_kv) -> (B, L_q, L_kv)
            scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.out_channels)
            attn_weights = torch.softmax(scores, dim=-1)
            
            # Apply attention to values
            # (B, L_q, L_kv) @ (B, L_kv, C_out) -> (B, L_q, C_out)
            level_out = torch.matmul(attn_weights, v)
            level_out = self.activation(level_out)
            
            out = out + level_out
        
        # Normalize by number of levels
        out = out / max(self.L, 1)
        out = self.dropout(out)
        
        return out

