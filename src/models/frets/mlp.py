"""
Frequency-domain MLP modules for FreTS.

This module contains the core building blocks of FreTS:
- FreMLP: Complex-valued MLP applied in the frequency domain.
- MLPTemporal: Frequency temporal learner (FFT along time dimension).
- MLPChannel: Frequency channel learner (FFT along channel dimension).

Based on: https://github.com/thuml/Time-Series-Library/blob/main/models/FreTS.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FreMLP(nn.Module):
    """
    Complex-valued MLP in the frequency domain.

    Performs a two-layer complex linear transformation with ReLU activation
    and soft-shrinkage sparsity. The weights are stored as separate real and
    imaginary parameter matrices, and bias terms are included.

    Complex multiplication: (a + bi)(c + di) = (ac - bd) + (ad + bc)i

    Args:
        embed_size: Dimension of the embedding space (input and output).
        sparsity_threshold: Lambda for soft-shrinkage (default: 0.01).
        scale: Initialization scale for parameters (default: 0.02).
    """

    def __init__(self, embed_size: int = 128, sparsity_threshold: float = 0.01,
                 scale: float = 0.02):
        """Initialize complex-valued frequency-domain MLP.

        Args:
            embed_size: Dimension of the embedding space.
            sparsity_threshold: Lambda for soft-shrinkage.
            scale: Initialization scale for parameters.
        """
        super().__init__()
        self.embed_size = embed_size
        self.sparsity_threshold = sparsity_threshold

        # Complex weight layer 1: (r1 + i*i1) with bias (rb1 + i*ib1)
        self.r1 = nn.Parameter(scale * torch.randn(embed_size, embed_size))
        self.i1 = nn.Parameter(scale * torch.randn(embed_size, embed_size))
        self.rb1 = nn.Parameter(scale * torch.randn(embed_size))
        self.ib1 = nn.Parameter(scale * torch.randn(embed_size))

        # Complex weight layer 2: (r2 + i*i2) with bias (rb2 + i*ib2)
        self.r2 = nn.Parameter(scale * torch.randn(embed_size, embed_size))
        self.i2 = nn.Parameter(scale * torch.randn(embed_size, embed_size))
        self.rb2 = nn.Parameter(scale * torch.randn(embed_size))
        self.ib2 = nn.Parameter(scale * torch.randn(embed_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply two-layer complex MLP in the frequency domain.

        Args:
            x: Complex tensor of shape [B, nd, freq_len, embed_size].

        Returns:
            Complex tensor of shape [B, nd, freq_len, embed_size].
        """
        # Layer 1: complex linear + ReLU
        o1_real = F.relu(
            torch.einsum('bijd,dd->bijd', x.real, self.r1) -
            torch.einsum('bijd,dd->bijd', x.imag, self.i1) +
            self.rb1
        )
        o1_imag = F.relu(
            torch.einsum('bijd,dd->bijd', x.imag, self.r1) +
            torch.einsum('bijd,dd->bijd', x.real, self.i1) +
            self.ib1
        )

        # Layer 2: complex linear + soft-shrinkage
        o2_real = (
            torch.einsum('bijd,dd->bijd', o1_real, self.r2) -
            torch.einsum('bijd,dd->bijd', o1_imag, self.i2) +
            self.rb2
        )
        o2_imag = (
            torch.einsum('bijd,dd->bijd', o1_imag, self.r2) +
            torch.einsum('bijd,dd->bijd', o1_real, self.i2) +
            self.ib2
        )

        y = torch.stack([o2_real, o2_imag], dim=-1)
        y = F.softshrink(y, lambd=self.sparsity_threshold)
        y = torch.view_as_complex(y)
        return y


class MLPTemporal(nn.Module):
    """
    Frequency temporal learner.

    Applies FFT along the temporal (time) dimension, passes through a
    FreMLP in the frequency domain, and transforms back via IFFT.

    Input:  [B, N, T, D]
    Output: [B, N, T, D]

    Args:
        embed_size: Embedding dimension.
        seq_len: Length of the input sequence (for IFFT reconstruction).
        sparsity_threshold: Lambda for soft-shrinkage.
        scale: Initialization scale.
    """

    def __init__(self, embed_size: int = 128, seq_len: int = 96,
                 sparsity_threshold: float = 0.01, scale: float = 0.02):
        """Initialize frequency temporal learner.

        Args:
            embed_size: Embedding dimension.
            seq_len: Input sequence length (used for IFFT reconstruction).
            sparsity_threshold: Lambda for soft-shrinkage.
            scale: Initialization scale.
        """
        super().__init__()
        self.seq_len = seq_len
        self.fremlp = FreMLP(embed_size, sparsity_threshold, scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [B, N, T, D].

        Returns:
            Tensor of shape [B, N, T, D].
        """
        # FFT along the temporal dimension (dim=2 = T)
        x = torch.fft.rfft(x, dim=2, norm='ortho')
        # Apply complex MLP in frequency domain
        y = self.fremlp(x)
        # IFFT back to time domain
        x = torch.fft.irfft(y, n=self.seq_len, dim=2, norm='ortho')
        return x


class MLPChannel(nn.Module):
    """
    Frequency channel learner.

    Applies FFT along the channel (variable) dimension, passes through a
    FreMLP in the frequency domain, and transforms back via IFFT.

    Input:  [B, N, T, D]
    Output: [B, N, T, D]

    Args:
        embed_size: Embedding dimension.
        feature_size: Number of input channels/variables (for IFFT reconstruction).
        sparsity_threshold: Lambda for soft-shrinkage.
        scale: Initialization scale.
    """

    def __init__(self, embed_size: int = 128, feature_size: int = 7,
                 sparsity_threshold: float = 0.01, scale: float = 0.02):
        """Initialize frequency channel learner.

        Args:
            embed_size: Embedding dimension.
            feature_size: Number of input channels/variables (used for IFFT).
            sparsity_threshold: Lambda for soft-shrinkage.
            scale: Initialization scale.
        """
        super().__init__()
        self.feature_size = feature_size
        self.fremlp = FreMLP(embed_size, sparsity_threshold, scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [B, N, T, D].

        Returns:
            Tensor of shape [B, N, T, D].
        """
        # Permute to [B, T, N, D] so FFT operates on the channel dim
        x = x.permute(0, 2, 1, 3)
        # FFT along the channel dimension (dim=2 = N)
        x = torch.fft.rfft(x, dim=2, norm='ortho')
        # Apply complex MLP in frequency domain
        y = self.fremlp(x)
        # IFFT back to channel domain
        x = torch.fft.irfft(y, n=self.feature_size, dim=2, norm='ortho')
        # Permute back to [B, N, T, D]
        x = x.permute(0, 2, 1, 3)
        return x
