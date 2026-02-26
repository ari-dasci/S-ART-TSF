"""
Embedding modules for FreTS.

FreTS uses a dimension-extension embedding that projects each scalar value
to an embed_size-dimensional vector via element-wise multiplication with
a learnable embedding parameter. No positional encoding is needed since
temporal patterns are captured through the FFT.

Based on: https://github.com/thuml/Time-Series-Library/blob/main/models/FreTS.py
"""

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    Dimension-extension embedding for FreTS.

    Each scalar value in the input is projected to embed_size dimensions
    by multiplication with a learnable embedding vector. This is equivalent
    to the ``tokenEmb`` method in the original FreTS implementation.

    Input:  [Batch, Input_length, Channel]
    Output: [Batch, Channel, Input_length, embed_size]

    Args:
        embed_size: Target embedding dimension (default: 128).
    """

    def __init__(self, embed_size: int = 128):
        """Initialize token embedding.

        Args:
            embed_size: Target embedding dimension.
        """
        super().__init__()
        self.embed_size = embed_size
        self.embeddings = nn.Parameter(torch.randn(1, self.embed_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [Batch, Input_length, Channel].

        Returns:
            Embedded tensor of shape [Batch, Channel, Input_length, embed_size].
        """
        # x: [B, T, N] -> [B, N, T]
        x = x.permute(0, 2, 1)
        # [B, N, T] -> [B, N, T, 1]
        x = x.unsqueeze(3)
        # [B, N, T, 1] * [1, embed_size] = [B, N, T, embed_size]
        return x * self.embeddings