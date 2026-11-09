"""
Multi-scale patch embedding for MultiPatchFormer.

Decomposes each variate's time series into patches at multiple scales
using Conv1d with different kernel sizes and strides, then concatenates
them along the feature dimension and adds sinusoidal positional encoding.

Input  ``(B, seq_len, C)``
→  permute + reshape  →  ``(B*C, 1, seq_len)``
→  4× Conv1d (different scales)  →  4× ``(B*C, d_model//4, P)``
→  cat  →  ``(B*C, d_model, P)``
→  permute  →  ``(B*C, P, d_model)``
→  + sinusoidal PE  →  ``(B*C, P, d_model)``
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn


class MultiScalePatchEmbedding(nn.Module):
    """
    Multi-scale patch embedding.

    Each scale uses a Conv1d to extract patches at a different resolution.
    Patches from all scales are concatenated along the feature dimension
    and augmented with sinusoidal positional encoding.

    Args:
        seq_len: Input sequence length.
        d_model: Total embedding dimension (must be divisible by n_scales).
        patch_sizes: Kernel sizes for each scale.
        patch_strides: Strides for each scale.
    """

    def __init__(
        self,
        seq_len: int,
        d_model: int,
        patch_sizes: Sequence[int],
        patch_strides: Sequence[int],
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        n_scales = len(patch_sizes)
        assert len(patch_strides) == n_scales
        assert d_model % n_scales == 0, (
            f"d_model ({d_model}) must be divisible by n_scales ({n_scales})"
        )
        d_per_scale = d_model // n_scales

        # Target number of patches from scale 0 (no padding)
        self.num_patches = (seq_len - patch_sizes[0]) // patch_strides[0] + 1

        # Build padding and Conv1d layers per scale
        self.pad_layers = nn.ModuleList()
        self.conv_layers = nn.ModuleList()

        for i, (ps, ss) in enumerate(zip(patch_sizes, patch_strides)):
            # Compute right-padding so Conv1d produces at least num_patches
            if i == 0:
                pad = 0
            else:
                needed = (self.num_patches - 1) * ss + ps - seq_len
                pad = max(0, needed)

            self.pad_layers.append(
                nn.ReplicationPad1d((0, pad)) if pad > 0 else nn.Identity()
            )
            self.conv_layers.append(
                nn.Conv1d(1, d_per_scale, kernel_size=ps, stride=ss)
            )

        # Sinusoidal positional encoding (matching the reference impl)
        pe = torch.zeros(self.num_patches, d_model)
        for pos in range(self.num_patches):
            for j in range(0, d_model, 2):
                wavelength = 10000.0 ** ((2 * j) / d_model)
                pe[pos, j] = math.sin(pos / wavelength)
                if j + 1 < d_model:
                    pe[pos, j + 1] = math.cos(pos / wavelength)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, P, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ``(B, seq_len, C)`` — raw multivariate input.

        Returns:
            ``(B*C, num_patches, d_model)`` — patch tokens per channel.
        """
        B, L, C = x.shape
        # (B, L, C) → (B, C, L) → (B*C, 1, L)
        x = x.permute(0, 2, 1).reshape(B * C, 1, L)

        patches = []
        for pad_layer, conv_layer in zip(self.pad_layers, self.conv_layers):
            x_padded = pad_layer(x)               # (B*C, 1, L+pad)
            p = conv_layer(x_padded)              # (B*C, d_per_scale, num_k)
            p = p[:, :, : self.num_patches]       # truncate to target
            patches.append(p)

        # Concatenate along feature dim and permute
        out = torch.cat(patches, dim=1)       # (B*C, d_model, P)
        out = out.permute(0, 2, 1)            # (B*C, P, d_model)
        out = out + self.pe                   # add positional encoding
        return out
