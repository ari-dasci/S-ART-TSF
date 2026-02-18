"""Masking utilities for transformer models"""

import torch
import numpy as np


class TriangularCausalMask:
    """
    Triangular causal mask for autoregressive models.
    Used to prevent attention to future positions.
    """
    def __init__(self, batch_size: int, seq_len: int, device: str = "cpu"):
        """
        Args:
            batch_size: Batch size
            seq_len: Sequence length
            device: Device to create mask on
        """
        mask_shape = [batch_size, 1, seq_len, seq_len]
        with torch.no_grad():
            self._mask = torch.triu(
                torch.ones(mask_shape, dtype=torch.bool), 
                diagonal=1
            ).to(device)

    @property
    def mask(self) -> torch.Tensor:
        """Get the mask tensor"""
        return self._mask


class ProbMask:
    """
    Probabilistic mask for ProbSparse attention.
    Used in Informer model to mask out non-selected queries.
    """
    def __init__(
        self, 
        batch_size: int, 
        n_heads: int, 
        seq_len: int, 
        index: torch.Tensor, 
        scores: torch.Tensor, 
        device: str = "cpu"
    ):
        """
        Args:
            batch_size: Batch size
            n_heads: Number of attention heads
            seq_len: Sequence length
            index: Indices of selected queries
            scores: Attention scores
            device: Device to create mask on
        """
        _mask = torch.ones(
            seq_len, scores.shape[-1], 
            dtype=torch.bool
        ).to(device).triu(1)
        
        _mask_ex = _mask[None, None, :].expand(
            batch_size, n_heads, seq_len, scores.shape[-1]
        )
        
        indicator = _mask_ex[
            torch.arange(batch_size)[:, None, None],
            torch.arange(n_heads)[None, :, None],
            index, :
        ].to(device)
        
        self._mask = indicator.view(scores.shape).to(device)

    @property
    def mask(self) -> torch.Tensor:
        """Get the mask tensor"""
        return self._mask
