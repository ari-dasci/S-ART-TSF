"""Mask utilities for time-series data with missing values.

Provides helpers to create boolean / float masks suitable for use with
``torch.nn.functional.scaled_dot_product_attention`` and general-purpose
padding.

All functions operate on plain tensors and are device-agnostic.
"""

from __future__ import annotations

import torch


def create_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Create a boolean padding mask from per-sample lengths.

    Parameters
    ----------
    lengths : Tensor
        1-D integer tensor of shape ``(B,)`` with valid lengths.
    max_len : int
        Maximum (padded) sequence length.

    Returns
    -------
    Tensor
        Boolean tensor of shape ``(B, max_len)`` where ``True`` indicates
        a **padded** (invalid) position.
    """
    arange = torch.arange(max_len, device=lengths.device).unsqueeze(0)  # (1, T)
    return arange >= lengths.unsqueeze(1)  # (B, T)


def create_nan_mask(x: torch.Tensor) -> torch.Tensor:
    """Create a boolean mask that is ``True`` wherever *x* is NaN.

    Parameters
    ----------
    x : Tensor
        Arbitrary shape (typically ``(B, T, C)``).

    Returns
    -------
    Tensor
        Same shape as *x*, ``True`` at NaN positions.
    """
    return torch.isnan(x)


def combine_masks(*masks: torch.Tensor) -> torch.Tensor:
    """Logical-OR any number of boolean masks of the same shape.

    Parameters
    ----------
    *masks : Tensor
        Boolean tensors with identical shapes.

    Returns
    -------
    Tensor
        Combined mask (``True`` if **any** input is ``True``).
    """
    result = masks[0]
    for m in masks[1:]:
        result = result | m
    return result


def to_attention_mask(
    key_padding_mask: torch.Tensor,
    n_heads: int = 1,
    query_len: int | None = None,
) -> torch.Tensor:
    """Convert a key-padding mask to a float attention bias.

    The output is compatible with the ``attn_mask`` argument of
    ``torch.nn.functional.scaled_dot_product_attention`` (additive format
    where ``-inf`` blocks attention).

    Parameters
    ----------
    key_padding_mask : Tensor
        Boolean ``(B, S)`` where ``True`` = masked-out position.
    n_heads : int
        Number of attention heads (for broadcasting).
    query_len : int, optional
        Query length.  If given the output is ``(B, n_heads, Q, S)``;
        otherwise ``(B, 1, 1, S)`` which still broadcasts correctly.

    Returns
    -------
    Tensor
        Float mask with ``0`` for valid positions and ``-inf`` for masked.
    """
    # (B, S) → (B, 1, 1, S)
    mask = key_padding_mask.unsqueeze(1).unsqueeze(2).float()
    if query_len is not None:
        mask = mask.expand(-1, n_heads, query_len, -1)
    return mask.masked_fill(mask.bool(), float("-inf"))
