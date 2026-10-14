"""Vectorised imputation strategies for time-series tensors.

All functions expect tensors of shape ``(B, T, C)`` and operate entirely on
the GPU (no NumPy round-trips).  A boolean *mask* (``True`` = missing) marks
the positions to fill.
"""

from __future__ import annotations

import torch


def zero_fill(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Replace masked positions with zeros.

    Args:
        x: Values ``(B, T, C)``.
        mask: Boolean tensor of the same shape, ``True`` where a value is missing.

    Returns:
        Tensor with masked positions set to ``0``.
    """
    return x.masked_fill(mask, 0.0)


def mean_fill(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Replace masked positions with the per-channel mean of valid values.

    Args:
        x: Values ``(B, T, C)``.
        mask: Boolean tensor of the same shape, ``True`` where a value is missing.

    Returns:
        Tensor with masked positions filled by the channel mean.
    """
    valid = (~mask).float()
    channel_sum = (x * valid).sum(dim=1, keepdim=True)        # (B, 1, C)
    channel_count = valid.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1, C)
    channel_mean = channel_sum / channel_count
    out = x.clone()
    out[mask] = channel_mean.expand_as(x)[mask]
    return out


def forward_fill(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Propagate the last observed value forward along the time axis.

    If the first timestep(s) are missing they are left as-is (typically
    combined with :func:`zero_fill` afterwards).

    Args:
        x: Values ``(B, T, C)``.
        mask: Boolean tensor of the same shape, ``True`` where a value is missing.

    Returns:
        Tensor with forward-filled values.
    """
    out = x.clone()
    B, T, C = out.shape
    for t in range(1, T):
        fill = mask[:, t, :]                            # (B, C) bool
        out[:, t, :] = torch.where(fill, out[:, t - 1, :], out[:, t, :])
    return out


def linear_interpolate(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate missing values along the time axis.

    At boundaries (leading / trailing NaNs) the nearest valid value is used.

    Args:
        x: Values ``(B, T, C)``.
        mask: Boolean tensor of the same shape, ``True`` where a value is missing.

    Returns:
        Tensor with linearly interpolated values.
    """
    B, T, C = x.shape
    out = x.clone()

    # Work per-sample, per-channel for correctness
    for b in range(B):
        for c in range(C):
            col = out[b, :, c]            # (T,)
            m = mask[b, :, c]             # (T,) bool
            if not m.any():
                continue
            if (~m).sum() == 0:
                # Entire channel missing — fall back to zero
                out[b, :, c] = 0.0
                continue

            valid_idx = torch.where(~m)[0].float()   # indices of valid pts
            valid_val = col[~m]

            all_idx = torch.arange(T, device=x.device, dtype=torch.float32)

            # Clamp to nearest valid for boundary extrapolation
            left = torch.searchsorted(valid_idx, all_idx).clamp(0, len(valid_idx) - 1)
            right = (left - 1).clamp(0, len(valid_idx) - 1)

            # For interior gaps, get proper left/right neighbours
            idx_left = valid_idx[right]
            idx_right = valid_idx[left]
            val_left = valid_val[right]
            val_right = valid_val[left]

            denom = (idx_right - idx_left).clamp(min=1.0)
            weight = (all_idx - idx_left) / denom
            interp = val_left + weight * (val_right - val_left)
            out[b, :, c] = torch.where(m, interp, col)

    return out
