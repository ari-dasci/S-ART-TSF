"""Helper functions for transformers"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional


class DropPath(nn.Module):
    """Stochastic Depth regularization (drop entire residual paths).

    During training each sample in the batch is independently dropped with
    probability ``drop_prob``.  During evaluation the module is an identity.

    Reference: Huang et al., *Deep Networks with Stochastic Depth*, ECCV 2016.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        """Store the drop probability.

        Args:
            drop_prob: Probability of dropping the whole residual branch of a sample.
        """
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Drop the branch per sample during training (stochastic depth).

        Args:
            x: Input of shape ``(B, ...)``.

        Returns:
            ``x`` with each sample zeroed with probability ``drop_prob`` and the
            survivors scaled by ``1 / (1 - drop_prob)``; ``x`` unchanged in eval mode.
        """
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        # Shape: (B, 1, 1, ...) – broadcast across all dims except batch
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        return x / keep_prob * random_tensor

    def extra_repr(self) -> str:
        """Return the drop probability for the module's repr."""
        return f"drop_prob={self.drop_prob:.3f}"


def count_parameters(model: nn.Module) -> int:
    """
    Count total number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Total number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device(use_cuda: bool = True) -> str:
    """
    Get the available device (CPU or CUDA).
    
    Args:
        use_cuda: Whether to use CUDA if available
        
    Returns:
        Device string ('cpu' or 'cuda')
    """
    if use_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    """
    Move a batch of tensors to the specified device.
    
    Args:
        batch: Dictionary of tensors
        device: Target device
        
    Returns:
        Dictionary with tensors moved to device
    """
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value 
            for key, value in batch.items()}
