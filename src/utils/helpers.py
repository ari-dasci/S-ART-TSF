"""Helper functions for transformers"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional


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
