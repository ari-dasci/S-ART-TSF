"""Base class for all transformer models"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn


class BaseTransformerModel(nn.Module, ABC):
    """
    Abstract base class for all transformer models.
    
    All transformer implementations must inherit from this class and implement
    the required abstract methods. This ensures a unified interface across
    different model architectures.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the transformer model.
        
        Args:
            config: Dictionary containing model configuration parameters.
        """
        super().__init__()
        self.config = config
        self._validate_config()
    
    @abstractmethod
    def _validate_config(self) -> None:
        """Validate the provided configuration parameters."""
        pass
    
    @abstractmethod
    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass of the model.
        
        Args:
            input_ids: Input tensor of shape (batch_size, seq_length)
            **kwargs: Additional arguments specific to the model
            
        Returns:
            Output tensor
        """
        pass
    
    @abstractmethod
    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu"
    ) -> float:
        """
        Perform a single training step.
        
        Args:
            batch: Dictionary containing input data
            optimizer: Optimizer instance
            loss_fn: Loss function
            device: Device to run computation on
            
        Returns:
            Loss value for the batch
        """
        pass
    
    @abstractmethod
    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu"
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Perform a single evaluation step.
        
        Args:
            batch: Dictionary containing input data
            loss_fn: Loss function
            device: Device to run computation on
            
        Returns:
            Tuple of (loss_value, metrics_dict)
        """
        pass
    
    def get_config(self) -> Dict[str, Any]:
        """Get the model configuration."""
        return self.config
    
    def save_pretrained(self, save_path: str) -> None:
        """
        Save model weights and configuration.
        
        Args:
            save_path: Path to save the model
        """
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config
        }, save_path)
    
    def load_pretrained(self, model_path: str, device: str = "cpu") -> None:
        """
        Load model weights and configuration.
        
        Args:
            model_path: Path to the saved model
            device: Device to load the model on
        """
        checkpoint = torch.load(model_path, map_location=device)
        self.load_state_dict(checkpoint['model_state_dict'])
