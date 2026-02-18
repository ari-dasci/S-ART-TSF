"""Common test utilities for all transformer models"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional


class DataGenerator:
    """Generate synthetic time-series data for testing"""
    
    @staticmethod
    def generate_dummy_data(
        batch_size: int = 4,
        seq_len: int = 96,
        label_len: int = 48,
        pred_len: int = 24,
        n_features: int = 7,
        n_time_features: int = 4,
        device: str = "cpu"
    ) -> Dict[str, torch.Tensor]:
        """
        Generate dummy time-series data.
        
        Args:
            batch_size: Batch size
            seq_len: Sequence length
            label_len: Label length (decoder input head)
            pred_len: Prediction length
            n_features: Number of input features
            n_time_features: Number of time features
            device: Device to create tensors on
        
        Returns:
            Dictionary with keys:
            - 'x': Encoder input (batch, seq_len, n_features)
            - 'x_mark': Encoder time features (batch, seq_len, n_time_features)
            - 'y': Target values (batch, pred_len, n_features)
            - 'y_full': Full decoder input (batch, label_len+pred_len, n_features)
            - 'y_mark': Decoder time features (batch, label_len+pred_len, n_time_features)
        """
        # Encoder input
        x = torch.randn(batch_size, seq_len, n_features, device=device)
        x_mark = torch.randint(0, 24, (batch_size, seq_len, n_time_features), device=device).float()
        
        # Decoder target
        y = torch.randn(batch_size, pred_len, n_features, device=device)
        
        # Full decoder input
        y_full = torch.cat([x[:, -label_len:, :], y], dim=1)
        
        # Decoder time features
        y_mark = torch.randint(
            0, 24,
            (batch_size, label_len + pred_len, n_time_features),
            device=device
        ).float()
        
        return {
            'x': x,
            'x_mark': x_mark,
            'y': y,
            'y_full': y_full,
            'y_mark': y_mark
        }
    
    @staticmethod
    def generate_time_features(
        batch_size: int,
        seq_len: int,
        n_features: int = 4,
        device: str = "cpu"
    ) -> torch.Tensor:
        """
        Generate synthetic time features (hour, day, weekday, month).
        
        Args:
            batch_size: Batch size
            seq_len: Sequence length
            n_features: Number of time features (default 4)
            device: Device to create tensors on
        
        Returns:
            Time features tensor (batch, seq_len, n_features)
        """
        return torch.randint(
            0, 24, (batch_size, seq_len, n_features), device=device
        ).float()


class ModelValidator:
    """Utilities to validate model outputs"""
    
    @staticmethod
    def validate_output_shape(
        output: torch.Tensor,
        expected_shape: Tuple,
        name: str = "output"
    ) -> bool:
        """
        Validate that output has expected shape.
        
        Args:
            output: Output tensor
            expected_shape: Expected shape
            name: Name for error messages
        
        Returns:
            True if shape matches, raises AssertionError otherwise
        """
        assert output.shape == expected_shape, (
            f"{name} shape mismatch. Expected {expected_shape}, "
            f"got {output.shape}"
        )
        return True
    
    @staticmethod
    def validate_no_nan_inf(tensor: torch.Tensor, name: str = "tensor") -> bool:
        """
        Check tensor has no NaN or inf values.
        
        Args:
            tensor: Tensor to check
            name: Name for error messages
        
        Returns:
            True if no NaN/inf, raises AssertionError otherwise
        """
        assert not torch.isnan(tensor).any(), f"{name} contains NaN values"
        assert not torch.isinf(tensor).any(), f"{name} contains inf values"
        return True
    
    @staticmethod
    def validate_gradients(model) -> bool:
        """
        Check that model has trainable parameters and gradients.
        
        Args:
            model: Model to check
        
        Returns:
            True if model has trainable parameters
        """
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert total_params > 0, "Model has no trainable parameters"
        return True
    
    @staticmethod
    def check_forward_backward(
        model,
        batch: Dict[str, torch.Tensor],
        loss_fn,
        device: str = "cpu"
    ) -> Tuple[float, bool]:
        """
        Test forward and backward pass.
        
        Args:
            model: Model to test
            batch: Batch of data
            loss_fn: Loss function
            device: Device to use
        
        Returns:
            Tuple of (loss_value, is_valid)
        """
        try:
            # Forward pass
            x = batch['x'].float().to(device)
            x_mark = batch['x_mark'].float().to(device)
            y = batch['y'].float().to(device)
            y_mark = batch['y_mark'].float().to(device)
            y_full = batch['y_full'].float().to(device)
            
            # Prepare decoder input
            label_len = y_full.shape[1] - y.shape[1]
            if True:  # Default padding
                dec_inp = torch.zeros_like(y)
            else:
                dec_inp = torch.ones_like(y)
            
            dec_inp = torch.cat([y_full[:, :label_len, :], dec_inp], dim=1).to(device)
            
            outputs = model(x, x_mark, dec_inp, y_mark)
            loss = loss_fn(outputs, y)
            
            # Backward pass
            loss.backward()
            
            # Check gradients
            for param in model.parameters():
                if param.grad is not None:
                    assert not torch.isnan(param.grad).any(), "NaN in gradients"
            
            return loss.item(), True
        except Exception as e:
            return None, False


class PerformanceMetrics:
    """Calculate performance metrics for time-series models"""
    
    @staticmethod
    def mse(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
        """Mean Squared Error"""
        return torch.mean((y_true - y_pred) ** 2).item()
    
    @staticmethod
    def mae(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
        """Mean Absolute Error"""
        return torch.mean(torch.abs(y_true - y_pred)).item()
    
    @staticmethod
    def rmse(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
        """Root Mean Squared Error"""
        return torch.sqrt(torch.mean((y_true - y_pred) ** 2)).item()
    
    @staticmethod
    def mape(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
        """Mean Absolute Percentage Error"""
        return (
            torch.mean(torch.abs((y_true - y_pred) / y_true)) * 100
        ).item()
    
    @staticmethod
    def calculate_all_metrics(
        y_true: torch.Tensor,
        y_pred: torch.Tensor
    ) -> Dict[str, float]:
        """Calculate all metrics"""
        return {
            'mse': PerformanceMetrics.mse(y_true, y_pred),
            'mae': PerformanceMetrics.mae(y_true, y_pred),
            'rmse': PerformanceMetrics.rmse(y_true, y_pred),
            'mape': PerformanceMetrics.mape(y_true, y_pred),
        }
