"""Decoder/prediction head for PatchTST."""

import torch
import torch.nn as nn
from typing import Optional


class PatchTSTDecoder(nn.Module):
    """
    Decoder for PatchTST that converts encoded patches back to time series predictions.
    
    Reconstructs the original time series scale and generates predictions
    for the forecast horizon.
    """
    
    def __init__(self, d_model: int, n_patches: int, pred_len: int, 
                 c_out: int, dropout: float = 0.1,
                 head_dropout: float = 0.0, individual: bool = False):
        """
        Args:
            d_model: Model dimension (dimension of encoded patches).
            n_patches: Number of patches.
            pred_len: Prediction length (forecast horizon).
            c_out: Number of output channels.
            dropout: Dropout rate.
            head_dropout: Dropout in prediction head.
            individual: If True, uses separate heads per channel (channel independence).
        """
        super(PatchTSTDecoder, self).__init__()
        
        self.d_model = d_model
        self.n_patches = n_patches
        self.pred_len = pred_len
        self.c_out = c_out
        self.individual = individual
        
        # Flatten dimension: (batch, n_patches, d_model) -> (batch, n_patches * d_model)
        self.flatten_dim = n_patches * d_model
        
        if individual:
            # Channel-independent: separate head for each channel
            self.heads = nn.ModuleList([
                nn.Sequential(
                    nn.Dropout(head_dropout),
                    nn.Linear(self.flatten_dim, pred_len)
                )
                for _ in range(c_out)
            ])
        else:
            # Shared head for all channels
            self.head = nn.Sequential(
                nn.Dropout(head_dropout),
                nn.Linear(self.flatten_dim, pred_len * c_out)
            )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Encoded patches of shape (batch, n_patches, d_model)
        
        Returns:
            Predictions of shape (batch, pred_len, c_out)
        """
        batch_size = x.shape[0]
        
        # Flatten: (batch, n_patches, d_model) -> (batch, n_patches * d_model)
        x = x.reshape(batch_size, -1)
        
        if self.individual:
            # Apply channel-independent heads
            out_list = []
            for head in self.heads:
                out = head(x)  # (batch, pred_len)
                out_list.append(out)
            # Stack along channel dimension: (batch, c_out, pred_len)
            x = torch.stack(out_list, dim=1)
            # Transpose to (batch, pred_len, c_out)
            x = x.transpose(1, 2)
        else:
            # Apply shared head
            x = self.head(x)  # (batch, pred_len * c_out)
            x = x.reshape(batch_size, self.pred_len, self.c_out)
        
        return x


class PredictionHead(nn.Module):
    """
    Prediction head that maps from encoded representation to forecasts.
    
    Can optionally include linear probing or more complex heads.
    """
    
    def __init__(self, d_model: int, seq_len: int, pred_len: int,
                 c_out: int, dropout: float = 0.1):
        """
        Args:
            d_model: Model dimension.
            seq_len: Sequence length.
            pred_len: Prediction length.
            c_out: Number of output channels.
            dropout: Dropout rate.
        """
        super(PredictionHead, self).__init__()
        
        self.d_model = d_model
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.c_out = c_out
        
        # Simple linear projection from seq_len * d_model to pred_len * c_out
        # This assumes the encoder output is flattened to (batch, seq_len * d_model)
        
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(seq_len * d_model, pred_len * c_out),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Encoded tensor of shape (batch, seq_len, d_model)
        
        Returns:
            Predictions of shape (batch, pred_len, c_out)
        """
        batch_size = x.shape[0]
        
        # Flatten: (batch, seq_len, d_model) -> (batch, seq_len * d_model)
        x = x.reshape(batch_size, -1)
        
        # Project: (batch, seq_len * d_model) -> (batch, pred_len * c_out)
        x = self.net(x)
        
        # Reshape: (batch, pred_len * c_out) -> (batch, pred_len, c_out)
        x = x.reshape(batch_size, self.pred_len, self.c_out)
        
        return x
