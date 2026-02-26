"""Encoder layers for Informer model"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLayer(nn.Module):
    """Convolutional downsampling layer"""
    
    def __init__(self, c_in: int):
        """Initialize convolutional downsampling layer.

        Args:
            c_in: Number of input (and output) channels.
        """
        super().__init__()
        
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.downConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=c_in,
            kernel_size=3,
            padding=padding,
            padding_mode='circular'
        )
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            Downsampled tensor: (batch, seq_len//2, d_model)
        """
        x = self.downConv(x.permute(0, 2, 1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.maxPool(x)
        x = x.transpose(1, 2)
        return x


class EncoderLayer(nn.Module):
    """Single encoder layer with attention and feed-forward"""
    
    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        d_ff: int = None,
        dropout: float = 0.1,
        activation: str = "relu"
    ):
        """Initialize encoder layer.

        Args:
            attention: Attention module.
            d_model: Model dimensionality.
            d_ff: Feed-forward hidden dimension (default: ``4 * d_model``).
            dropout: Dropout rate.
            activation: Activation function name (``'relu'`` or ``'gelu'``).
        """
        super().__init__()
        
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(
            in_channels=d_model, 
            out_channels=d_ff, 
            kernel_size=1
        )
        self.conv2 = nn.Conv1d(
            in_channels=d_ff, 
            out_channels=d_model, 
            kernel_size=1
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        """
        Args:
            x: (batch, seq_len, d_model)
            attn_mask: Attention mask
        Returns:
            output: (batch, seq_len, d_model)
            attention: Attention weights
        """
        # Attention
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)
        x = self.norm1(x)

        # Feed-forward
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn


class Encoder(nn.Module):
    """Encoder with multiple layers"""
    
    def __init__(
        self,
        attn_layers: list,
        conv_layers: list = None,
        norm_layer: nn.Module = None
    ):
        """Initialize encoder with optional distillation.

        Args:
            attn_layers: List of :class:`EncoderLayer` instances.
            conv_layers: Optional list of :class:`ConvLayer` instances for distillation.
            norm_layer: Optional normalization layer.
        """
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = (
            nn.ModuleList(conv_layers) if conv_layers is not None else None
        )
        self.norm = norm_layer

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        """
        Args:
            x: (batch, seq_len, d_model)
            attn_mask: Attention mask
        Returns:
            output: (batch, seq_len, d_model)
            attentions: List of attention weights
        """
        attns = []
        
        if self.conv_layers is not None:
            # Distilling encoder: alternate between attention and conv layers
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                x, attn = attn_layer(x, attn_mask=attn_mask)
                x = conv_layer(x)
                attns.append(attn)
            
            # Apply attention to last layer
            x, attn = self.attn_layers[-1](x, attn_mask=attn_mask)
            attns.append(attn)
        else:
            # Standard encoder: apply only attention layers
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


class EncoderStack(nn.Module):
    """Stack of encoders for InformerStack"""
    
    def __init__(self, encoders: list, inp_lens: list):
        """Initialize encoder stack for InformerStack.

        Args:
            encoders: List of :class:`Encoder` instances.
            inp_lens: Input length indices for each encoder.
        """
        super().__init__()
        self.encoders = nn.ModuleList(encoders)
        self.inp_lens = inp_lens

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        """
        Args:
            x: (batch, seq_len, d_model)
            attn_mask: Attention mask
        Returns:
            output: (batch, total_output_len, d_model)
            attentions: List of attention weights from each encoder
        """
        x_stack = []
        attns = []
        
        for i_len, encoder in zip(self.inp_lens, self.encoders):
            # Select appropriate input length
            inp_len = x.shape[1] // (2 ** i_len)
            x_s, attn = encoder(x[:, -inp_len:, :], attn_mask=attn_mask)
            x_stack.append(x_s)
            attns.append(attn)
        
        # Concatenate outputs from all encoders
        x_stack = torch.cat(x_stack, -2)

        return x_stack, attns
