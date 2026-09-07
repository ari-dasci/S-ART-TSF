"""
Encoder and Decoder layers for Pyraformer model.

Includes:
- PyramidalAttention: Pyramidal (multi-scale) attention mechanism
- EncoderLayer: Encoder layer with multi-head attention and FFN
- DecoderLayer: Decoder layer similar to encoder
- Bottleneck_Construct: Convolution cross-scale connection module

Reference: https://github.com/ant-research/Pyraformer (ICLR 2022)
"""

import math
import torch
import torch.nn as nn
from typing import Optional
from .attention import (
    MultiHeadAttention, PositionwiseFeedForward, ScaledDotProductAttention
)


def get_mask(input_size: int, window_size: list, inner_size: int, device: torch.device) -> tuple:
    """
    Generate attention mask for Pyramidal Attention (PAM-Naive).
    
    Creates a multi-scale attention mask with intra-scale and inter-scale connections.
    """
    all_size = []
    all_size.append(input_size)
    
    for i in range(len(window_size)):
        layer_size = math.floor(all_size[i] / window_size[i])
        all_size.append(layer_size)
    
    seq_length = sum(all_size)
    mask = torch.zeros(seq_length, seq_length, device=device)
    
    # Intra-scale attention mask
    inner_window = inner_size // 2
    for layer_idx in range(len(all_size)):
        start = sum(all_size[:layer_idx])
        for i in range(start, start + all_size[layer_idx]):
            left_side = max(i - inner_window, start)
            right_side = min(i + inner_window + 1, start + all_size[layer_idx])
            mask[i, left_side:right_side] = 1
    
    # Inter-scale attention mask
    for layer_idx in range(1, len(all_size)):
        start = sum(all_size[:layer_idx])
        for i in range(start, start + all_size[layer_idx]):
            left_side = (start - all_size[layer_idx - 1]) + (i - start) * window_size[layer_idx - 1]
            if i == (start + all_size[layer_idx] - 1):
                right_side = start
            else:
                right_side = (start - all_size[layer_idx - 1]) + (i - start + 1) * window_size[layer_idx - 1]
            mask[i, left_side:right_side] = 1
            mask[left_side:right_side, i] = 1
    
    mask = (1 - mask).bool()
    
    return mask, all_size


def refer_points(all_sizes: list, window_size: list, device: torch.device) -> torch.Tensor:
    """Create reference points for gathering features from pyramid."""
    input_size = all_sizes[0]
    indexes = torch.zeros(input_size, len(all_sizes), device=device)
    
    for i in range(input_size):
        indexes[i][0] = i
        former_index = i
        for j in range(1, len(all_sizes)):
            start = sum(all_sizes[:j])
            inner_layer_idx = former_index - (start - all_sizes[j - 1])
            former_index = start + min(inner_layer_idx // window_size[j - 1], all_sizes[j] - 1)
            indexes[i][j] = former_index
    
    indexes = indexes.unsqueeze(0).unsqueeze(3)
    return indexes.long()


class PyramidalAttention(nn.Module):
    """
    Pyramidal (multi-scale) attention mechanism.
    
    Operates on a pyramid of feature representations at different scales,
    enabling efficient long-range attention with lower complexity.
    """
    
    def __init__(self, n_head: int, d_model: int, d_k: int, d_v: int,
                 dropout: float = 0.1, normalize_before: bool = True,
                 mask: Optional[torch.Tensor] = None, all_sizes: Optional[list] = None,
                 indexes: Optional[torch.Tensor] = None):
        """
        Args:
            n_head: Number of attention heads
            d_model: Model dimension
            d_k: Key dimension per head
            d_v: Value dimension per head
            dropout: Dropout probability
            normalize_before: Apply layer norm before attention
            mask: Pre-computed attention mask
            all_sizes: Sizes of each pyramid level
            indexes: Reference point indexes
        """
        super().__init__()
        
        self.normalize_before = normalize_before
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        self.all_sizes = all_sizes
        self.indexes = indexes
        self.mask = mask
        
        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        nn.init.xavier_uniform_(self.w_qs.weight)
        nn.init.xavier_uniform_(self.w_ks.weight)
        nn.init.xavier_uniform_(self.w_vs.weight)
        
        self.fc = nn.Linear(d_v * n_head, d_model)
        nn.init.xavier_uniform_(self.fc.weight)
        
        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5, attn_dropout=dropout)
        
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout_attn = nn.Dropout(dropout)
        self.dropout_fc = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, slf_attn_mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Args:
            x: Input (batch, total_seq_len, d_model) - concatenated pyramid
            slf_attn_mask: Optional self-attention mask
            
        Returns:
            output: Attention output
            attn: Attention weights
        """
        residual = x
        batch_size, seq_len, _ = x.size()
        
        q = x
        if self.normalize_before:
            q = self.layer_norm(q)
        
        # Standard multi-head attention on pyramid
        q = self.w_qs(q).view(batch_size, seq_len, self.n_head, self.d_k)
        k = self.w_ks(x).view(batch_size, seq_len, self.n_head, self.d_k)
        v = self.w_vs(x).view(batch_size, seq_len, self.n_head, self.d_v)
        
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        if slf_attn_mask is not None:
            if len(slf_attn_mask.size()) == 3:
                slf_attn_mask = slf_attn_mask.unsqueeze(1)
        
        output, attn = self.attention(q, k, v, mask=slf_attn_mask)
        
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        output = self.dropout_fc(self.fc(output))
        output += residual
        
        if not self.normalize_before:
            output = self.layer_norm(output)
        
        return output, attn


class EncoderLayer(nn.Module):
    """Encoder layer with pyramidal attention."""
    
    def __init__(self, d_model: int, d_inner: int, n_head: int, d_k: int, d_v: int,
                 dropout: float = 0.1, normalize_before: bool = True,
                 mask: Optional[torch.Tensor] = None, all_sizes: Optional[list] = None,
                 indexes: Optional[torch.Tensor] = None):
        """
        Args:
            d_model: Model dimension
            d_inner: Feed-forward inner dimension
            n_head: Number of attention heads
            d_k: Key dimension per head
            d_v: Value dimension per head
            dropout: Dropout probability
            normalize_before: Apply layer norm before attention
            mask: Attention mask for pyramidal attention
            all_sizes: Sizes of pyramid levels
            indexes: Reference point indexes
        """
        super().__init__()
        
        self.self_attn = PyramidalAttention(
            n_head, d_model, d_k, d_v, dropout=dropout,
            normalize_before=normalize_before, mask=mask,
            all_sizes=all_sizes, indexes=indexes
        )
        
        self.pos_ffn = PositionwiseFeedForward(
            d_model, d_inner, dropout=dropout, normalize_before=normalize_before
        )
    
    def forward(self, enc_input: torch.Tensor, slf_attn_mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Args:
            enc_input: Input (batch, seq_len, d_model)
            slf_attn_mask: Self-attention mask
            
        Returns:
            enc_output: Encoder output
            enc_attn: Attention weights
        """
        enc_output, enc_attn = self.self_attn(enc_input, slf_attn_mask=slf_attn_mask)
        enc_output = self.pos_ffn(enc_output)
        
        return enc_output, enc_attn


class DecoderLayer(nn.Module):
    """Decoder layer with cross-attention and FFN."""
    
    def __init__(self, d_model: int, d_inner: int, n_head: int, d_k: int, d_v: int,
                 dropout: float = 0.1, normalize_before: bool = True):
        """
        Args:
            d_model: Model dimension
            d_inner: Feed-forward inner dimension
            n_head: Number of attention heads
            d_k: Key dimension per head
            d_v: Value dimension per head
            dropout: Dropout probability
            normalize_before: Apply layer norm before attention
        """
        super().__init__()
        
        self.self_attn = MultiHeadAttention(
            n_head, d_model, d_k, d_v, dropout=dropout, normalize_before=normalize_before
        )
        
        self.pos_ffn = PositionwiseFeedForward(
            d_model, d_inner, dropout=dropout, normalize_before=normalize_before
        )
    
    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                slf_attn_mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Args:
            Q: Query (decoder input)
            K: Key (encoder output)
            V: Value (encoder output)
            slf_attn_mask: Self-attention mask
            
        Returns:
            dec_output: Decoder output
            dec_attn: Attention weights
        """
        dec_output, dec_attn = self.self_attn(Q, K, V, mask=slf_attn_mask)
        dec_output = self.pos_ffn(dec_output)
        
        return dec_output, dec_attn


class Bottleneck_Construct(nn.Module):
    """Bottleneck convolution module for cross-scale connections."""
    
    def __init__(self, d_model: int, window_size: list, d_bottleneck: int):
        """
        Args:
            d_model: Model dimension
            window_size: Window sizes for each pyramid level
            d_bottleneck: Bottleneck dimension
        """
        super().__init__()
        
        self.down = nn.Linear(d_model, d_bottleneck)
        self.up = nn.Linear(d_bottleneck, d_model)
        
        if not isinstance(window_size, list):
            window_size = [window_size]
        
        self.conv_layers = nn.ModuleList([
            self._make_conv_layer(d_bottleneck, ws)
            for ws in window_size
        ])
        
        self.norm = nn.LayerNorm(d_model)
    
    def _make_conv_layer(self, c_in: int, window_size: int) -> nn.Module:
        """Create a convolutional downsampling layer."""
        return nn.Sequential(
            nn.Conv1d(in_channels=c_in, out_channels=c_in,
                     kernel_size=window_size, stride=window_size),
            nn.GroupNorm(1, c_in),
            nn.ELU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input (batch, seq_len, d_model)
            
        Returns:
            Multi-scale representation (batch, total_lengths, d_model)
        """
        # Down-project
        x = self.down(x)  # (batch, seq_len, d_bottleneck)

        all_inputs = []
        x_perm = x.permute(0, 2, 1)  # (batch, d_bottleneck, seq_len)
        all_inputs.append(x_perm)

        # Apply conv layers; stop if input is shorter than kernel
        for layer in self.conv_layers:
            kernel_size = layer[0].kernel_size[0]
            if x_perm.size(2) < kernel_size:
                break
            x_perm = layer(x_perm)
            all_inputs.append(x_perm)
        
        # Concatenate all scales
        all_inputs = torch.cat(all_inputs, dim=2)  # (batch, d_bottleneck, total)
        all_inputs = all_inputs.transpose(1, 2)  # (batch, total, d_bottleneck)
        
        # Up-project
        all_inputs = self.up(all_inputs)  # (batch, total, d_model)
        all_inputs = self.norm(all_inputs)
        
        return all_inputs
