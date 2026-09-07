"""
Attention mechanisms for Pyraformer model.

Includes:
- MultiHeadAttention: Standard multi-head scaled dot-product attention
- PyramidalAttention: Low-complexity pyramidal attention with multi-scale aggregation

Reference: https://github.com/ant-research/Pyraformer (ICLR 2022)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention."""
    
    def __init__(self, temperature: float, attn_dropout: float = 0.1):
        """
        Args:
            temperature: Scaling factor (typically sqrt(d_k))
            attn_dropout: Dropout probability for attention weights
        """
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
    
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                mask: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: Query tensor (batch, seq_len, n_head, d_k)
            k: Key tensor (batch, seq_len, n_head, d_k)
            v: Value tensor (batch, seq_len, n_head, d_v)
            mask: Attention mask
            
        Returns:
            outputs: Attention output values
            attn: Attention weights
        """
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))
        
        if mask is not None:
            attn = attn.masked_fill(mask, -1e9)
        
        attn = self.dropout(F.softmax(attn, dim=-1))
        outputs = torch.matmul(attn, v)
        
        return outputs, attn


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention module."""
    
    def __init__(self, n_head: int, d_model: int, d_k: int, d_v: int, 
                 dropout: float = 0.1, normalize_before: bool = True):
        """
        Args:
            n_head: Number of attention heads
            d_model: Model dimension
            d_k: Dimension per head for key/query
            d_v: Dimension per head for values
            dropout: Dropout probability
            normalize_before: Apply layer norm before attention
        """
        super().__init__()
        
        self.normalize_before = normalize_before
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        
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
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                mask: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: Query tensor (batch, len_q, d_model)
            k: Key tensor (batch, len_k, d_model)
            v: Value tensor (batch, len_v, d_model)
            mask: Attention mask
            
        Returns:
            output: Attention output
            attn: Attention weights
        """
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)
        
        residual = q
        if self.normalize_before:
            q = self.layer_norm(q)
        
        # Project and split heads
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)
        
        # Transpose for attention: (batch, n_head, len, d)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        if mask is not None:
            if len(mask.size()) == 3:
                mask = mask.unsqueeze(1)  # For head axis broadcasting
        
        output, attn = self.attention(q, k, v, mask=mask)
        
        # Transpose back and reshape
        output = output.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        output = self.dropout(self.fc(output))
        output += residual
        
        if not self.normalize_before:
            output = self.layer_norm(output)
        
        return output, attn


class PositionwiseFeedForward(nn.Module):
    """Two-layer position-wise feed-forward neural network."""
    
    def __init__(self, d_in: int, d_hid: int, dropout: float = 0.1, normalize_before: bool = True):
        """
        Args:
            d_in: Input dimension
            d_hid: Hidden dimension
            dropout: Dropout probability
            normalize_before: Apply layer norm before FFN
        """
        super().__init__()
        
        self.normalize_before = normalize_before
        
        self.w_1 = nn.Linear(d_in, d_hid)
        self.w_2 = nn.Linear(d_hid, d_in)
        
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, d_in)
            
        Returns:
            output: FFN output
        """
        residual = x
        if self.normalize_before:
            x = self.layer_norm(x)
        
        x = F.gelu(self.w_1(x))
        x = self.dropout(x)
        x = self.w_2(x)
        x = self.dropout(x)
        x = x + residual
        
        if not self.normalize_before:
            x = self.layer_norm(x)
        
        return x
