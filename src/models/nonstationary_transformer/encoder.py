"""Encoder components for Non-stationary Transformer."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EncoderLayer(nn.Module):
    """Single encoder layer with DSAttention + FFN."""

    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(
        self,
        x: torch.Tensor,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        new_x, attn = self.attention(x, x, x, tau=tau, delta=delta)
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn


class Encoder(nn.Module):
    """Stack of encoder layers with optional final LayerNorm."""

    def __init__(
        self,
        attn_layers: List[EncoderLayer],
        norm_layer: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(
        self,
        x: torch.Tensor,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List]:
        attns: List = []
        for layer in self.attn_layers:
            x, attn = layer(x, tau=tau, delta=delta)
            attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns
