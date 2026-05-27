"""Decoder blocks for Lag-Llama."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import CausalSelfAttention, RMSNorm


class LagLlamaMLP(nn.Module):
    """SwiGLU MLP used by decoder-only Transformer blocks."""

    def __init__(self, d_model: int, multiple_of: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int((4 * d_model) * 2 / 3)
        hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(d_model, hidden)
        self.w3 = nn.Linear(d_model, hidden)
        self.w2 = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x)))


class LagLlamaBlock(nn.Module):
    """Pre-norm decoder block with causal attention and SwiGLU feedforward."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        dropout: float = 0.0,
        multiple_of: int = 256,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_head=n_head,
            dropout=dropout,
            use_rope=use_rope,
            rope_theta=rope_theta,
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = LagLlamaMLP(d_model=d_model, multiple_of=multiple_of, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
