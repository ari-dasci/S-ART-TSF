"""Attention components for Lag-Llama."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root mean square normalization used in decoder-only LLM blocks."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query/key tensors with shape (B, H, T, D)."""
    _, _, t, d = q.shape
    if d % 2 != 0:
        return q, k

    pos = torch.arange(t, device=q.device, dtype=q.dtype)
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=q.device, dtype=q.dtype) / d))
    freqs = torch.outer(pos, inv_freq)
    sin = freqs.sin()[None, None, :, :]
    cos = freqs.cos()[None, None, :, :]

    q_even = q[..., ::2]
    q_odd = q[..., 1::2]
    k_even = k[..., ::2]
    k_odd = k[..., 1::2]

    q_rot = torch.stack((q_even * cos - q_odd * sin, q_even * sin + q_odd * cos), dim=-1).flatten(-2)
    k_rot = torch.stack((k_even * cos - k_odd * sin, k_even * sin + k_odd * cos), dim=-1).flatten(-2)
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using native scaled dot-product attention."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        dropout: float,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")

        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.use_rope = use_rope
        self.rope_theta = rope_theta

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q, k = apply_rotary_pos_emb(q, k, theta=self.rope_theta)

        attn = torch.nn.functional.scaled_dot_product_attention(  # pyright: ignore[reportCallIssue]
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=True,
        )

        out = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)
