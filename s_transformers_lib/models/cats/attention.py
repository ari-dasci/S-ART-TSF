"""Multi-head cross-attention for CATS."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiheadCrossAttention(nn.Module):
    """Cross-attention with optional residual score accumulation.

    Queries come from prediction patches; keys and values from historical
    patches.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        res_attention: bool = False,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        qkv_bias: bool = True,
    ) -> None:
        """Create the Q, K, V and output projections.

        Args:
            d_model: Model width (must be divisible by ``n_heads``).
            n_heads: Number of heads.
            res_attention: Also return the raw scores, to be added to the next layer's.
            attn_dropout: Dropout on the attention weights.
            proj_dropout: Dropout after the output projection.
            qkv_bias: Use biases in the Q, K, V projections.
        """
        super().__init__()
        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )
        self.d_h = d_model // n_heads
        self.scale = self.d_h ** -0.5
        self.n_heads = n_heads
        self.res_attention = res_attention

        self.W_Q = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.W_K = nn.Linear(d_model, d_model, bias=qkv_bias)
        self.W_V = nn.Linear(d_model, d_model, bias=qkv_bias)

        self.attn_dropout = nn.Dropout(attn_dropout)
        self.to_out = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Dropout(proj_dropout),
        )

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        prev: torch.Tensor | None = None,
    ):
        """
        Args:
            Q: ``(B, P, D)`` — prediction patches
            K: ``(B, S, D)`` — historical patches (keys)
            V: ``(B, S, D)`` — historical patches (values)
            prev: optional previous attention scores for residual accumulation

        Returns:
            output ``(B, P, D)``, attn_weights, [scores if res_attention]
        """
        bs = Q.size(0)
        q_s = self.W_Q(Q).view(bs, -1, self.n_heads, self.d_h)
        k_s = self.W_K(K).view(bs, -1, self.n_heads, self.d_h)
        v_s = self.W_V(V).view(bs, -1, self.n_heads, self.d_h)

        attn_scores = torch.einsum("bphd,bshd->bphs", q_s, k_s) * self.scale

        if prev is not None:
            attn_scores = attn_scores + prev

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        output = torch.einsum("bphs,bshd->bphd", attn_weights, v_s)
        output = output.contiguous().view(bs, -1, self.n_heads * self.d_h)
        output = self.to_out(output)

        if self.res_attention:
            return output, attn_weights, attn_scores
        return output, attn_weights
