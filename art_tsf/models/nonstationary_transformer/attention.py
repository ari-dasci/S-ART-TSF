"""De-stationary Attention for Non-stationary Transformer.

The key innovation:  ``scores = Q K^T * τ + δ``  where τ (tau) and δ
(delta) are learned *de-stationary factors* that restore non-stationary
information removed by input normalisation.

Implementation uses ``torch.nn.functional.scaled_dot_product_attention``
(FlashAttention backend) by absorbing τ into Q and K via √τ scaling,
and passing δ · scale as the additive ``attn_mask``.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DSAttention(nn.Module):
    """De-stationary Attention (SDPA-compatible).

    Args:
        mask_flag: If ``True``, apply causal masking (decoder self-attention).
        scale: Optional manual scaling factor.  Defaults to ``1 / √d_k``.
        attention_dropout: Dropout probability on attention weights.
        output_attention: Kept for API compatibility (SDPA does not expose
            attention weights efficiently).
    """

    def __init__(
        self,
        mask_flag: bool = False,
        scale: Optional[float] = None,
        attention_dropout: float = 0.1,
        output_attention: bool = False,
    ) -> None:
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout_p = attention_dropout

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        """
        Args:
            queries: (B, L, H, D)
            keys:    (B, S, H, D)
            values:  (B, S, H, D)
            tau:     (B, 1)  positive rescaling factor (after exp).
            delta:   (B, S)  additive shifting factor.

        Returns:
            output: (B, L, H, D)
            attn:   ``None`` (SDPA does not return weights).
        """
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1.0 / math.sqrt(E)

        # Transpose to (B, H, L/S, D) for SDPA
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # --- De-stationary rescaling via √τ ----------------------------------
        if tau is not None:
            # tau: (B, 1) → (B, 1, 1, 1)
            sqrt_tau = torch.sqrt(tau.unsqueeze(1).unsqueeze(1))
            queries = queries * sqrt_tau
            keys = keys * sqrt_tau

        # --- Build attention mask ---------------------------------------------
        attn_mask: Optional[torch.Tensor] = None
        is_causal = False

        if delta is not None:
            # delta: (B, S) → (B, 1, 1, S)
            attn_mask = delta.unsqueeze(1).unsqueeze(1) * scale

        if self.mask_flag:
            if attn_mask is not None:
                # Combine delta mask with causal mask
                causal = torch.triu(
                    torch.full(
                        (L, S),
                        float("-inf"),
                        device=queries.device,
                        dtype=queries.dtype,
                    ),
                    diagonal=1,
                )
                attn_mask = attn_mask + causal
            else:
                is_causal = True

        # --- SDPA call --------------------------------------------------------
        output = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal,
            scale=scale,
        )

        # (B, H, L, D) → (B, L, H, D)
        output = output.transpose(1, 2).contiguous()

        return output, None


class AttentionLayer(nn.Module):
    """Projection wrapper around any inner attention mechanism.

    Projects Q, K, V to multi-head space, runs inner attention, and
    projects back.
    """

    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        n_heads: int,
        d_keys: Optional[int] = None,
        d_values: Optional[int] = None,
    ) -> None:
        """Wrap an inner attention with Q, K, V and output projections.

        Args:
            attention: Inner attention (for example :class:`DSAttention`).
            d_model: Model width.
            n_heads: Number of heads.
            d_keys: Width per head of queries and keys (default ``d_model // n_heads``).
            d_values: Width per head of values (default ``d_model // n_heads``).
        """
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        """
        Args:
            queries: (B, L, d_model)
            keys:    (B, S, d_model)
            values:  (B, S, d_model)
            tau:     (B, 1)
            delta:   (B, S)

        Returns:
            output: (B, L, d_model)
            attn:   ``None``
        """
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(queries, keys, values, tau=tau, delta=delta)
        out = out.view(B, L, -1)

        return self.out_projection(out), attn
