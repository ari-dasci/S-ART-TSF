"""Encoder components for the TimeXer model.

Each ``TimeXerEncoderLayer`` has:
- **Self-attention** on endogenous patch tokens (including the global token).
- **Cross-attention** where the global token queries the exogenous tokens.
- **Feed-forward network** (Conv1d-based, as in the reference implementation).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .attention import AttentionLayer


class TimeXerEncoderLayer(nn.Module):
    """
    Single TimeXer encoder layer.

    Architecture per layer:
    1. Self-attention over all endogenous tokens (patches + global).
    2. Extract the global token, cross-attend to exogenous tokens,
       then replace the global token with the updated representation.
    3. Feed-forward network with residual connection.
    """

    def __init__(self, d_model: int, n_heads: int,
                 d_ff: int | None = None, dropout: float = 0.1,
                 activation: str = "relu"):
        """Create self-attention over the endogenous tokens, cross-attention to the exogenous tokens and the feed-forward.

        Args:
            d_model: Model width.
            n_heads: Number of heads.
            d_ff: Feed-forward width (default ``4 * d_model``).
            dropout: Dropout probability.
            activation: ``"relu"`` or anything else for GELU.
        """
        super().__init__()
        d_ff = d_ff or 4 * d_model

        self.self_attention = AttentionLayer(d_model, n_heads, dropout)
        self.cross_attention = AttentionLayer(d_model, n_heads, dropout)

        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: torch.Tensor,
                cross: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:     (B * n_en_vars, patch_num + 1, d_model)
                   – endogenous tokens (patches + global).
            cross: (B, n_ex_tokens, d_model)
                   – exogenous tokens (variate-level).
        Returns:
            (B * n_en_vars, patch_num + 1, d_model)
        """
        B_cross, _, D = cross.shape

        # --- 1. Self-attention on endogenous ---
        x = x + self.dropout(self.self_attention(x, x, x))
        x = self.norm1(x)

        # --- 2. Cross-attention: global token → exogenous ---
        # Extract global token (last position) per (batch*var)
        x_glb_ori = x[:, -1:, :]                         # (B*V, 1, D)
        # Reshape to (B, V, D) so cross-attention operates at batch level
        x_glb = x_glb_ori.reshape(B_cross, -1, D)        # (B, V, D)

        x_glb_attn = self.dropout(
            self.cross_attention(x_glb, cross, cross)     # (B, V, D)
        )
        # Reshape back to (B*V, 1, D)
        x_glb_attn = x_glb_attn.reshape(
            x_glb_attn.shape[0] * x_glb_attn.shape[1], 1, D
        )
        x_glb = x_glb_ori + x_glb_attn
        x_glb = self.norm2(x_glb)

        # Replace global token
        x = torch.cat([x[:, :-1, :], x_glb], dim=1)

        # --- 3. Feed-forward network ---
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class TimeXerEncoder(nn.Module):
    """Stack of ``TimeXerEncoderLayer`` modules with final LayerNorm."""

    def __init__(self, layers: list[TimeXerEncoderLayer],
                 d_model: int,
                 use_gradient_checkpointing: bool = False):
        """Store the layers and create the final norm.

        Args:
            layers: Encoder layers.
            d_model: Model width.
            use_gradient_checkpointing: Recompute each layer in the backward pass.
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(d_model)
        self.use_gradient_checkpointing = use_gradient_checkpointing

    def forward(self, x: torch.Tensor,
                cross: torch.Tensor) -> torch.Tensor:
        """Run every layer, then the final norm.

        Args:
            x: Endogenous tokens ``(B * n_vars, n_tokens, d_model)``.
            cross: Exogenous tokens ``(B, n_exogenous_tokens, d_model)`` (one per exogenous
                series and time feature).

        Returns:
            Tensor with the shape of ``x``.
        """
        for layer in self.layers:
            if self.use_gradient_checkpointing and self.training:
                x = checkpoint(layer, x, cross, use_reentrant=False)
            else:
                x = layer(x, cross)
        return self.norm(x)
