"""Encoder components for the Reformer model.

Implements:
  - ChunkedFeedForward  – memory-efficient chunked FFN
  - ReversibleBlock      – two-stream RevNet-style block
  - StandardBlock        – conventional pre-norm Transformer block
  - ReformerEncoder      – stacks blocks with optional reversibility
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class ChunkedFeedForward(nn.Module):
    """Position-wise feed-forward network with optional chunking.

    When ``chunk_size > 0`` and the model is in training mode the
    sequence dimension is split into chunks that are processed one at
    a time, trading compute for memory.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = 'gelu',
        chunk_size: int = 0,
    ):
        """Create the two linear layers.

        Args:
            d_model: Model width.
            d_ff: Hidden width.
            dropout: Dropout probability.
            activation: ``"gelu"`` or anything else for ReLU.
            chunk_size: Process the sequence in chunks of this length during training (0 = no chunking).
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = F.gelu if activation == 'gelu' else F.relu
        self.chunk_size = chunk_size

    def _ff(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ``linear2(dropout(activation(linear1(x))))``."""
        return self.linear2(self.dropout(self.act(self.linear1(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Feed-forward over the sequence, in chunks along time when training with ``chunk_size > 0``.

        Args:
            x: Input ``(B, L, d_model)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        if self.chunk_size <= 0 or not self.training:
            return self._ff(x)
        return torch.cat(
            [self._ff(c) for c in x.split(self.chunk_size, dim=1)],
            dim=1,
        )


class ReversibleBlock(nn.Module):
    """Reversible residual block (RevNet, Gomez et al. 2017).

    Two streams ``(x1, x2)`` are updated as::

        y1 = x1 + Attention(LayerNorm(x2))
        y2 = x2 + FeedForward(LayerNorm(y1))

    During back-propagation activations can be recomputed from outputs,
    so only *one* copy of activations needs to be stored regardless of
    the number of layers.
    """

    def __init__(
        self,
        attention: nn.Module,
        feed_forward: nn.Module,
        d_model: int,
        dropout: float = 0.1,
    ):
        """Create the norms and dropouts of a reversible block.

        Args:
            attention: Attention sub-layer (``F``).
            feed_forward: Feed-forward sub-layer (``G``).
            d_model: Model width.
            dropout: Dropout probability.
        """
        super().__init__()
        self.attn = attention
        self.ff = feed_forward
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
    ) -> tuple:
        """Reversible residual step: ``y1 = x1 + F(x2)``, ``y2 = x2 + G(y1)``.

        Args:
            x1: First stream ``(B, L, d_model)``.
            x2: Second stream ``(B, L, d_model)``.

        Returns:
            ``(y1, y2)``.
        """
        y1 = x1 + self.drop1(self.attn(self.norm1(x2)))
        y2 = x2 + self.drop2(self.ff(self.norm2(y1)))
        return y1, y2


class StandardBlock(nn.Module):
    """Standard pre-norm Transformer encoder block (single stream)."""

    def __init__(
        self,
        attention: nn.Module,
        feed_forward: nn.Module,
        d_model: int,
        dropout: float = 0.1,
    ):
        """Create the norms and dropouts of a pre-norm residual block.

        Args:
            attention: Attention sub-layer.
            feed_forward: Feed-forward sub-layer.
            d_model: Model width.
            dropout: Dropout probability.
        """
        super().__init__()
        self.attn = attention
        self.ff = feed_forward
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pre-norm residual attention and feed-forward.

        Args:
            x: Input ``(B, L, d_model)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        x = x + self.drop1(self.attn(self.norm1(x)))
        x = x + self.drop2(self.ff(self.norm2(x)))
        return x


class ReformerEncoder(nn.Module):
    """Reformer encoder – stacks reversible **or** standard blocks.

    In reversible mode the input is duplicated into two streams,
    processed through :class:`ReversibleBlock` layers, and the two
    streams are averaged (``_XYAvg`` in the reference implementation).
    """

    def __init__(
        self,
        blocks: list,
        d_model: int,
        use_reversible: bool = True,
        use_gradient_checkpointing: bool = False,
    ):
        """Store the blocks and create the final norm.

        Args:
            blocks: :class:`ReversibleBlock` or :class:`StandardBlock` instances.
            d_model: Model width.
            use_reversible: Run the blocks on two streams (reversible residuals).
            use_gradient_checkpointing: Recompute each block in the backward pass.
        """
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(d_model)
        self.use_reversible = use_reversible
        self.use_gradient_checkpointing = use_gradient_checkpointing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run every block, then the final norm.

        Args:
            x: Input ``(B, L, d_model)``.

        Returns:
            Tensor ``(B, L, d_model)``; in reversible mode, the mean of the two streams.
        """
        if self.use_reversible:
            x1, x2 = x, x.clone()
            for blk in self.blocks:
                if self.use_gradient_checkpointing and self.training:
                    x1, x2 = checkpoint(blk, x1, x2, use_reentrant=False)
                else:
                    x1, x2 = blk(x1, x2)
            x = (x1 + x2) * 0.5
        else:
            for blk in self.blocks:
                if self.use_gradient_checkpointing and self.training:
                    x = checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)
        return self.norm(x)
