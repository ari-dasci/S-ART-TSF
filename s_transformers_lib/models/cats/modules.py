"""Modules for CATS: GEGLU, QueryAdaptiveMasking, DummyEmbedding, Projection."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GEGLU(nn.Module):
    """Gated Linear Unit with GELU activation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Split the last dimension in two halves and gate the first with GELU of the second.

        Args:
            x: Input ``(..., 2 * d)``.

        Returns:
            Output ``(..., d)``.
        """
        x, gate = x.chunk(2, dim=-1)
        return x * F.gelu(gate)


class QueryAdaptiveMasking(nn.Module):
    """Position-aware stochastic dropout that increases linearly.

    Dropout probability grows from ``start_prob`` to ``end_prob`` along
    the specified dimension.
    """

    def __init__(self, dim: int = 1, start_prob: float = 0.1, end_prob: float = 0.5) -> None:
        """Store the masking schedule.

        Args:
            dim: Axis of the queries.
            start_prob: Drop probability of the first query.
            end_prob: Drop probability of the last query (linear in between).
        """
        super().__init__()
        self.dim = dim
        self.start_prob = start_prob
        self.end_prob = end_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Drop whole queries with a probability that grows along ``dim`` (training only).

        Args:
            x: Input with the queries along ``dim``.

        Returns:
            ``x`` with dropped queries zeroed (no rescaling); unchanged in eval mode.
        """
        if not self.training:
            return x
        size = x.shape[self.dim]
        shape = [-1 if i == self.dim else 1 for i in range(x.dim())]
        dropout_prob = torch.linspace(
            self.start_prob, self.end_prob, steps=size, device=x.device
        ).view(shape)
        mask = torch.bernoulli(1.0 - dropout_prob).expand_as(x)
        return x * mask


class DummyEmbedding(nn.Module):
    """Patch projection + learnable dummy queries + positional encoding."""

    def __init__(
        self,
        c_in: int,
        seq_patch_num: int,
        patch_len: int,
        pred_patch_num: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        dropout: float,
        independence: bool,
        **kwargs,
    ) -> None:
        """Create the patch projection, the learnable forecast queries and the positional encoding.

        Args:
            c_in: Number of channels.
            seq_patch_num: Number of input patches.
            patch_len: Patch length.
            pred_patch_num: Number of forecast patches.
            d_model: Model width.
            n_heads: Unused here (kept for a uniform signature).
            n_layers: Unused here.
            d_ff: Unused here.
            dropout: Dropout on the patch embeddings.
            independence: Share the queries across channels (``True``) or learn one set per channel.
            **kwargs: Ignored.
        """
        super().__init__()

        # Patch → d_model
        self.W_P = nn.Linear(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.independence = independence

        # Learnable dummy queries
        if independence:
            self.dummies = nn.Parameter(0.5 * torch.randn(pred_patch_num, patch_len))
        else:
            self.dummies = nn.Parameter(0.5 * torch.randn(c_in, pred_patch_num, patch_len))

        # Positional encoding for sequence patches
        self.PE = nn.Parameter(0.04 * torch.rand(seq_patch_num, d_model) - 0.02)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: ``(B, n_vars, seq_patch_num, patch_len)``

        Returns:
            seq_patch, pred_patch
        """
        bs = x.shape[0]
        n_vars = x.shape[1]

        # Project patches
        x = self.W_P(x) + self.PE  # (B, n_vars, seq_patch_num, d_model)
        x = x.reshape(bs * n_vars, x.shape[2], x.shape[3])
        seq_patch = self.dropout(x)

        # Dummy queries
        dummies = self.W_P(self.dummies)
        if self.independence:
            pred_patch = dummies.unsqueeze(0).repeat(bs * n_vars, 1, 1)
        else:
            pred_patch = dummies.unsqueeze(0).repeat(bs, 1, 1, 1)
            pred_patch = pred_patch.reshape(bs * n_vars, pred_patch.shape[2], pred_patch.shape[3])

        return seq_patch, pred_patch


class Projection(nn.Module):
    """Project d_model back to patch_len, then flatten to pred_len."""

    def __init__(self, d_model: int, patch_len: int) -> None:
        """Create the projection back to patch values.

        Args:
            d_model: Model width.
            patch_len: Patch length.
        """
        super().__init__()
        self.linear = nn.Linear(d_model, patch_len)
        self.flatten = nn.Flatten(start_dim=-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project every query to a patch and concatenate the patches.

        Args:
            x: Queries ``(..., pred_patch_num, d_model)``.

        Returns:
            Tensor ``(..., pred_patch_num * patch_len)``.
        """
        x = self.linear(x)
        return self.flatten(x)
