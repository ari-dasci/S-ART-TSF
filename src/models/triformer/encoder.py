"""Encoder layer for Triformer.

Each ``TriformerLayer`` operates at a single resolution level.  It splits the
input ``(B, T, N, C)`` into *cuts* contiguous patches of size *cut_size*,
summarises each patch to a single token via :class:`TemporalAttention`, and
concatenates the results to produce ``(B, cuts, N, C)``.
"""

import torch
import torch.nn as nn

from src.models.triformer.attention import (
    TemporalAttention,
    WeightGenerator,
)


class TriformerLayer(nn.Module):
    """Single-resolution patch attention layer.

    Parameters
    ----------
    channels : int
        Hidden channel dimension *C*.
    num_nodes : int
        Number of variables / nodes *N*.
    cuts : int
        Number of patches at this resolution (= T / cut_size).
    cut_size : int
        Temporal size of each patch.
    num_heads : int
        Number of attention heads.
    mem_dim : int
        Dimension of temporal embeddings and factorized memory.
    factorized : bool
        Whether to use variable-specific (factorized) K/V projections.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        channels: int,
        num_nodes: int,
        cuts: int,
        cut_size: int,
        num_heads: int,
        mem_dim: int,
        factorized: bool,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.channels = channels
        self.num_nodes = num_nodes
        self.cuts = cuts
        self.cut_size = cut_size

        # Learnable temporal embeddings — one per patch
        self.temporal_embeddings = nn.Parameter(
            torch.randn(cuts, 1, 1, num_nodes, mem_dim)
        )

        # Project mem_dim → channels for each patch
        self.embeddings_generator = nn.ModuleList(
            [nn.Linear(mem_dim, channels) for _ in range(cuts)]
        )

        # Gating networks for inter-patch carry-over
        self.out_net1 = nn.Sequential(
            nn.Linear(channels, channels ** 2),
            nn.Tanh(),
            nn.Linear(channels ** 2, channels),
            nn.Tanh(),
        )
        self.out_net2 = nn.Sequential(
            nn.Linear(channels, channels ** 2),
            nn.Tanh(),
            nn.Linear(channels ** 2, channels),
            nn.Sigmoid(),
        )

        # Temporal attention
        self.temporal_att = TemporalAttention(channels, num_heads, factorized)

        # Weight generators
        self.weights_generator_distinct = WeightGenerator(
            in_dim=channels,
            out_dim=channels,
            mem_dim=mem_dim,
            num_nodes=num_nodes,
            factorized=factorized,
            number_of_weights=2,
        )
        self.weights_generator_shared = WeightGenerator(
            in_dim=channels,
            out_dim=channels,
            mem_dim=None,
            num_nodes=num_nodes,
            factorized=False,
            number_of_weights=2,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, C) where T = cuts * cut_size

        Returns:
            (B, cuts, N, C) — one summary token per patch
        """
        batch_size = x.size(0)

        weights_shared, biases_shared = self.weights_generator_shared()
        weights_distinct, biases_distinct = self.weights_generator_distinct()

        out: torch.Tensor | int = 0
        data_concat = None

        for i in range(self.cuts):
            # Extract patch: (B, cut_size, N, C)
            t = x[:, i * self.cut_size : (i + 1) * self.cut_size, :, :]

            # Gating on carry-over from the previous patch
            if i != 0:
                out = self.out_net1(out) * self.out_net2(out)

            # Temporal embedding + carry-over → query
            emb = self.embeddings_generator[i](
                self.temporal_embeddings[i]
            )  # (1, 1, N, C)
            emb = emb.expand(batch_size, -1, -1, -1) + out  # (B, 1, N, C)

            # Concat embedding with patch data → (B, cut_size+1, N, C)
            t = torch.cat([emb, t], dim=1)

            # Attention: query = embedding (first token), key/value = full concat
            out = self.temporal_att(
                t[:, :1, :, :],
                t,
                t,
                weights_distinct,
                biases_distinct,
                weights_shared,
                biases_shared,
            )  # (B, 1, N, C)

            if data_concat is None:
                data_concat = out
            else:
                data_concat = torch.cat([data_concat, out], dim=1)

        return self.dropout(data_concat)  # (B, cuts, N, C)
