"""Graph Neural Network components for t-PatchGNN."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NConv(nn.Module):
    """Graph convolution primitive via einsum."""

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, F, N, M) node features.
            A: (B, M, N, N) adjacency matrices (per time-slot).
        Returns:
            (B, F, N, M) convolved features.
        """
        return torch.einsum("bfnm,bmnv->bfvm", x, A).contiguous()


class GraphConv(nn.Module):
    """Multi-hop graph convolution with pointwise (1x1) projection."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        dropout: float = 0.0,
        support_len: int = 1,
        order: int = 1,
    ):
        """Create the graph propagation and the 1x1 projection of the concatenated hops.

        Args:
            c_in: Input channels.
            c_out: Output channels.
            dropout: Dropout after the projection.
            support_len: Number of adjacency matrices.
            order: Diffusion steps per adjacency matrix.
        """
        super().__init__()
        self.nconv = NConv()
        self.order = order
        total_c_in = (order * support_len + 1) * c_in
        self.mlp = nn.Conv2d(total_c_in, c_out, kernel_size=1, bias=True)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, support: list) -> torch.Tensor:
        """
        Args:
            x: (B, F, N, M)
            support: list of (B, M, N, N) adjacency matrices.
        Returns:
            (B, F, N, M)
        """
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2
        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return F.relu(h)


class TimeAdaptiveGSLLayer(nn.Module):
    """
    Per-layer time-adaptive graph structure learning.

    Given hidden states ``(B, N, M, D)`` and shared static node embeddings,
    produces a time-varying adjacency matrix ``(B, M, N, N)``.
    """

    def __init__(self, node_dim: int, d_model: int):
        """Create the projections and gates that turn hidden states into time-varying node embeddings.

        Args:
            node_dim: Width of the node embeddings.
            d_model: Width of the hidden states.
        """
        super().__init__()
        self.node_dim = node_dim
        self.linear1 = nn.Linear(d_model, node_dim)
        self.linear2 = nn.Linear(d_model, node_dim)
        self.gate1 = nn.Sequential(
            nn.Linear(d_model + node_dim, 1),
            nn.Tanh(),
            nn.ReLU(),
        )
        self.gate2 = nn.Sequential(
            nn.Linear(d_model + node_dim, 1),
            nn.Tanh(),
            nn.ReLU(),
        )

    def forward(
        self,
        x: torch.Tensor,
        nodevec1: torch.Tensor,
        nodevec2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, N, M, D) hidden states.
            nodevec1: (N, node_dim) static node embedding.
            nodevec2: (node_dim, N) static node embedding.
        Returns:
            adp: (B, M, N, N) adaptive adjacency matrix.
        """
        B, N, M, _ = x.shape
        nv1 = nodevec1.view(1, 1, N, self.node_dim).expand(B, M, -1, -1)
        nv2 = nodevec2.view(1, 1, self.node_dim, N).expand(B, M, -1, -1)

        x_gate1 = self.gate1(
            torch.cat([x, nv1.permute(0, 2, 1, 3)], dim=-1)
        )
        x_gate2 = self.gate2(
            torch.cat([x, nv2.permute(0, 3, 1, 2)], dim=-1)
        )

        x_p1 = x_gate1 * self.linear1(x)
        x_p2 = x_gate2 * self.linear2(x)

        nv1 = nv1 + x_p1.permute(0, 2, 1, 3)
        nv2 = nv2 + x_p2.permute(0, 2, 3, 1)

        adp = F.softmax(F.relu(torch.matmul(nv1, nv2)), dim=-1)
        return adp
