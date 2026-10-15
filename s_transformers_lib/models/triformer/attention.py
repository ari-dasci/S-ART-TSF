"""Attention and weight-generation modules for Triformer.

Key components
--------------
- **CustomLinear** – applies either variable-specific (factorized) or shared
  linear projections.
- **WeightGenerator** – produces (optionally per-node) weight matrices and
  biases, enabling variable-specific model parameters.
- **TemporalAttention** – multi-head, per-variable temporal attention backed
  by ``F.scaled_dot_product_attention``.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


# --------------------------------------------------------------------------- #
#  CustomLinear
# --------------------------------------------------------------------------- #


class CustomLinear(nn.Module):
    """Apply variable-specific (factorized) or shared linear projection.

    When *factorized* is ``True`` the input is unsqueezed so that the matmul
    broadcasts correctly with per-node weight tensors of shape
    ``(N, C_in, C_out)``.  Shared weights ``(C_in, C_out)`` work identically
    thanks to broadcasting.
    """

    def __init__(self, factorized: bool):
        """Store whether the weights are node-specific.

        Args:
            factorized: ``True`` for node-specific weights ``(N, C_in, C_out)``,
                ``False`` for shared weights ``(C_in, C_out)``.
        """
        super().__init__()
        self.factorized = factorized

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        biases: torch.Tensor,
    ) -> torch.Tensor:
        """Apply ``x @ weights + biases``, per node when factorised.

        Args:
            x: Input ``(B, T, N, C_in)``.
            weights: ``(N, C_in, C_out)`` when factorised, else ``(C_in, C_out)``.
            biases: Bias broadcastable to the output.

        Returns:
            Tensor ``(B, T, N, C_out)``.
        """
        if self.factorized:
            # x: (B, T, N, C_in) → unsqueeze → (B, T, N, 1, C_in)
            # weights: (N, C_in, C_out) or (C_in, C_out) — broadcasting
            return torch.matmul(x.unsqueeze(3), weights).squeeze(3) + biases
        else:
            return torch.matmul(x, weights) + biases


# --------------------------------------------------------------------------- #
#  WeightGenerator
# --------------------------------------------------------------------------- #


class WeightGenerator(nn.Module):
    """Generate weight matrices and biases for linear projections.

    Two modes:

    * **Factorized** (``factorized=True``): each node/variable gets its own
      weight matrix via learnable node memory → generator MLP → low-rank
      factorization  ``P · memory · Q``.  Produces tensors of shape
      ``(N, in_dim, out_dim)``.
    * **Shared** (``factorized=False``): a single weight matrix ``(in_dim,
      out_dim)`` is shared across all variables.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        mem_dim: int | None,
        num_nodes: int,
        factorized: bool,
        number_of_weights: int = 4,
    ):
        """Create the weight matrices, or the memory and generator that produce node-specific ones.

        Args:
            in_dim: Input width of each matrix.
            out_dim: Output width of each matrix.
            mem_dim: Width of the per-node memory (required when factorised).
            num_nodes: Number of nodes (variables).
            factorized: Generate variable-specific weights from a per-node memory.
            number_of_weights: Number of weight matrices produced.
        """
        super().__init__()
        self.number_of_weights = number_of_weights
        self.mem_dim = mem_dim
        self.num_nodes = num_nodes
        self.factorized = factorized
        self.out_dim = out_dim

        if self.factorized:
            assert mem_dim is not None
            self.memory = nn.Parameter(torch.randn(num_nodes, mem_dim))
            self.generator = nn.Sequential(
                nn.Linear(mem_dim, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, mem_dim * mem_dim),
            )
            self.P = nn.ParameterList(
                [nn.Parameter(torch.empty(in_dim, mem_dim)) for _ in range(number_of_weights)]
            )
            self.Q = nn.ParameterList(
                [nn.Parameter(torch.empty(mem_dim, out_dim)) for _ in range(number_of_weights)]
            )
            self.B = nn.ParameterList(
                [nn.Parameter(torch.empty(mem_dim ** 2, out_dim)) for _ in range(number_of_weights)]
            )
        else:
            self.P = nn.ParameterList(
                [nn.Parameter(torch.empty(in_dim, out_dim)) for _ in range(number_of_weights)]
            )
            self.B = nn.ParameterList(
                [nn.Parameter(torch.empty(1, out_dim)) for _ in range(number_of_weights)]
            )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Kaiming-uniform initialise the weight matrices and, when not factorised, the biases."""
        if self.factorized:
            for param_list in [self.P, self.Q, self.B]:
                for w in param_list:
                    init.kaiming_uniform_(w, a=math.sqrt(5))
        else:
            for w in self.P:
                init.kaiming_uniform_(w, a=math.sqrt(5))
            for i in range(self.number_of_weights):
                fan_in, _ = init._calculate_fan_in_and_fan_out(self.P[i])
                bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0
                init.uniform_(self.B[i], -bound, bound)

    def forward(self):
        """Return ``(weights, biases)`` — each is a list of length
        ``number_of_weights``."""
        if self.factorized:
            # memory: (N, 1, mem_dim) → generator → (N, 1, mem_dim²)
            memory = self.generator(self.memory.unsqueeze(1))
            bias = [
                torch.matmul(memory, self.B[i]).squeeze(1)
                for i in range(self.number_of_weights)
            ]
            # (N, mem_dim, mem_dim)
            memory = memory.view(self.num_nodes, self.mem_dim, self.mem_dim)
            weights = [
                # P: (in, mem) @ memory: (N, mem, mem) → (N, in, mem)
                # then @ Q: (mem, out) → (N, in, out)
                torch.matmul(torch.matmul(self.P[i], memory), self.Q[i])
                for i in range(self.number_of_weights)
            ]
            return weights, bias
        else:
            return list(self.P), list(self.B)


# --------------------------------------------------------------------------- #
#  TemporalAttention
# --------------------------------------------------------------------------- #


class TemporalAttention(nn.Module):
    """Multi-head, per-variable temporal attention.

    Uses ``F.scaled_dot_product_attention`` for the core attention computation.
    Key and Value projections go through the (optionally variable-specific)
    ``CustomLinear``; the query is the learned temporal embedding and needs no
    dedicated projection.
    """

    def __init__(self, in_dim: int, num_heads: int, factorized: bool):
        """Create the node-aware projection.

        Args:
            in_dim: Model width (divisible by ``num_heads``).
            num_heads: Number of heads.
            factorized: Use variable-specific weights.

        Raises:
            ValueError: If ``in_dim`` is not divisible by ``num_heads``.
        """
        super().__init__()
        self.K = num_heads
        if in_dim % self.K != 0:
            raise ValueError(
                f"in_dim ({in_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.head_size = in_dim // self.K
        self.custom_linear = CustomLinear(factorized)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        weights_distinct: list[torch.Tensor],
        biases_distinct: list[torch.Tensor],
        weights_shared: list[torch.Tensor],
        biases_shared: list[torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            query:  (B, 1, N, C) — temporal embedding for the current patch
            key:    (B, num_step, N, C) — [embedding ‖ patch data]
            value:  (B, num_step, N, C) — same as key
            weights_distinct: K, V projection weights (2 tensors)
            biases_distinct: K, V projection biases (2 tensors)
            weights_shared: output projection weights (2 tensors)
            biases_shared: output projection biases (2 tensors)

        Returns:
            (B, 1, N, C)
        """
        batch_size = query.shape[0]

        # --- Variable-specific K / V projections ---
        key = self.custom_linear(key, weights_distinct[0], biases_distinct[0])
        value = self.custom_linear(value, weights_distinct[1], biases_distinct[1])

        # --- Split heads --------------------------------------------------------
        # (B, T, N, K*hs) → K chunks of (B, T, N, hs) → cat on dim-0 → (K*B, T, N, hs)
        query = torch.cat(torch.split(query, self.head_size, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_size, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_size, dim=-1), dim=0)

        # --- Per-variable attention via SDPA ------------------------------------
        # Permute to (K*B, N, T, hs) so N is a batch dim for SDPA
        query = query.permute(0, 2, 1, 3)  # (K*B, N, 1, hs)
        key = key.permute(0, 2, 1, 3)  # (K*B, N, S, hs)
        value = value.permute(0, 2, 1, 3)  # (K*B, N, S, hs)

        x = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
        # x: (K*B, N, 1, hs)

        # --- Merge heads -------------------------------------------------------
        x = x.permute(0, 2, 1, 3)  # (K*B, 1, N, hs)
        x = torch.cat(torch.split(x, batch_size, dim=0), dim=-1)  # (B, 1, N, C)

        # --- Shared output projections -----------------------------------------
        x = self.custom_linear(x, weights_shared[0], biases_shared[0])
        x = torch.tanh(x)
        x = self.custom_linear(x, weights_shared[1], biases_shared[1])

        return x
