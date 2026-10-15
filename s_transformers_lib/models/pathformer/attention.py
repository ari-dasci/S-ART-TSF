"""Attention mechanisms for Pathformer.

* **IntraPatchAttention** – within each patch, using node-specific dynamic
  weights produced by *WeightGenerator*.
* **InterPatchAttention** – between patches, standard multi-head attention.

Both use ``torch.nn.functional.scaled_dot_product_attention`` (SDPA).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


# ---------------------------------------------------------------------------
# Weight generators (node / channel-specific dynamic projections)
# ---------------------------------------------------------------------------

class WeightGenerator(nn.Module):
    """Generate weight matrices, optionally node-specific (factorised).

    When ``factorized=True``, a small per-node memory is used to produce
    **node-specific** weight matrices via a learned generator MLP.
    When ``factorized=False``, standard shared parameter matrices are used.
    """

    _GEN_HIDDEN = 64
    _GEN_OUT = 100  # = mem_dim² with mem_dim = 10
    _FACTORED_MEM = 10

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        mem_dim: int,
        num_nodes: int,
        factorized: bool,
        number_of_weights: int = 4,
    ) -> None:
        """Create the weight matrices, or the memory and generator that produce them.

        Args:
            in_dim: Input width of each generated matrix.
            out_dim: Output width of each generated matrix.
            mem_dim: Width of the per-node memory (factorised mode).
            num_nodes: Number of nodes (channels).
            factorized: Generate node-specific weights from a per-node memory.
            number_of_weights: Number of weight matrices produced.
        """
        super().__init__()
        self.number_of_weights = number_of_weights
        self.num_nodes = num_nodes
        self.factorized = factorized
        self.out_dim = out_dim

        if factorized:
            self.memory = nn.Parameter(torch.randn(num_nodes, mem_dim))
            self.generator = nn.Sequential(
                nn.Linear(mem_dim, self._GEN_HIDDEN),
                nn.Tanh(),
                nn.Linear(self._GEN_HIDDEN, self._GEN_HIDDEN),
                nn.Tanh(),
                nn.Linear(self._GEN_HIDDEN, self._GEN_OUT),
            )
            md = self._FACTORED_MEM
            self.P = nn.ParameterList(
                [nn.Parameter(torch.empty(in_dim, md)) for _ in range(number_of_weights)]
            )
            self.Q = nn.ParameterList(
                [nn.Parameter(torch.empty(md, out_dim)) for _ in range(number_of_weights)]
            )
            self.B = nn.ParameterList(
                [nn.Parameter(torch.empty(md ** 2, out_dim)) for _ in range(number_of_weights)]
            )
        else:
            self.P = nn.ParameterList(
                [nn.Parameter(torch.empty(in_dim, out_dim)) for _ in range(number_of_weights)]
            )
            self.B = nn.ParameterList(
                [nn.Parameter(torch.empty(1, out_dim)) for _ in range(number_of_weights)]
            )

        self._reset_parameters()

    # ------------------------------------------------------------------

    def _reset_parameters(self) -> None:
        """Kaiming-uniform initialise the weight matrices and, when not factorised, the biases."""
        param_lists: List[nn.ParameterList] = (
            [self.P, self.Q, self.B] if self.factorized else [self.P]
        )
        for plist in param_lists:
            for w in plist:
                init.kaiming_uniform_(w, a=math.sqrt(5))

        if not self.factorized:
            for i in range(self.number_of_weights):
                fan_in, _ = init._calculate_fan_in_and_fan_out(self.P[i])
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                init.uniform_(self.B[i], -bound, bound)

    def forward(self) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Return ``(weights, biases)`` lists of length ``number_of_weights``."""
        if self.factorized:
            memory = self.generator(self.memory.unsqueeze(1))  # (N, 1, 100)
            biases = [torch.matmul(memory, self.B[i]).squeeze(1) for i in range(self.number_of_weights)]
            md = self._FACTORED_MEM
            memory = memory.view(self.num_nodes, md, md)  # (N, 10, 10)
            weights = [
                torch.matmul(torch.matmul(self.P[i], memory), self.Q[i])
                for i in range(self.number_of_weights)
            ]
            return weights, biases
        else:
            return list(self.P), list(self.B)


# ---------------------------------------------------------------------------
# Custom linear (applies WeightGenerator outputs)
# ---------------------------------------------------------------------------

class CustomLinear(nn.Module):
    """Apply weight matrices (possibly node-specific) to input."""

    def __init__(self, factorized: bool) -> None:
        """Store whether the weights are node-specific.

        Args:
            factorized: ``True`` for node-specific weights ``(N, D_in, D_out)``,
                ``False`` for shared weights ``(D_in, D_out)``.
        """
        super().__init__()
        self.factorized = factorized

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        """Apply ``x @ weight + bias``, per node when factorised.

        Args:
            x: Input ``(B, L, N, D_in)``.
            weight: ``(N, D_in, D_out)`` when factorised, else ``(D_in, D_out)``.
            bias: Bias broadcastable to the output.

        Returns:
            Tensor ``(B, L, N, D_out)``.
        """
        if self.factorized:
            # weight: (N, D_in, D_out),  x: (B, L, N, D_in)
            return torch.matmul(x.unsqueeze(3), weight).squeeze(3) + bias
        else:
            # weight: (D_in, D_out),  x: (B, L, N, D_in)
            return torch.matmul(x, weight) + bias


# ---------------------------------------------------------------------------
# Intra-Patch Attention  (within each patch, per node)
# ---------------------------------------------------------------------------

class IntraPatchAttention(nn.Module):
    """Attention within a single patch, using node-specific K/V projections.

    Uses ``F.scaled_dot_product_attention`` internally.
    """

    N_HEADS = 2

    def __init__(self, d_model: int, factorized: bool) -> None:
        """Create the node-aware projection.

        Args:
            d_model: Model width (divisible by ``N_HEADS``).
            factorized: Use node-specific key/value weights.

        Raises:
            ValueError: If ``d_model`` is not divisible by ``N_HEADS``.
        """
        super().__init__()
        if d_model % self.N_HEADS != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by {self.N_HEADS}")
        self.head_dim = d_model // self.N_HEADS
        self.custom_linear = CustomLinear(factorized)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        weights_distinct: List[torch.Tensor],
        biases_distinct: List[torch.Tensor],
        weights_shared: List[torch.Tensor],
        biases_shared: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, None]:
        """
        Args:
            query: (B, 1, N, D)   – learnable patch embedding
            key:   (B, L, N, D)   – patch tokens + embedding
            value: (B, L, N, D)

        Returns:
            out:  (B, 1, N, D)
            attn: None  (SDPA doesn't expose weights)
        """
        B, _, N, D = query.shape
        h = self.N_HEADS
        hd = self.head_dim

        # Node-specific K/V projection
        key = self.custom_linear(key, weights_distinct[0], biases_distinct[0])
        value = self.custom_linear(value, weights_distinct[1], biases_distinct[1])

        # Reshape for SDPA:  (B, L, N, D) → (B*N, h, L, hd)
        def _to_sdpa(t: torch.Tensor) -> torch.Tensor:
            """Reshape ``(B, L, N, D)`` to ``(B*N, heads, L, head_dim)`` for scaled dot-product attention."""
            b, l, n, d = t.shape
            return t.permute(0, 2, 1, 3).reshape(b * n, l, h, hd).transpose(1, 2)

        q = _to_sdpa(query)   # (B*N, h, 1, hd)
        k = _to_sdpa(key)     # (B*N, h, L, hd)
        v = _to_sdpa(value)   # (B*N, h, L, hd)

        # SDPA
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)  # (B*N, h, 1, hd)

        # Back to (B, 1, N, D)
        out = out.transpose(1, 2).reshape(B, N, 1, D).permute(0, 2, 1, 3)

        # Shared FFN (2 layers with ReLU)
        out = self.custom_linear(out, weights_shared[0], biases_shared[0])
        out = torch.relu(out)
        out = self.custom_linear(out, weights_shared[1], biases_shared[1])

        return out, None


# ---------------------------------------------------------------------------
# Inter-Patch Attention  (between patches)
# ---------------------------------------------------------------------------

class InterPatchAttention(nn.Module):
    """Standard multi-head self-attention between patches.

    Uses ``F.scaled_dot_product_attention`` internally.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        proj_dropout: float = 0.1,
    ) -> None:
        """Create the Q, K, V and output projections.

        Args:
            d_model: Model width (divisible by ``n_heads``).
            n_heads: Number of heads.
            proj_dropout: Dropout after the output projection.
        """
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Args:
            x: (B, L, D)  where L = patch_nums, D = d_model * patch_size
        Returns:
            out: (B, L, D)
        """
        B, L, _ = x.shape
        H, hd = self.n_heads, self.head_dim

        q = self.W_Q(x).view(B, L, H, hd).transpose(1, 2)  # (B, H, L, hd)
        k = self.W_K(x).view(B, L, H, hd).transpose(1, 2)
        v = self.W_V(x).view(B, L, H, hd).transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)  # (B, H, L, hd)

        out = out.transpose(1, 2).reshape(B, L, -1)  # (B, L, D)
        out = self.proj_drop(self.out_proj(out))
        return out, None
