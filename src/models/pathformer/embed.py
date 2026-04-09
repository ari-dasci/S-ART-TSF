"""Embedding utilities for Pathformer (RevIN + positional encoding)."""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# RevIN  (Reversible Instance Normalisation)
# ---------------------------------------------------------------------------

class RevIN(nn.Module):
    """Reversible Instance Normalisation (Kim et al., ICLR 2022).

    Normalises along the temporal dimension and reverts after prediction.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

        # Placeholders (set during forward)
        self.mean: torch.Tensor
        self.stdev: torch.Tensor

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """
        Args:
            x: (B, T, N)
            mode: ``'norm'`` or ``'denorm'``.
        """
        if mode == "norm":
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == "denorm":
            x = self._denormalize(x)
        else:
            raise ValueError(f"Unknown mode '{mode}'")
        return x

    # ------------------------------------------------------------------

    def _get_statistics(self, x: torch.Tensor) -> None:
        dim2reduce = tuple(range(1, x.ndim - 1))
        self.mean = x.mean(dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            x.var(dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev + self.mean
        return x


# ---------------------------------------------------------------------------
# Learnable positional encoding
# ---------------------------------------------------------------------------

def positional_encoding(q_len: int, d_model: int) -> nn.Parameter:
    """Create a learnable positional encoding initialised with small uniform values."""
    W_pos = torch.empty(q_len, d_model)
    nn.init.uniform_(W_pos, -0.02, 0.02)
    return nn.Parameter(W_pos, requires_grad=True)
