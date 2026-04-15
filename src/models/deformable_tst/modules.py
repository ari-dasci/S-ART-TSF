"""Utility modules for DeformableTST."""

import torch
import torch.nn as nn


class LayerNormProxy(nn.Module):
    """LayerNorm applied on the channel dimension of ``(B, C, L)`` tensors."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, L) -> (B, L, C) -> norm -> (B, C, L)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class LayerScale(nn.Module):
    """Per-channel learnable scaling."""

    def __init__(self, dim: int, init_values: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim) * init_values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight.view(-1, 1)


class LPU(nn.Module):
    """Local Perception Unit – depth-wise Conv1d for local context."""

    def __init__(self, dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, stride=1,
            padding=kernel_size // 2, groups=dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x)


class TransformerMLPWithConv(nn.Module):
    """Depth-wise convolution-injected MLP."""

    def __init__(
        self, channels: int, expansion: int, drop: float, local_kernel_size: int
    ) -> None:
        super().__init__()
        self.dim2 = channels * expansion
        self.linear1 = nn.Conv1d(channels, self.dim2, 1, 1, 0)
        self.drop1 = nn.Dropout(drop)
        self.act = nn.GELU()
        self.linear2 = nn.Conv1d(self.dim2, channels, 1, 1, 0)
        self.drop2 = nn.Dropout(drop)
        self.dwc = nn.Conv1d(
            self.dim2, self.dim2, local_kernel_size, 1,
            local_kernel_size // 2, groups=self.dim2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.drop1(x)
        x = x + self.dwc(x)
        x = self.act(x)
        x = self.linear2(x)
        x = self.drop2(x)
        return x


class Stem(nn.Module):
    """Input embedding: Conv1d stem with optional two-stage down-sampling."""

    def __init__(self, dim: int, stem_ratio: int) -> None:
        super().__init__()
        if stem_ratio > 1:
            self.stem = nn.Sequential(
                nn.Conv1d(1, dim // 2, kernel_size=3, stride=2, padding=1),
                LayerNormProxy(dim // 2),
                nn.GELU(),
                nn.Conv1d(dim // 2, dim, kernel_size=stem_ratio // 2, stride=stem_ratio // 2),
                LayerNormProxy(dim),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv1d(1, dim, kernel_size=1, stride=1),
                LayerNormProxy(dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class FlattenHead(nn.Module):
    """Flatten encoder features and project to prediction horizon."""

    def __init__(
        self,
        n_vars: int,
        nf: int,
        target_window: int,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ``(B, M, D, N)``

        Returns:
            ``(B, M, target_window)``
        """
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x
