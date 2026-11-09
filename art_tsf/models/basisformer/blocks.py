"""Building blocks for BasisFormer: BCAB, Coefnet, MLP utilities."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from .attention import ChannelCrossAttention, LastLayer


class MLPBottleneck(nn.Module):
    """Two-layer MLP with a bottleneck and residual skip."""

    def __init__(
        self, input_len: int, output_len: int, bottleneck: int, bias: bool = True
    ) -> None:
        """Create the two-stage bottleneck MLP and its linear skip connection.

        Args:
            input_len: Input width.
            output_len: Output width.
            bottleneck: Hidden width.
            bias: Use biases in the first stage and the skip connection.
        """
        super().__init__()
        self.linear1 = nn.Sequential(
            weight_norm(nn.Linear(input_len, bottleneck, bias=bias)),
            nn.ReLU(),
            weight_norm(nn.Linear(bottleneck, bottleneck, bias=bias)),
        )
        self.linear2 = nn.Sequential(
            weight_norm(nn.Linear(bottleneck, bottleneck)),
            nn.ReLU(),
            weight_norm(nn.Linear(bottleneck, output_len)),
        )
        self.skip = weight_norm(nn.Linear(input_len, bottleneck, bias=bias))
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map the last dimension from ``input_len`` to ``output_len``.

        Args:
            x: Input ``(..., input_len)``.

        Returns:
            Output ``(..., output_len)``.
        """
        x = self.act(self.linear1(x) + self.skip(x))
        return self.linear2(x)


class BCAB(nn.Module):
    """Basis-Channel Attention Block (bidirectional cross-attention)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        """Create the two cross-attention branches (basis <- series and series <- basis).

        Args:
            d_model: Model width.
            n_heads: Number of heads.
            d_ff: Feed-forward width (default ``4 * d_model``).
            dropout: Dropout probability.
            activation: ``"relu"`` or anything else for GELU.
        """
        super().__init__()
        d_ff = d_ff or 4 * d_model

        # Basis ← Series cross-attention
        self.cross_attention_basis = ChannelCrossAttention(d_model, n_heads, dropout=dropout)
        self.conv1_basis = weight_norm(nn.Linear(d_model, d_ff))
        self.conv2_basis = weight_norm(nn.Linear(d_ff, d_model))
        self.dropout_basis = nn.Dropout(dropout)
        self.act_basis = F.relu if activation == "relu" else F.gelu
        self.ln_basis1 = nn.LayerNorm(d_model)
        self.ln_basis2 = nn.LayerNorm(d_model)

        # Series ← Basis cross-attention
        self.cross_attention_ts = ChannelCrossAttention(d_model, n_heads, dropout=dropout)
        self.conv1_ts = weight_norm(nn.Linear(d_model, d_ff))
        self.conv2_ts = weight_norm(nn.Linear(d_ff, d_model))
        self.dropout_ts = nn.Dropout(dropout)
        self.act_ts = F.relu if activation == "relu" else F.gelu
        self.ln_ts1 = nn.LayerNorm(d_model)
        self.ln_ts2 = nn.LayerNorm(d_model)

    def forward(
        self, basis: torch.Tensor, series: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            basis:   ``(B, N, d_model)``
            series:  ``(B, C, d_model)``

        Returns:
            basis_out, series_out, basis_attn, series_attn
        """
        # Basis stream: attend to series
        basis_add, basis_attn = self.cross_attention_basis(basis, series, series)
        basis_out = self.ln_basis1(basis + self.dropout_basis(basis_add))
        y_b = self.dropout_basis(self.act_basis(self.conv1_basis(basis_out)))
        y_b = self.dropout_basis(self.conv2_basis(y_b))
        basis_out = self.ln_basis2(basis_out + y_b)

        # Series stream: attend to basis
        series_add, series_attn = self.cross_attention_ts(series, basis, basis)
        series_out = self.ln_ts1(series + self.dropout_ts(series_add))
        y_s = self.dropout_ts(self.act_ts(self.conv1_ts(series_out)))
        y_s = self.dropout_ts(self.conv2_ts(y_s))
        series_out = self.ln_ts2(series_out + y_s)

        return basis_out, series_out, basis_attn, series_attn


class Coefnet(nn.Module):
    """Stack of BCABs followed by a coefficient projection."""

    def __init__(
        self,
        block_nums: int,
        d_model: int,
        n_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        """Stack ``block_nums`` BCAB blocks and the final coefficient layer.

        Args:
            block_nums: Number of BCAB blocks.
            d_model: Model width.
            n_heads: Number of heads.
            d_ff: Feed-forward width (default ``4 * d_model``).
            dropout: Dropout probability.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            [BCAB(d_model, n_heads, d_ff=d_ff, dropout=dropout) for _ in range(block_nums)]
        )
        self.last_layer = LastLayer(d_model, n_heads)

    def forward(
        self, basis: torch.Tensor, series: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """
        Args:
            basis:   ``(B, N, d_model)``
            series:  ``(B, C, d_model)``

        Returns:
            coef ``(B, H, C, N)``, list of basis attns, list of series attns
        """
        attns_basis: list[torch.Tensor] = []
        attns_series: list[torch.Tensor] = []
        for layer in self.layers:
            basis, series, a_b, a_s = layer(basis, series)
            attns_basis.append(a_b)
            attns_series.append(a_s)

        coef = self.last_layer(series, basis)  # (B, H, C, N)
        return coef, attns_basis, attns_series
