"""Core building blocks for the Temporal Fusion Transformer."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedLinearUnit(nn.Module):
    """
    Gated Linear Unit: ``sigma(W_g x + b_g) * (W x + b)``.

    Provides a learnable gating mechanism that suppresses irrelevant
    components of the input.
    """

    def __init__(self, d_input: int, d_output: int, dropout: float = 0.0):
        """Create the gate and linear projections.

        Args:
            d_input: Input width.
            d_output: Output width.
            dropout: Dropout applied to the input.
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc_gate = nn.Linear(d_input, d_output)
        self.fc_linear = nn.Linear(d_input, d_output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``sigmoid(W_g x) * (W_l x)`` after dropout on ``x``.

        Args:
            x: Input ``(..., d_input)``.

        Returns:
            Tensor ``(..., d_output)``.
        """
        x = self.dropout(x)
        return torch.sigmoid(self.fc_gate(x)) * self.fc_linear(x)


class GateAddNorm(nn.Module):
    """Apply GLU gating, skip connection, and layer normalisation."""

    def __init__(self, d_model: int, dropout: float = 0.0):
        """Create the GLU and the layer norm.

        Args:
            d_model: Model width.
            dropout: Dropout inside the GLU.
        """
        super().__init__()
        self.glu = GatedLinearUnit(d_model, d_model, dropout=dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: GLU input.
            skip: Residual / skip connection tensor (same shape as x).
        Returns:
            LayerNorm(GLU(x) + skip)
        """
        return self.layer_norm(self.glu(x) + skip)


class GatedResidualNetwork(nn.Module):
    """
    Gated Residual Network (GRN) as defined in the TFT paper.

    ``GRN(a, c) = LayerNorm(a_skip + GLU(ELU(W1 a + W2 c + b)))``

    where ``a_skip`` is an optional linear projection of ``a`` when
    ``d_input != d_output``.
    """

    def __init__(
        self,
        d_input: int,
        d_hidden: int,
        d_output: int | None = None,
        context_dim: int | None = None,
        dropout: float = 0.0,
    ):
        """Create the layers of the GRN (see the class docstring for the formula).

        Args:
            d_input: Input width.
            d_hidden: Hidden width.
            d_output: Output width (default ``d_hidden``).
            context_dim: Width of the optional static context ``c`` (``None`` for no context).
            dropout: Dropout inside the GLU.
        """
        super().__init__()
        self.d_output = d_output or d_hidden

        # Skip projection when dimensions differ
        if d_input != self.d_output:
            self.skip_proj = nn.Linear(d_input, self.d_output)
        else:
            self.skip_proj = None

        # Primary layers
        self.fc1 = nn.Linear(d_input, d_hidden)
        self.context_fc = (
            nn.Linear(context_dim, d_hidden, bias=False)
            if context_dim
            else None
        )
        self.fc2 = nn.Linear(d_hidden, d_hidden)

        # GLU gate
        self.glu = GatedLinearUnit(d_hidden, self.d_output, dropout=dropout)

        # LayerNorm
        self.layer_norm = nn.LayerNorm(self.d_output)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Args:
            x: (..., d_input)
            context: (..., context_dim) – broadcasts over time if needed.
        Returns:
            (..., d_output)
        """
        residual = self.skip_proj(x) if self.skip_proj is not None else x

        hidden = self.fc1(x)
        if context is not None and self.context_fc is not None:
            hidden = hidden + self.context_fc(context)
        hidden = F.elu(hidden)
        hidden = self.fc2(hidden)

        gated = self.glu(hidden)
        return self.layer_norm(residual + gated)
