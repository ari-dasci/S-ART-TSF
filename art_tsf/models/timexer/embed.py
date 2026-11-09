"""Embedding layers for the TimeXer model.

Provides:
- PositionalEmbedding  – sinusoidal positional encoding (buffer).
- EnEmbedding          – endogenous patch embedding with a learnable global token.
- ExEmbedding          – exogenous (inverted) variate-level embedding.
- FlattenHead          – flatten + linear projection for the prediction head.
"""

import math

import torch
import torch.nn as nn


# ------------------------------------------------------------------
# Positional Embedding (sinusoidal, non-learnable)
# ------------------------------------------------------------------

class PositionalEmbedding(nn.Module):
    """Standard sinusoidal positional embedding (registered as a buffer)."""

    def __init__(self, d_model: int, max_len: int = 5000):
        """Precompute the fixed sinusoidal table.

        Args:
            d_model: Model width.
            max_len: Longest supported sequence.
        """
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the positional embedding for the first ``x.size(1)`` positions.

        Args:
            x: Input ``(B, L, ...)`` (only its length is used).

        Returns:
            Tensor ``(1, L, d_model)``.
        """
        return self.pe[:, : x.size(1)]


# ------------------------------------------------------------------
# Endogenous Embedding (patch-level + global token)
# ------------------------------------------------------------------

class EnEmbedding(nn.Module):
    """
    Endogenous variable embedding.

    1. Unfolds the input into non-overlapping patches.
    2. Projects each patch with a linear layer + positional embedding.
    3. Appends a learnable **global token** per variable that serves as
       the bridge between endogenous and exogenous information.

    Input:  (B, n_en_vars, seq_len)
    Output: (B * n_en_vars, patch_num + 1, d_model), n_en_vars
    """

    def __init__(self, n_vars: int, d_model: int, patch_len: int,
                 dropout: float = 0.1):
        """Create the patch embedding, the learnable global token per variable and the positions.

        Args:
            n_vars: Number of endogenous (target) variables.
            d_model: Model width.
            patch_len: Patch length.
            dropout: Dropout on the embedding.
        """
        super().__init__()
        self.patch_len = patch_len
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        """
        Args:
            x: (B, n_en_vars, seq_len)
        Returns:
            (B * n_en_vars, patch_num + 1, d_model), n_en_vars
        """
        n_vars = x.shape[1]
        glb = self.glb_token.repeat(x.shape[0], 1, 1, 1)  # (B, n_vars, 1, D)

        # Patching: (B, n_vars, seq_len) -> (B, n_vars, patch_num, patch_len)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        # Flatten batch and vars: (B*n_vars, patch_num, patch_len)
        x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])

        # Embed patches + positional
        x = self.value_embedding(x) + self.position_embedding(x)

        # Reshape back to (B, n_vars, patch_num, D), append global token
        x = x.reshape(-1, n_vars, x.shape[-2], x.shape[-1])
        x = torch.cat([x, glb], dim=2)  # (B, n_vars, patch_num+1, D)

        # Flatten back to (B*n_vars, patch_num+1, D)
        x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        return self.dropout(x), n_vars


# ------------------------------------------------------------------
# Exogenous Embedding (variate-level / inverted)
# ------------------------------------------------------------------

class ExEmbedding(nn.Module):
    """
    Exogenous variable embedding (inverted representation).

    Each exogenous variate's entire sequence is projected to d_model,
    producing one token per variate.  Time marks are concatenated as
    additional tokens.

    Input:  x_ex (B, seq_len, n_ex_vars), x_mark (B, seq_len, d_mark)
    Output: (B, n_ex_vars + d_mark, d_model)
    """

    def __init__(self, seq_len: int, d_model: int, dropout: float = 0.1):
        """Create the embedding of each exogenous series as one token.

        Args:
            seq_len: Input length.
            d_model: Model width.
            dropout: Dropout on the embedding.
        """
        super().__init__()
        self.value_embedding = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                x_mark: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x:      (B, seq_len, n_ex_vars)
            x_mark: (B, seq_len, d_mark) or None
        Returns:
            (B, n_tokens, d_model)  where n_tokens = n_ex_vars (+ d_mark)
        """
        # Invert: (B, n_ex_vars, seq_len) then project
        x = x.permute(0, 2, 1)
        if x_mark is not None:
            x = torch.cat([x, x_mark.permute(0, 2, 1)], dim=1)
        x = self.value_embedding(x)  # (B, n_tokens, d_model)
        return self.dropout(x)


# ------------------------------------------------------------------
# Flatten Head (prediction head)
# ------------------------------------------------------------------

class FlattenHead(nn.Module):
    """
    Flatten the (d_model × patch_num+1) representation per variable and
    project to the prediction horizon.

    Input:  (B, n_vars, d_model, patch_num+1)
    Output: (B, n_vars, pred_len)
    """

    def __init__(self, n_vars: int, nf: int, pred_len: int,
                 head_dropout: float = 0.0):
        """Create the flatten-and-project head.

        Args:
            n_vars: Number of variables.
            nf: Flattened feature size per variable.
            pred_len: Forecast horizon.
            head_dropout: Dropout after the projection.
        """
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, pred_len)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten the last two dimensions and project to the horizon.

        Args:
            x: Input ``(B, n_vars, d_model, n_tokens)``.

        Returns:
            Tensor ``(B, n_vars, pred_len)``.
        """
        x = self.flatten(x)      # (B, n_vars, nf)
        x = self.linear(x)       # (B, n_vars, pred_len)
        x = self.dropout(x)
        return x
