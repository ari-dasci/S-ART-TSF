"""Embedding utilities for Pathformer (RevIN + positional encoding)."""

import torch
import torch.nn as nn

# RevIN has been consolidated into ``src.data.revin``.
from src.data.revin import RevIN  # noqa: F401 – re-exported for back-compat


# ---------------------------------------------------------------------------
# Learnable positional encoding
# ---------------------------------------------------------------------------

def positional_encoding(q_len: int, d_model: int) -> nn.Parameter:
    """Create a learnable positional encoding initialised with small uniform values."""
    W_pos = torch.empty(q_len, d_model)
    nn.init.uniform_(W_pos, -0.02, 0.02)
    return nn.Parameter(W_pos, requires_grad=True)
