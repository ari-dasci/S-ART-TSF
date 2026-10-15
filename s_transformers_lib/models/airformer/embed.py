"""
Embedding modules for AirFormer.

AirFormer uses a 1-D convolutional embedding to project each input
variate from scalar values into a ``d_model``-dimensional representation.
A learnable positional embedding is added so the temporal attention
layers can distinguish positions inside the input window.

Based on: https://github.com/yoshall/AirFormer
Paper: "AirFormer: Predicting Nationwide Air Quality in China with Transformers"
       https://arxiv.org/abs/2211.15979 / https://ojs.aaai.org/index.php/AAAI/article/view/26676
"""

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    1-D convolutional token embedding.

    Projects the raw input time series from ``enc_in`` channels to
    ``d_model`` channels using a ``Conv1d`` layer, then adds a learnable
    positional embedding of length ``seq_len``.

    Input:  ``[Batch, Seq_len, Channels]``
    Output: ``[Batch, d_model, Channels, Seq_len]``   (b, c, n, t)

    The output layout matches the internal representation used by the
    AirFormer encoder blocks (``[b, d_model, n_nodes, time_steps]``).

    Args:
        enc_in: Number of input variates.
        d_model: Hidden dimension of the Transformer.
        seq_len: Length of the input sequence (used for positional embedding).
    """

    def __init__(self, enc_in: int, d_model: int, seq_len: int):
        """Initialize token embedding.

        Args:
            enc_in: Number of input variates / channels.
            d_model: Target hidden dimension.
            seq_len: Length of the input sequence.
        """
        super().__init__()
        self.enc_in = enc_in
        self.d_model = d_model
        self.seq_len = seq_len

        # Project each variate independently: 1 → d_model
        self.start_conv = nn.Conv2d(
            in_channels=1,
            out_channels=d_model,
            kernel_size=(1, 1),
        )

        # Learnable positional embedding [1, 1, 1, seq_len]
        self.pos_embedding = nn.Parameter(
            torch.randn(1, d_model, 1, seq_len)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Embed the input time series.

        Args:
            x: Input tensor of shape ``[B, T, N]`` where ``N`` is the number
                of variates.

        Returns:
            Embedded tensor of shape ``[B, d_model, N, T]``.
        """
        # x: [B, T, N] → [B, N, T] → [B, 1, N, T]
        x = x.permute(0, 2, 1).unsqueeze(1)
        # Conv2d: [B, 1, N, T] → [B, d_model, N, T]
        x = self.start_conv(x)
        # Add positional embedding (broadcast over batch & nodes)
        x = x + self.pos_embedding
        return x
