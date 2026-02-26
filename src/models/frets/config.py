"""
FreTS configuration.

This module defines the configuration class for the FreTS model,
which operates in the frequency domain using complex-valued MLPs.
"""

from typing import Dict, Any

from src.config.base_config import BaseConfig


class FreTSConfig(BaseConfig):
    """
    Configuration class for FreTS (Frequency-domain MLPs for Time Series Forecasting).

    FreTS projects the input into the frequency domain via FFT, applies a
    complex-valued MLP (channel-wise and temporal-wise), and maps the result
    back to the time domain to produce the forecast.

    Args:
        seq_len: Length of the input (encoder) sequence. Default: 96
        pred_len: Number of future steps to predict. Default: 96
        enc_in: Number of input channels / variates. Default: 7
        embed_size: Embedding dimension for the token embedding. Default: 128
        hidden_size: Hidden dimension for the output projection MLP. Default: 256
        channel_independence: If '1', skip channel mixing; if '0', apply channel mixing. Default: '1'
        sparsity_threshold: Lambda for soft-shrinkage in FreMLP. Default: 0.01
        scale: Initialization scale for FreMLP parameters. Default: 0.02
    """

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        enc_in: int = 7,
        embed_size: int = 128,
        hidden_size: int = 256,
        channel_independence: str = '1',
        sparsity_threshold: float = 0.01,
        scale: float = 0.02,
        dropout: float = 0.0,
        **kwargs
    ):
        """Initialize FreTS configuration.

        Args:
            seq_len: Length of the input (encoder) sequence.
            pred_len: Number of future steps to predict.
            enc_in: Number of input channels / variates.
            embed_size: Embedding dimension for the token embedding.
            hidden_size: Hidden dimension for the output projection MLP.
            channel_independence: ``'1'`` to skip channel mixing, ``'0'`` to apply it.
            sparsity_threshold: Lambda for soft-shrinkage in FreMLP.
            scale: Initialization scale for FreMLP parameters.
            dropout: Dropout rate (reserved for future use).
            **kwargs: Extra keyword arguments forwarded to :class:`BaseConfig`.
        """
        super().__init__(**kwargs)

        # Sequence lengths
        self.seq_len = seq_len
        self.pred_len = pred_len

        # Input / output dimensions
        self.enc_in = enc_in

        # FreTS-specific
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.channel_independence = channel_independence
        self.sparsity_threshold = sparsity_threshold
        self.scale = scale
        self.dropout = dropout

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary, including FreTS-specific fields."""
        d = super().to_dict()
        d.update({
            'seq_len': self.seq_len,
            'pred_len': self.pred_len,
            'enc_in': self.enc_in,
            'embed_size': self.embed_size,
            'hidden_size': self.hidden_size,
            'channel_independence': self.channel_independence,
            'sparsity_threshold': self.sparsity_threshold,
            'scale': self.scale,
            'dropout': self.dropout,
        })
        return d