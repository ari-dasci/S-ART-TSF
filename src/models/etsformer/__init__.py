"""
ETSformer — Exponential Smoothing Transformers for Time-series Forecasting.

Paper: https://arxiv.org/abs/2202.01381

Exports:
* :class:`ETSformerConfig` — configuration dataclass.
* :class:`ETSformer` — the full model.
* :class:`ETSEmbedding`, :class:`Feedforward` — utility modules.
* :class:`ExponentialSmoothing` — core ES attention primitive.
* :class:`GrowthLayer`, :class:`FourierLayer`, :class:`LevelLayer`
* :class:`EncoderLayer`, :class:`Encoder`
* :class:`DampingLayer`, :class:`DecoderLayer`, :class:`Decoder`
"""

from .config import ETSformerConfig
from .model import ETSformer
from .modules import ETSEmbedding, Feedforward
from .exponential_smoothing import (
    ExponentialSmoothing,
    conv1d_fft,
)
from .encoder import (
    GrowthLayer,
    FourierLayer,
    LevelLayer,
    EncoderLayer,
    Encoder,
)
from .decoder import (
    DampingLayer,
    DecoderLayer,
    Decoder,
)
