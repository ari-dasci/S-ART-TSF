"""
Earthformer — Exploring Space-Time Transformers for Earth System
Forecasting (NeurIPS 2022).

This sub-package provides:

* :class:`EarthformerConfig` — configuration dataclass.
* :class:`Earthformer` — the full model.
* :class:`PosEmbed` — learned spatiotemporal positional embedding.
* :class:`PatchMerging3D` — 3-D patch merging downsampling.
* :class:`Upsample3DLayer` — nearest-neighbour upsample + Conv2D.
* :class:`InitialEncoder` — Conv2D + PatchMerge initial projection.
* :class:`FinalDecoder` — Upsample + Conv2D final reconstruction.
* :class:`CuboidSelfAttentionLayer` / :class:`CuboidCrossAttentionLayer`
  — cuboid attention primitives.
* :class:`PositionwiseFFN` — pre-norm FFN with optional gated projection.
* :class:`StackCuboidSelfAttentionBlock` — stacked cuboid self-attention.
* :class:`CuboidTransformerEncoder` — hierarchical encoder.
* :class:`StackCuboidCrossAttentionBlock` — stacked cuboid cross-attention.
* :class:`CuboidTransformerDecoder` — hierarchical decoder.
"""

from src.models.earthformer.config import EarthformerConfig
from src.models.earthformer.model import Earthformer
from src.models.earthformer.embed import (
    PosEmbed,
    PatchMerging3D,
    Upsample3DLayer,
    InitialEncoder,
    FinalDecoder,
)
from src.models.earthformer.attention import (
    CuboidSelfAttentionLayer,
    CuboidCrossAttentionLayer,
    cuboid_reorder,
    cuboid_reorder_reverse,
)
from src.models.earthformer.encoder import (
    PositionwiseFFN,
    StackCuboidSelfAttentionBlock,
    CuboidTransformerEncoder,
)
from src.models.earthformer.decoder import (
    StackCuboidCrossAttentionBlock,
    CuboidTransformerDecoder,
)

__all__ = [
    "EarthformerConfig",
    "Earthformer",
    "PosEmbed",
    "PatchMerging3D",
    "Upsample3DLayer",
    "InitialEncoder",
    "FinalDecoder",
    "CuboidSelfAttentionLayer",
    "CuboidCrossAttentionLayer",
    "cuboid_reorder",
    "cuboid_reorder_reverse",
    "PositionwiseFFN",
    "StackCuboidSelfAttentionBlock",
    "CuboidTransformerEncoder",
    "StackCuboidCrossAttentionBlock",
    "CuboidTransformerDecoder",
]
