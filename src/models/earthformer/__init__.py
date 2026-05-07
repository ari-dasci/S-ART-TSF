"""
Earthformer — Exploring Space-Time Transformers for Earth System
Forecasting (NeurIPS 2022).

This sub-package provides dual-mode support:

**3D mode** (spatiotemporal ``(B, T, H, W, C)``):
- Cuboid attention, PatchMerging3D, Upsample3D, etc.

**1D mode** (tabular time series ``(B, T, C)``):
- Window attention, PatchMerging1D, Upsample1D, etc.

Exports:
* :class:`EarthformerConfig` — configuration dataclass.
* :class:`Earthformer` — the full model (auto/1d/3d modes).

3D modules:
* :class:`PosEmbed`, :class:`PatchMerging3D`, :class:`Upsample3DLayer`
* :class:`InitialEncoder`, :class:`FinalDecoder`
* :class:`CuboidSelfAttentionLayer`, :class:`CuboidCrossAttentionLayer`
* :class:`StackCuboidSelfAttentionBlock`, :class:`CuboidTransformerEncoder`
* :class:`StackCuboidCrossAttentionBlock`, :class:`CuboidTransformerDecoder`

1D modules:
* :class:`PosEmbed1D`, :class:`PatchMerging1D`, :class:`Upsample1DLayer`
* :class:`InitialEncoder1D`, :class:`FinalDecoder1D`
* :class:`WindowSelfAttentionLayer`, :class:`WindowCrossAttentionLayer`
* :class:`StackWindowSelfAttentionBlock`, :class:`WindowTransformerEncoder`
* :class:`StackWindowCrossAttentionBlock`, :class:`WindowTransformerDecoder`

Shared:
* :class:`PositionwiseFFN`
* :func:`cuboid_reorder`, :func:`cuboid_reorder_reverse`
* :func:`window_reorder`, :func:`window_reorder_reverse`
"""

from .config import EarthformerConfig
from .model import Earthformer

# 3D embed modules
from .embed import (
    PosEmbed,
    PatchMerging3D,
    Upsample3DLayer,
    InitialEncoder,
    FinalDecoder,
)

# 1D embed modules
from .embed import (
    PosEmbed1D,
    PatchMerging1D,
    Upsample1DLayer,
    InitialEncoder1D,
    FinalDecoder1D,
)

# 3D attention
from .attention import (
    CuboidSelfAttentionLayer,
    CuboidCrossAttentionLayer,
    cuboid_reorder,
    cuboid_reorder_reverse,
)

# 1D attention
from .attention import (
    WindowSelfAttentionLayer,
    WindowCrossAttentionLayer,
    window_reorder,
    window_reorder_reverse,
)

# 3D encoder/decoder
from .encoder import (
    PositionwiseFFN,
    StackCuboidSelfAttentionBlock,
    CuboidTransformerEncoder,
)
from .decoder import (
    StackCuboidCrossAttentionBlock,
    CuboidTransformerDecoder,
)

# 1D encoder/decoder
from .encoder import (
    StackWindowSelfAttentionBlock,
    WindowTransformerEncoder,
)
from .decoder import (
    StackWindowCrossAttentionBlock,
    WindowTransformerDecoder,
)

__all__ = [
    # Core
    "EarthformerConfig",
    "Earthformer",
    # 3D embed
    "PosEmbed",
    "PatchMerging3D",
    "Upsample3DLayer",
    "InitialEncoder",
    "FinalDecoder",
    # 1D embed
    "PosEmbed1D",
    "PatchMerging1D",
    "Upsample1DLayer",
    "InitialEncoder1D",
    "FinalDecoder1D",
    # 3D attention
    "CuboidSelfAttentionLayer",
    "CuboidCrossAttentionLayer",
    "cuboid_reorder",
    "cuboid_reorder_reverse",
    # 1D attention
    "WindowSelfAttentionLayer",
    "WindowCrossAttentionLayer",
    "window_reorder",
    "window_reorder_reverse",
    # Shared
    "PositionwiseFFN",
    # 3D encoder/decoder
    "StackCuboidSelfAttentionBlock",
    "CuboidTransformerEncoder",
    "StackCuboidCrossAttentionBlock",
    "CuboidTransformerDecoder",
    # 1D encoder/decoder
    "StackWindowSelfAttentionBlock",
    "WindowTransformerEncoder",
    "StackWindowCrossAttentionBlock",
    "WindowTransformerDecoder",
]
