"""Stage block for DeformableTST."""

import torch
import torch.nn as nn

from src.utils.helpers import DropPath
from src.models.deformable_tst.attention import DAttentionBaseline
from src.models.deformable_tst.modules import (
    LayerNormProxy,
    LayerScale,
    LPU,
    TransformerMLPWithConv,
)


class Stage(nn.Module):
    """One processing stage: stack of (LPU + DAttention + FFN) blocks."""

    def __init__(
        self,
        fmap_size: int,
        dim_embed: int,
        depths: int,
        drop_path_rate: list[float],
        layer_scale_value: float,
        use_pe: bool,
        use_lpu: bool,
        local_kernel_size: int,
        expansion: int,
        drop: float,
        use_dwc_mlp: bool,
        heads: int,
        attn_drop: float,
        proj_drop: float,
        stage_spec: str,
        window_size: int,
        nat_ksize: int,
        ksize: int,
        stride: int,
        n_groups: int,
        offset_range_factor: float,
        no_off: bool,
        dwc_pe: bool,
        fixed_pe: bool,
        log_cpb: bool,
    ) -> None:
        super().__init__()

        hc = dim_embed // heads
        assert dim_embed == heads * hc
        self.depths = depths
        self.use_lpu = use_lpu

        self.layer_norms = nn.ModuleList(
            [LayerNormProxy(dim_embed) for _ in range(2 * depths)]
        )

        self.local_perception_units = nn.ModuleList([
            LPU(dim_embed, local_kernel_size) if use_lpu else nn.Identity()
            for _ in range(depths)
        ])

        self.attns = nn.ModuleList()
        self.drop_path = nn.ModuleList()

        for i in range(depths):
            self.attns.append(
                DAttentionBaseline(
                    fmap_size, fmap_size, heads, hc, n_groups,
                    attn_drop, proj_drop, stride, offset_range_factor,
                    use_pe, dwc_pe, no_off, fixed_pe, ksize, log_cpb,
                )
            )
            self.drop_path.append(
                DropPath(drop_path_rate[i]) if drop_path_rate[i] > 0.0 else nn.Identity()
            )

        self.mlps = nn.ModuleList([
            TransformerMLPWithConv(dim_embed, expansion, drop, local_kernel_size)
            if use_dwc_mlp
            else nn.Identity()
            for _ in range(depths)
        ])

        self.layer_scales = nn.ModuleList([
            LayerScale(dim_embed, init_values=layer_scale_value)
            if layer_scale_value > 0.0
            else nn.Identity()
            for _ in range(2 * depths)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ``(B, C, L)``

        Returns:
            ``(B, C, L)``
        """
        for d in range(self.depths):
            if self.use_lpu:
                x = self.local_perception_units[d](x.contiguous())

            x0 = x
            x_attn, _pos, _ref = self.attns[d](self.layer_norms[2 * d](x))
            x = self.drop_path[d](self.layer_scales[2 * d](x_attn)) + x0

            x0 = x
            x_mlp = self.mlps[d](self.layer_norms[2 * d + 1](x))
            x = self.drop_path[d](self.layer_scales[2 * d + 1](x_mlp)) + x0

        return x
