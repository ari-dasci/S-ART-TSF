"""Deformable attention for 1-D time series."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import LayerNormProxy


class DAttentionBaseline(nn.Module):
    """1-D Deformable Attention.

    Learns sparse sampling offsets from reference points along the
    temporal axis, then computes standard attention only at the sampled
    positions.
    """

    def __init__(
        self,
        q_size: int,
        kv_size: int,
        n_heads: int,
        n_head_channels: int,
        n_groups: int,
        attn_drop: float,
        proj_drop: float,
        stride: int,
        offset_range_factor: float,
        use_pe: bool,
        dwc_pe: bool,
        no_off: bool,
        fixed_pe: bool,
        ksize: int,
        log_cpb: bool,
    ) -> None:
        """Create the offset network, the Q/K/V/output projections and the position bias.

        Args:
            q_size: Length of the query sequence.
            kv_size: Length of the key/value sequence (recomputed from ``stride``).
            n_heads: Number of heads.
            n_head_channels: Width per head.
            n_groups: Offset groups (each predicts its own offsets).
            attn_drop: Dropout on the attention weights.
            proj_drop: Dropout after the output projection.
            stride: Stride of the offset network (sampling density).
            offset_range_factor: Scale of the predicted offsets.
            use_pe: Add a relative position bias.
            dwc_pe: Use a depth-wise convolution as position encoding.
            no_off: Freeze the offset network (sample at the reference points).
            fixed_pe: Use a learned, input-independent bias table.
            ksize: Kernel size of the offset network.
            log_cpb: Use a log-spaced continuous position bias (small MLP).
        """
        super().__init__()

        self.n_head_channels = n_head_channels
        self.scale = n_head_channels ** -0.5
        self.n_heads = n_heads
        self.q_size = q_size
        self.kv_size = q_size // stride if stride > 1 else q_size
        self.nc = n_head_channels * n_heads

        self.use_pe = use_pe
        self.fixed_pe = fixed_pe
        self.log_cpb = log_cpb
        self.dwc_pe = dwc_pe
        self.no_off = no_off
        self.offset_range_factor = offset_range_factor
        self.n_groups = n_groups
        self.n_group_channels = self.nc // self.n_groups
        self.n_group_heads = self.n_heads // self.n_groups
        self.stride = stride
        self.ksize = ksize

        kk = self.ksize
        pad_size = kk // 2 if kk != stride else 0

        # Offset prediction network
        self.conv_offset = nn.Sequential(
            nn.Conv1d(
                self.n_group_channels, self.n_group_channels,
                kk, stride, pad_size, groups=self.n_group_channels,
            ),
            LayerNormProxy(self.n_group_channels),
            nn.GELU(),
            nn.Conv1d(self.n_group_channels, 1, 1, 1, 0, bias=False),
        )
        if self.no_off:
            for m in self.conv_offset.parameters():
                m.requires_grad_(False)

        self.proj_q = nn.Conv1d(self.nc, self.nc, 1, 1, 0)
        self.proj_k = nn.Conv1d(self.nc, self.nc, 1, 1, 0)
        self.proj_v = nn.Conv1d(self.nc, self.nc, 1, 1, 0)
        self.proj_out = nn.Conv1d(self.nc, self.nc, 1, 1, 0)

        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop = nn.Dropout(attn_drop)

        if self.use_pe and not self.no_off:
            if self.dwc_pe:
                self.rpe_table = nn.Conv1d(
                    self.nc, self.nc, kernel_size=3, stride=1,
                    padding=1, groups=self.nc,
                )
            elif self.fixed_pe:
                self.rpe_table = nn.Parameter(
                    torch.zeros(self.n_heads, self.q_size, self.kv_size)
                )
                nn.init.trunc_normal_(self.rpe_table, std=0.01)
            elif self.log_cpb:
                self.rpe_table = nn.Sequential(
                    nn.Linear(1, 32, bias=True),
                    nn.ReLU(inplace=True),
                    nn.Linear(32, self.n_group_heads, bias=False),
                )
            else:
                self.rpe_table = nn.Parameter(
                    torch.zeros(self.n_heads, self.q_size * 2 - 1, 1)
                )
                nn.init.trunc_normal_(self.rpe_table, std=0.01)
        else:
            self.rpe_table = None

    # -------------------------------------------------------------- #
    #  Reference points and query grids
    # -------------------------------------------------------------- #

    @torch.no_grad()
    def _get_ref_points(self, L_key: int, B: int, dtype, device):
        """Return the reference points of the keys, normalised to ``[-1, 1]``.

        Args:
            L_key: Number of key positions.
            B: Batch size.
            dtype: Floating-point type.
            device: Device.

        Returns:
            Tensor ``(B * n_groups, L_key, 1, 1)``.
        """
        ref = torch.linspace(0.5, L_key - 0.5, L_key, dtype=dtype, device=device)
        ref = ref.div_(L_key - 1.0).mul_(2.0).sub_(1.0)
        ref = ref[None, :, None, None].expand(B * self.n_groups, -1, -1, -1)
        return ref

    @torch.no_grad()
    def _get_q_grid(self, L: int, B: int, dtype, device):
        """Return the query positions, normalised to ``[-1, 1]``.

        Args:
            L: Number of query positions.
            B: Batch size.
            dtype: Floating-point type.
            device: Device.

        Returns:
            Tensor ``(B * n_groups, L, 1, 1)``.
        """
        ref = torch.arange(0, L, dtype=dtype, device=device)
        ref = ref.div_(L - 1.0).mul_(2.0).sub_(1.0)
        ref = ref[None, :, None, None].expand(B * self.n_groups, -1, -1, -1)
        return ref

    # -------------------------------------------------------------- #
    #  Forward
    # -------------------------------------------------------------- #

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: ``(B, C, L)`` — channel-first 1-D features

        Returns:
            y: ``(B, C, L)``
            pos: sampled positions
            reference: reference grid
        """
        B, C, L = x.size()
        dtype, device = x.dtype, x.device

        q = self.proj_q(x)  # (B, nc, L)

        # Compute offsets per group
        q_off = q.reshape(B * self.n_groups, self.n_group_channels, L)
        offset = self.conv_offset(q_off).contiguous()  # (B*G, 1, Lk)
        Lk = offset.size(2)
        n_sample = Lk

        if self.offset_range_factor >= 0 and not self.no_off:
            offset_range = torch.tensor([1.0 / max(Lk - 1.0, 1.0)], device=device).reshape(1, 1, 1)
            offset = offset.tanh().mul(offset_range).mul(self.offset_range_factor)

        offset = offset.permute(0, 2, 1)  # (B*G, Lk, 1)
        reference = self._get_ref_points(Lk, B, dtype, device)  # (B*G, Lk, 1, 1)
        offset = offset.unsqueeze(-1)  # (B*G, Lk, 1, 1)

        if self.no_off:
            offset = offset.fill_(0.0)

        if self.offset_range_factor >= 0:
            pos = offset + reference
        else:
            pos = (offset + reference).clamp(-1.0, 1.0)

        # Sample features at learned positions
        if self.no_off:
            x_sampled = F.avg_pool1d(x, kernel_size=self.stride, stride=self.stride)
        else:
            pos_2 = pos.repeat(1, 1, 1, 2)
            pos_2[..., 1] = 0
            x_sampled = F.grid_sample(
                input=x.reshape(B * self.n_groups, self.n_group_channels, L, 1),
                grid=pos_2,
                mode="bilinear",
                align_corners=True,
            )

        x_sampled = x_sampled.squeeze(-1).reshape(B, C, n_sample)

        # Q / K / V
        q = q.reshape(B * self.n_heads, self.n_head_channels, L)
        k = self.proj_k(x_sampled).reshape(B * self.n_heads, self.n_head_channels, n_sample)
        v = self.proj_v(x_sampled).reshape(B * self.n_heads, self.n_head_channels, n_sample)

        attn = torch.einsum("b c m, b c n -> b m n", q, k).mul(self.scale)

        # Positional encoding bias
        residual_lepe = None
        if self.use_pe and (not self.no_off) and self.rpe_table is not None:
            if self.dwc_pe:
                residual_lepe = self.rpe_table(q.reshape(B, C, L)).reshape(
                    B * self.n_heads, self.n_head_channels, L
                )
            elif self.fixed_pe:
                attn_bias = self.rpe_table[None, ...].expand(B, -1, -1, -1)
                attn = attn + attn_bias.reshape(B * self.n_heads, L, n_sample)
            elif self.log_cpb:
                q_grid = self._get_q_grid(L, B, dtype, device)
                displacement = (
                    q_grid.reshape(B * self.n_groups, L, 1).unsqueeze(2)
                    - pos.reshape(B * self.n_groups, n_sample, 1).unsqueeze(1)
                ).mul(4.0)
                displacement = (
                    torch.sign(displacement)
                    * torch.log2(torch.abs(displacement) + 1.0)
                    / np.log2(8.0)
                )
                attn_bias = self.rpe_table(displacement)
                # rearrange (b m n h) -> (b h) m n
                attn_bias = attn_bias.permute(0, 3, 1, 2).reshape(
                    B * self.n_heads, L, n_sample
                )
                attn = attn + attn_bias
            else:
                rpe_bias = self.rpe_table[None, ...].expand(B, -1, -1, -1)
                q_grid = self._get_q_grid(L, B, dtype, device)
                displacement = (
                    q_grid.reshape(B * self.n_groups, L, 1).unsqueeze(2)
                    - pos.reshape(B * self.n_groups, n_sample, 1).unsqueeze(1)
                ).mul(0.5)
                displacement_2 = displacement.repeat(1, 1, 1, 2)
                displacement_2[..., 1] = 0
                attn_bias = F.grid_sample(
                    input=rpe_bias.reshape(
                        B * self.n_groups, self.n_group_heads,
                        self.q_size * 2 - 1, 1,
                    ),
                    grid=displacement_2,
                    mode="bilinear",
                    align_corners=True,
                )
                attn_bias = attn_bias.reshape(B * self.n_heads, L, n_sample)
                attn = attn + attn_bias

        attn = F.softmax(attn, dim=2)
        attn = self.attn_drop(attn)

        out = torch.einsum("b m n, b c n -> b c m", attn, v)
        if residual_lepe is not None:
            out = out + residual_lepe
        out = out.reshape(B, C, L)
        y = self.proj_drop(self.proj_out(out))

        return y, pos.reshape(B, self.n_groups, Lk, 1), reference.reshape(B, self.n_groups, Lk, 1)
