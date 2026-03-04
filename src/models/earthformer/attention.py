"""
Earthformer cuboid attention.

Implements the core cuboid-attention primitives:

- ``cuboid_reorder`` / ``cuboid_reorder_reverse`` – partition a 5-D
  tensor into non-overlapping cuboids using *local* (``'l'``) or
  *dilated* (``'d'``) strategies along each of the T, H, W axes.
- ``masked_softmax`` – softmax with an optional boolean mask.
- ``compute_cuboid_self_attention_mask`` – shift-window self-attention
  mask.
- ``compute_cuboid_cross_attention_mask`` – cross-attention mask with
  temporal decomposition.
- ``CuboidSelfAttentionLayer`` – one layer of cuboid self-attention.
- ``CuboidCrossAttentionLayer`` – one layer of cuboid cross-attention.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embed import (
    _generalize_padding,
    get_norm_layer,
)


# ====================================================================
# Cuboid reorder helpers
# ====================================================================

def _update_cuboid_size_shift_size(
    data_shape: Tuple[int, int, int],
    cuboid_size: Tuple[int, int, int],
    shift_size: Tuple[int, int, int],
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Clamp cuboid / shift sizes so they don't exceed *data_shape*.

    Args:
        data_shape: ``(T, H, W)``
        cuboid_size: ``(Bt, Bh, Bw)``
        shift_size: ``(St, Sh, Sw)``

    Returns:
        (new_cuboid_size, new_shift_size)
    """
    new_cs = list(cuboid_size)
    new_ss = list(shift_size)
    for i in range(3):
        if new_cs[i] >= data_shape[i]:
            new_cs[i] = data_shape[i]
            new_ss[i] = 0
    return tuple(new_cs), tuple(new_ss)  # type: ignore[return-value]


def cuboid_reorder(
    data: torch.Tensor,
    cuboid_size: Tuple[int, int, int],
    strategy: Tuple[str, str, str],
) -> torch.Tensor:
    """Partition ``(B, T, H, W, C)`` into non-overlapping cuboids.

    For each axis, the strategy can be:

    - ``'l'`` (*local*) – group contiguous slices.
    - ``'d'`` (*dilated*) – interleave slices with stride ``cuboid_size``.

    Args:
        data: ``(B, T, H, W, C)``
        cuboid_size: ``(Bt, Bh, Bw)``
        strategy: ``('l'|'d', 'l'|'d', 'l'|'d')``

    Returns:
        ``(B, num_cuboids, cuboid_volume, C)``

    Dimension key:
        * ``num_cuboids = (T/Bt) * (H/Bh) * (W/Bw)``
        * ``cuboid_volume = Bt * Bh * Bw``
    """
    B, T, H, W, C = data.shape
    Bt, Bh, Bw = cuboid_size
    nT, nH, nW = T // Bt, H // Bh, W // Bw

    # Reshape: (B, nT, Bt, nH, Bh, nW, Bw, C)
    x = data.reshape(B, nT, Bt, nH, Bh, nW, Bw, C)

    # Build permutation depending on strategy
    # Axes: 0=B, 1=nT, 2=Bt, 3=nH, 4=Bh, 5=nW, 6=Bw, 7=C
    #
    # The output order should be:
    #   cuboid_index dims ... , inner_element dims ..., C
    #
    # local  => cuboid_index = n* , inner_element = B*
    # dilated => cuboid_index = B* , inner_element = n*
    #
    # For T: local  -> (nT, Bt)  =>  nT first, Bt inner
    #         dilated -> (Bt, nT)  =>  Bt first, nT inner

    outer_t = (1, 2) if strategy[0] == "l" else (2, 1)  # (cuboid_idx, inner)
    outer_h = (3, 4) if strategy[1] == "l" else (4, 3)
    outer_w = (5, 6) if strategy[2] == "l" else (6, 5)

    perm = (0,) + (outer_t[0], outer_h[0], outer_w[0],
                    outer_t[1], outer_h[1], outer_w[1]) + (7,)
    x = x.permute(*perm).contiguous()
    return x.reshape(B, nT * nH * nW, Bt * Bh * Bw, C)


def cuboid_reorder_reverse(
    data: torch.Tensor,
    cuboid_size: Tuple[int, int, int],
    strategy: Tuple[str, str, str],
    orig_data_shape: Tuple[int, int, int, int, int],
) -> torch.Tensor:
    """Reverse :func:`cuboid_reorder`.

    Args:
        data: ``(B, num_cuboids, cuboid_volume, C)``
        cuboid_size: ``(Bt, Bh, Bw)``
        strategy: ``('l'|'d', 'l'|'d', 'l'|'d')``
        orig_data_shape: ``(B, T, H, W, C)``

    Returns:
        ``(B, T, H, W, C)``
    """
    B, T, H, W, C = orig_data_shape
    Bt, Bh, Bw = cuboid_size
    nT, nH, nW = T // Bt, H // Bh, W // Bw

    # Reverse permutation
    outer_t = (1, 2) if strategy[0] == "l" else (2, 1)
    outer_h = (3, 4) if strategy[1] == "l" else (4, 3)
    outer_w = (5, 6) if strategy[2] == "l" else (6, 5)

    fwd_perm = (0,) + (outer_t[0], outer_h[0], outer_w[0],
                        outer_t[1], outer_h[1], outer_w[1]) + (7,)
    # Compute inverse perm
    inv_perm = [0] * 8
    for i, p in enumerate(fwd_perm):
        inv_perm[p] = i

    # Determine shape after forward permute
    # After reshape: (B, nT, Bt, nH, Bh, nW, Bw, C)
    # After fwd perm it becomes something like (B, ?, ?, ?, ?, ?, ?, C)
    # We reshape data back to the permuted shape, then inv perm
    # The permuted shape axes have sizes determined by fwd_perm mapping
    sizes = [B, nT, Bt, nH, Bh, nW, Bw, C]
    perm_sizes = [sizes[fwd_perm[i]] for i in range(8)]

    x = data.reshape(*perm_sizes)
    x = x.permute(*inv_perm).contiguous()
    return x.reshape(B, T, H, W, C)


# ====================================================================
# Masked softmax
# ====================================================================

def masked_softmax(
    att: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Softmax with optional boolean mask.

    Where *mask* is ``True`` the corresponding attention logit is set to
    ``-1e18`` before the softmax.

    Args:
        att: ``(…, S)``  attention logits.
        mask: ``(…, S)`` boolean mask or ``None``.

    Returns:
        Normalised attention weights, same shape as *att*.
    """
    if mask is not None:
        att = att.masked_fill(mask, -1e18)
    return F.softmax(att, dim=-1)


# ====================================================================
# Self-attention mask (shifted window)
# ====================================================================

def compute_cuboid_self_attention_mask(
    data_shape: Tuple[int, int, int],
    cuboid_size: Tuple[int, int, int],
    shift_size: Tuple[int, int, int],
    strategy: Tuple[str, str, str],
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Compute the self-attention mask for shifted-window cuboid attention.

    When *shift_size* is all zeros, returns ``None`` (no masking needed).

    Args:
        data_shape: ``(T, H, W)``
        cuboid_size: ``(Bt, Bh, Bw)``
        shift_size: ``(St, Sh, Sw)``
        strategy: ``('l'|'d', …)``
        device: Torch device.

    Returns:
        Boolean mask ``(1, num_cuboids, cuboid_vol, cuboid_vol)`` or
        ``None``.
    """
    if all(s == 0 for s in shift_size):
        return None

    T, H, W = data_shape
    Bt, Bh, Bw = cuboid_size

    # Create an index volume
    img_mask = torch.zeros((1, T, H, W, 1), device=device)
    cnt = 0
    for t_slice in (
        slice(0, -shift_size[0]) if shift_size[0] > 0 else slice(0, T),
        slice(-shift_size[0], None) if shift_size[0] > 0 else slice(0, 0),
    ):
        for h_slice in (
            slice(0, -shift_size[1]) if shift_size[1] > 0 else slice(0, H),
            slice(-shift_size[1], None) if shift_size[1] > 0 else slice(0, 0),
        ):
            for w_slice in (
                slice(0, -shift_size[2]) if shift_size[2] > 0 else slice(0, W),
                slice(-shift_size[2], None) if shift_size[2] > 0 else slice(0, 0),
            ):
                if t_slice.stop == 0 or h_slice.stop == 0 or w_slice.stop == 0:
                    continue
                img_mask[:, t_slice, h_slice, w_slice, :] = cnt
                cnt += 1

    # Reorder using the same cuboid partitioning
    mask_cuboids = cuboid_reorder(img_mask, cuboid_size, strategy)
    # mask_cuboids: (1, num_cuboids, vol, 1)
    mask_cuboids = mask_cuboids.squeeze(-1)  # (1, num_cuboids, vol)
    # Pairwise comparison
    attn_mask = mask_cuboids.unsqueeze(-1) - mask_cuboids.unsqueeze(-2)
    attn_mask = attn_mask != 0  # True where masked
    return attn_mask  # (1, num_cuboids, vol, vol)


# ====================================================================
# Cross-attention mask
# ====================================================================

def compute_cuboid_cross_attention_mask(
    mem_shape: Tuple[int, int, int],
    x_shape: Tuple[int, int, int],
    cuboid_hw: Tuple[int, int],
    shift_hw: Tuple[int, int],
    strategy: Tuple[str, str, str],
    n_temporal: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Compute cross-attention mask for cuboid cross-attention.

    Returns ``None`` when no masking is needed.

    Args:
        mem_shape: ``(T_mem, H, W)``
        x_shape: ``(T_x, H, W)``
        cuboid_hw: ``(Bh, Bw)``
        shift_hw: ``(Sh, Sw)``
        strategy: ``('l'|'d', 'l'|'d', 'l'|'d')`` for the cross attention.
        n_temporal: Temporal grouping factor.
        device: Torch device.

    Returns:
        Boolean mask or ``None``.
    """
    if all(s == 0 for s in shift_hw):
        return None

    T_mem, H, W = mem_shape
    T_x, _, _ = x_shape
    Bh, Bw = cuboid_hw

    # Build spatial mask for the shift
    img_mask = torch.zeros((1, 1, H, W, 1), device=device)
    cnt = 0
    for h_slice in (
        slice(0, -shift_hw[0]) if shift_hw[0] > 0 else slice(0, H),
        slice(-shift_hw[0], None) if shift_hw[0] > 0 else slice(0, 0),
    ):
        for w_slice in (
            slice(0, -shift_hw[1]) if shift_hw[1] > 0 else slice(0, W),
            slice(-shift_hw[1], None) if shift_hw[1] > 0 else slice(0, 0),
        ):
            if h_slice.stop == 0 or w_slice.stop == 0:
                continue
            img_mask[:, :, h_slice, w_slice, :] = cnt
            cnt += 1

    # Expand to mem and x temporal dimensions
    mem_mask = img_mask.expand(1, T_mem, -1, -1, -1)
    x_mask = img_mask.expand(1, T_x, -1, -1, -1)

    # Cuboid reorder with n_temporal as Bt
    mem_cuboid_size = (n_temporal, Bh, Bw)
    x_cuboid_size = (n_temporal, Bh, Bw)

    # Adjust sizes
    mem_cuboid_size, _ = _update_cuboid_size_shift_size(
        (T_mem, H, W), mem_cuboid_size, (0, 0, 0)
    )
    x_cuboid_size, _ = _update_cuboid_size_shift_size(
        (T_x, H, W), x_cuboid_size, (0, 0, 0)
    )

    # Reorder
    mem_reordered = cuboid_reorder(mem_mask, mem_cuboid_size, strategy)
    x_reordered = cuboid_reorder(x_mask, x_cuboid_size, strategy)

    # (1, num_cuboids, vol_mem, 1) vs (1, num_cuboids, 1, vol_x)
    mem_r = mem_reordered.squeeze(-1)
    x_r = x_reordered.squeeze(-1)
    attn_mask = x_r.unsqueeze(-1) - mem_r.unsqueeze(-2)
    attn_mask = attn_mask != 0
    return attn_mask


# ====================================================================
# CuboidSelfAttentionLayer
# ====================================================================

class CuboidSelfAttentionLayer(nn.Module):
    """One layer of cuboid self-attention.

    Applies multi-head self-attention within non-overlapping cuboid
    partitions of a 5-D spatiotemporal tensor.  Supports local /
    dilated decomposition strategies, shifted-window masking, and
    optional relative position bias.

    Args:
        dim: Channel dimension.
        cuboid_size: ``(Bt, Bh, Bw)`` cuboid shape.
        shift_size: ``(St, Sh, Sw)`` shift for shifted-window attention.
        strategy: ``('l'|'d', 'l'|'d', 'l'|'d')``.
        padding_type: Padding strategy.
        num_heads: Number of attention heads.
        attn_drop: Attention dropout probability.
        proj_drop: Output projection dropout probability.
        use_final_proj: Whether to apply a final linear projection.
        use_relative_pos: Whether to add learnable relative position bias.
        qkv_bias: Whether QKV projections have bias.
        qk_scale: Custom scale factor for attention (default:
            ``head_dim ** -0.5``).
    """

    def __init__(
        self,
        dim: int,
        cuboid_size: Tuple[int, int, int] = (2, 7, 7),
        shift_size: Tuple[int, int, int] = (0, 0, 0),
        strategy: Tuple[str, str, str] = ("l", "l", "l"),
        padding_type: str = "ignore",
        num_heads: int = 4,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_final_proj: bool = True,
        use_relative_pos: bool = True,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.dim = dim
        self.cuboid_size = cuboid_size
        self.shift_size = shift_size
        self.strategy = strategy
        self.padding_type = padding_type
        self.use_final_proj = use_final_proj
        self.use_relative_pos = use_relative_pos

        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # Relative position bias
        if use_relative_pos:
            Bt, Bh, Bw = cuboid_size
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros(
                    (2 * Bt - 1) * (2 * Bh - 1) * (2 * Bw - 1), num_heads
                )
            )
            nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

            coords_t = torch.arange(Bt)
            coords_h = torch.arange(Bh)
            coords_w = torch.arange(Bw)
            coords = torch.stack(
                torch.meshgrid(coords_t, coords_h, coords_w, indexing="ij")
            )  # (3, Bt, Bh, Bw)
            coords_flat = coords.flatten(1)  # (3, Bt*Bh*Bw)
            relative_coords = (
                coords_flat[:, :, None] - coords_flat[:, None, :]
            )  # (3, V, V) where V = Bt*Bh*Bw
            relative_coords[0] += Bt - 1
            relative_coords[1] += Bh - 1
            relative_coords[2] += Bw - 1
            relative_coords[0] *= (2 * Bh - 1) * (2 * Bw - 1)
            relative_coords[1] *= 2 * Bw - 1
            relative_position_index = relative_coords.sum(0)  # (V, V)
            self.register_buffer(
                "relative_position_index", relative_position_index
            )

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        if use_final_proj:
            self.proj = nn.Linear(dim, dim)
            self.proj_drop_layer = nn.Dropout(proj_drop)

        self.norm = get_norm_layer("layer_norm", in_channels=dim)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply cuboid self-attention.

        Args:
            x: ``(B, T, H, W, C)``

        Returns:
            ``(B, T, H, W, C)``

        Dimension key (inside attention):
            * ``num_cuboids = nT × nH × nW``
            * ``V = Bt × Bh × Bw``  (cuboid volume)
            * ``H_a``               (attention heads)
            * ``D = C / H_a``       (head dimension)
        """
        B, T, H, W, C = x.shape
        assert C == self.dim

        # Adjust cuboid / shift sizes for the current input resolution
        cuboid_size, shift_size = _update_cuboid_size_shift_size(
            (T, H, W), self.cuboid_size, self.shift_size
        )
        Bt, Bh, Bw = cuboid_size

        # Pre-norm
        residual = x
        x = self.norm(x)

        # Pad so that T, H, W are divisible by Bt, Bh, Bw
        pad_t = (Bt - T % Bt) % Bt
        pad_h = (Bh - H % Bh) % Bh
        pad_w = (Bw - W % Bw) % Bw
        if pad_t or pad_h or pad_w:
            x = _generalize_padding(x, pad_t, pad_h, pad_w, self.padding_type)
        Tp, Hp, Wp = x.shape[1], x.shape[2], x.shape[3]

        # Shift
        if any(s > 0 for s in shift_size):
            x = torch.roll(
                x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]),
                dims=(1, 2, 3),
            )

        # Cuboid reorder: (B, num_cuboids, V, C)
        x = cuboid_reorder(x, cuboid_size, self.strategy)
        # x: (B, N, V, C)
        _, N, V, _ = x.shape

        # QKV
        qkv = (
            self.qkv(x)
            .reshape(B, N, V, 3, self.num_heads, C // self.num_heads)
            .permute(3, 0, 1, 4, 2, 5)
        )
        # qkv: (3, B, N, H_a, V, D)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention weights: (B, N, H_a, V, V)
        att = (q @ k.transpose(-2, -1)) * self.scale

        # Relative position bias
        if self.use_relative_pos:
            Bt_cur, Bh_cur, Bw_cur = cuboid_size
            V_cur = Bt_cur * Bh_cur * Bw_cur
            if V_cur == self.relative_position_index.shape[0]:
                rel_pos_bias = self.relative_position_bias_table[
                    self.relative_position_index.reshape(-1)
                ].reshape(V_cur, V_cur, -1)
                att = att + rel_pos_bias.permute(2, 0, 1).unsqueeze(0).unsqueeze(0)

        # Shift mask
        mask = compute_cuboid_self_attention_mask(
            (Tp, Hp, Wp), cuboid_size, shift_size, self.strategy, x.device
        )
        if mask is not None:
            # mask: (1, N, V, V) → broadcast over heads
            att = masked_softmax(att, mask.unsqueeze(2))
        else:
            att = F.softmax(att, dim=-1)

        att = self.attn_drop(att)

        # Weighted sum: (B, N, H_a, V, D)
        out = (att @ v).transpose(2, 3).reshape(B, N, V, C)

        # Final projection
        if self.use_final_proj:
            out = self.proj_drop_layer(self.proj(out))

        # Reverse cuboid reorder
        out = cuboid_reorder_reverse(
            out, cuboid_size, self.strategy, (B, Tp, Hp, Wp, C)
        )

        # Reverse shift
        if any(s > 0 for s in shift_size):
            out = torch.roll(
                out,
                shifts=(shift_size[0], shift_size[1], shift_size[2]),
                dims=(1, 2, 3),
            )

        # Remove padding
        out = out[:, :T, :H, :W, :]

        return out + residual

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(dim={self.dim}, "
            f"cuboid_size={self.cuboid_size}, shift_size={self.shift_size}, "
            f"strategy={self.strategy}, num_heads={self.num_heads})"
        )


# ====================================================================
# CuboidCrossAttentionLayer
# ====================================================================

class CuboidCrossAttentionLayer(nn.Module):
    """One layer of cuboid cross-attention.

    Queries come from the decoder tensor *x*, keys/values from an
    encoder memory *mem*.  The spatial dimensions are decomposed into
    cuboids with a configurable temporal grouping factor *n_temporal*.

    Args:
        dim: Channel dimension.
        cuboid_hw: ``(Bh, Bw)`` spatial cuboid shape.
        shift_hw: ``(Sh, Sw)`` shift for shifted-window masking.
        strategy: ``('l'|'d', 'l'|'d', 'l'|'d')``.
        n_temporal: Number of temporal frames grouped in each cuboid.
        padding_type: Padding strategy.
        num_heads: Number of attention heads.
        attn_drop: Attention dropout.
        proj_drop: Output projection dropout.
        max_temporal_relative: Maximum temporal offset for relative
            position bias.
        use_relative_pos: Use learnable relative position bias.
        qkv_bias: Bias on Q/KV projections.
        qk_scale: Custom attention scale.
    """

    def __init__(
        self,
        dim: int,
        cuboid_hw: Tuple[int, int] = (7, 7),
        shift_hw: Tuple[int, int] = (0, 0),
        strategy: Tuple[str, str, str] = ("l", "l", "l"),
        n_temporal: int = 1,
        padding_type: str = "ignore",
        num_heads: int = 4,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        max_temporal_relative: int = 50,
        use_relative_pos: bool = True,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.dim = dim
        self.cuboid_hw = cuboid_hw
        self.shift_hw = shift_hw
        self.strategy = strategy
        self.n_temporal = n_temporal
        self.padding_type = padding_type
        self.use_relative_pos = use_relative_pos
        self.max_temporal_relative = max_temporal_relative

        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # Relative position bias for cross-attention
        if use_relative_pos:
            Bh, Bw = cuboid_hw
            table_size = (
                (2 * max_temporal_relative - 1)
                * (2 * Bh - 1)
                * (2 * Bw - 1)
            )
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros(table_size, num_heads)
            )
            nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Separate Q and KV projections (decoder vs. encoder)
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_layer = nn.Dropout(proj_drop)

        self.norm = get_norm_layer("layer_norm", in_channels=dim)

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
    ) -> torch.Tensor:
        """Apply cuboid cross-attention.

        Args:
            x: Decoder features ``(B, T_x, H, W, C)``.
            mem: Encoder memory ``(B, T_mem, H, W, C)``.

        Returns:
            ``(B, T_x, H, W, C)``

        Dimension key:
            * ``N`` – number of cuboids
            * ``V_x`` – cuboid volume for x
            * ``V_m`` – cuboid volume for mem
            * ``H_a`` – attention heads
            * ``D = C / H_a``
        """
        B, T_x, H_x, W_x, C = x.shape
        _, T_mem, H_mem, W_mem, _ = mem.shape

        # Pre-norm
        residual = x
        x = self.norm(x)

        n_temporal = min(self.n_temporal, T_x, T_mem)
        Bh = min(self.cuboid_hw[0], H_x)
        Bw = min(self.cuboid_hw[1], W_x)

        # Pad spatially
        pad_h = (Bh - H_x % Bh) % Bh
        pad_w = (Bw - W_x % Bw) % Bw
        if pad_h or pad_w:
            x = _generalize_padding(x, 0, pad_h, pad_w, self.padding_type)
            mem = _generalize_padding(mem, 0, pad_h, pad_w, self.padding_type)

        Hp = H_x + pad_h
        Wp = W_x + pad_w

        # Pad temporal for n_temporal divisibility
        pad_t_x = (n_temporal - T_x % n_temporal) % n_temporal
        pad_t_mem = (n_temporal - T_mem % n_temporal) % n_temporal
        if pad_t_x:
            x = _generalize_padding(x, pad_t_x, 0, 0, self.padding_type)
        if pad_t_mem:
            mem = _generalize_padding(mem, pad_t_mem, 0, 0, self.padding_type)

        T_x_p = T_x + pad_t_x
        T_mem_p = T_mem + pad_t_mem

        # Shift spatial
        if any(s > 0 for s in self.shift_hw):
            x = torch.roll(x, shifts=(-self.shift_hw[0], -self.shift_hw[1]), dims=(2, 3))
            mem = torch.roll(mem, shifts=(-self.shift_hw[0], -self.shift_hw[1]), dims=(2, 3))

        # -- Separate temporal grouping from spatial cuboid reorder --
        # Group temporal frames: (B, T_p/n_temporal, n_temporal, H, W, C)
        nT_x = T_x_p // n_temporal
        nT_m = T_mem_p // n_temporal
        nH, nW = Hp // Bh, Wp // Bw

        # Strategy for spatial decomposition
        s_h, s_w = self.strategy[1], self.strategy[2]

        # x: (B, nT_x, n_temporal, Hp, Wp, C)
        x = x.reshape(B, nT_x, n_temporal, Hp, Wp, C)
        mem = mem.reshape(B, nT_m, n_temporal, Hp, Wp, C)

        # Spatial reorder within each temporal group
        # → (B, nT_x, n_temporal, nH, Bh, nW, Bw, C)
        x = x.reshape(B, nT_x, n_temporal, nH, Bh, nW, Bw, C)
        mem = mem.reshape(B, nT_m, n_temporal, nH, Bh, nW, Bw, C)

        # axes: 0=B, 1=nT, 2=nt, 3=nH, 4=Bh, 5=nW, 6=Bw, 7=C
        # For spatial: local -> (nH,Bh), dilated -> (Bh,nH)
        h_outer = (3, 4) if s_h == "l" else (4, 3)
        w_outer = (5, 6) if s_w == "l" else (6, 5)

        perm = (0, 1, h_outer[0], w_outer[0], 2, h_outer[1], w_outer[1], 7)
        x = x.permute(*perm).contiguous()
        mem = mem.permute(*perm).contiguous()
        # shape: (B, nT, nH_or_Bh, nW_or_Bw, n_temporal, Bh_or_nH, Bw_or_nW, C)

        N_spatial = nH * nW
        V_x = n_temporal * Bh * Bw
        V_m = n_temporal * Bh * Bw

        # Merge temporal-groups and spatial-cuboids into a single cuboid dim
        # (B, nT_x * N_spatial, V_x, C)  and  (B, nT_m * N_spatial, V_m, C)
        x = x.reshape(B, nT_x * N_spatial, V_x, C)
        mem = mem.reshape(B, nT_m * N_spatial, V_m, C)

        # For cross-attention: pair up temporal groups to spatial cuboids
        # We need Q cuboids and KV cuboids to correspond.
        # Reshape to (B * N_spatial, nT_x, V_x, C) and
        #            (B * N_spatial, nT_m, V_m, C)
        x = x.reshape(B, nT_x, N_spatial, V_x, C).permute(0, 2, 1, 3, 4)
        x = x.reshape(B * N_spatial, nT_x, V_x, C)
        mem = mem.reshape(B, nT_m, N_spatial, V_m, C).permute(0, 2, 1, 3, 4)
        mem = mem.reshape(B * N_spatial, nT_m, V_m, C)

        # Merge temporal groups into the cuboid-volume:
        # Q: (B*N_spatial, nT_x * V_x, C)
        # KV: (B*N_spatial, nT_m * V_m, C)
        x_flat = x.reshape(B * N_spatial, nT_x * V_x, C)
        mem_flat = mem.reshape(B * N_spatial, nT_m * V_m, C)

        # Q from x, KV from mem
        head_dim = C // self.num_heads
        q = (
            self.q_proj(x_flat)
            .reshape(B * N_spatial, nT_x * V_x, self.num_heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        # q: (B*N_spatial, H_a, nT_x*V_x, D)
        kv = (
            self.kv_proj(mem_flat)
            .reshape(B * N_spatial, nT_m * V_m, 2, self.num_heads, head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv[0], kv[1]
        # k, v: (B*N_spatial, H_a, nT_m*V_m, D)

        # Attention: (B*N_spatial, H_a, nT_x*V_x, nT_m*V_m)
        att = (q @ k.transpose(-2, -1)) * self.scale
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        out = (att @ v).permute(0, 2, 1, 3).reshape(
            B * N_spatial, nT_x * V_x, C
        )
        out = self.proj_drop_layer(self.proj(out))

        # Reshape back: (B, N_spatial, nT_x, V_x, C)
        out = out.reshape(B * N_spatial, nT_x, V_x, C)
        out = out.reshape(B, N_spatial, nT_x, V_x, C)
        out = out.permute(0, 2, 1, 3, 4)  # (B, nT_x, N_spatial, V_x, C)
        out = out.reshape(B, nT_x * N_spatial, V_x, C)

        # Reverse spatial reorder
        # We need to undo the permutation done above
        # Reconstruct from (B, nT_x, nH/Bh, nW/Bw, n_temporal, Bh/nH, Bw/nW, C)
        inv_perm = [0] * 8
        for idx, p in enumerate(perm):
            inv_perm[p] = idx

        out = out.reshape(B, nT_x * N_spatial, V_x, C)
        # unmerge back to (B, nT_x, spatial_outer_0, spatial_outer_1,
        #                  n_temporal, spatial_inner_0, spatial_inner_1, C)
        # The perm-shape sizes:
        perm_sizes_x = [B, nT_x]
        # h_outer[0]: 3=nH or 4=Bh, w_outer[0]: 5=nW or 6=Bw
        dim_map = {3: nH, 4: Bh, 5: nW, 6: Bw}
        perm_sizes_x.append(dim_map[h_outer[0]])
        perm_sizes_x.append(dim_map[w_outer[0]])
        perm_sizes_x.append(n_temporal)
        perm_sizes_x.append(dim_map[h_outer[1]])
        perm_sizes_x.append(dim_map[w_outer[1]])
        perm_sizes_x.append(C)

        out = out.reshape(*perm_sizes_x)
        out = out.permute(*inv_perm).contiguous()
        # Now: (B, nT_x, n_temporal, nH, Bh, nW, Bw, C)
        out = out.reshape(B, T_x_p, Hp, Wp, C)

        # Reverse shift
        if any(s > 0 for s in self.shift_hw):
            out = torch.roll(out, shifts=(self.shift_hw[0], self.shift_hw[1]), dims=(2, 3))

        # Remove padding
        out = out[:, :T_x, :H_x, :W_x, :]

        return out + residual

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(dim={self.dim}, "
            f"cuboid_hw={self.cuboid_hw}, shift_hw={self.shift_hw}, "
            f"strategy={self.strategy}, n_temporal={self.n_temporal}, "
            f"num_heads={self.num_heads})"
        )
