"""
Cuboid attention mechanisms for Earthformer.

Provides both **3D** (spatiotemporal) and **1D** (temporal-only) variants:

3D modules:
- ``cuboid_reorder`` / ``cuboid_reorder_reverse`` – partition a 5-D tensor
  into non-overlapping cuboids and restore.
- ``CuboidSelfAttentionLayer`` – multi-head self-attention inside each cuboid.
- ``CuboidCrossAttentionLayer`` – multi-head cross-attention between
  encoder memory cuboids and decoder query cuboids.

1D modules:
- ``window_reorder`` / ``window_reorder_reverse`` – partition a 3-D tensor
  into temporal windows and restore.
- ``WindowSelfAttentionLayer`` – multi-head self-attention inside each
  temporal window.
- ``WindowCrossAttentionLayer`` – multi-head cross-attention between
  encoder and decoder temporal windows.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ====================================================================
# Shared helpers
# ====================================================================

def masked_softmax(
    att: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Softmax with optional boolean mask.

    Args:
        att: Attention logits ``(..., S)``.
        mask: Boolean mask; ``True`` positions are **ignored**.

    Returns:
        Normalised attention weights with same shape as *att*.
    """
    if mask is not None:
        att = att.masked_fill(mask, float("-inf"))
    return F.softmax(att, dim=-1)


# ====================================================================
# 3D helpers – cuboid reorder
# ====================================================================

def cuboid_reorder(
    x: torch.Tensor,
    cuboid_size: Tuple[int, int, int],
) -> Tuple[torch.Tensor, Tuple[int, int, int, int, int, int]]:
    """Partition ``(B, T, H, W, C)`` into non-overlapping cuboids.

    Each cuboid has shape ``cuboid_size = (n_t, n_h, n_w)``.  Temporal,
    height, and width dimensions are padded (nearest-replicate) when
    not evenly divisible.

    Args:
        x: Input tensor ``(B, T, H, W, C)``.
        cuboid_size: ``(n_t, n_h, n_w)`` cuboid dimensions.

    Returns:
        Tuple of the reordered tensor ``(B, N, V, C)``, where
        ``N = Nt * Nh * Nw`` is the number of cuboids and
        ``V = n_t * n_h * n_w`` is the cuboid volume, and the
        padding / grid info ``(T_p, H_p, W_p, Nt, Nh, Nw)`` used to
        reverse the partition.
    """
    B, T, H, W, C = x.shape
    n_t, n_h, n_w = cuboid_size

    # Pad if necessary
    pad_t = (n_t - T % n_t) % n_t
    pad_h = (n_h - H % n_h) % n_h
    pad_w = (n_w - W % n_w) % n_w
    if pad_t or pad_h or pad_w:
        if pad_t > 0:
            x = torch.cat([x, x[:, -1:].expand(-1, pad_t, -1, -1, -1)], dim=1)
        if pad_h > 0:
            x = torch.cat([x, x[:, :, -1:].expand(-1, -1, pad_h, -1, -1)], dim=2)
        if pad_w > 0:
            x = torch.cat([x, x[:, :, :, -1:].expand(-1, -1, -1, pad_w, -1)], dim=3)

    T_p = T + pad_t
    H_p = H + pad_h
    W_p = W + pad_w
    Nt, Nh, Nw = T_p // n_t, H_p // n_h, W_p // n_w
    N = Nt * Nh * Nw
    V = n_t * n_h * n_w

    x = (
        x.reshape(B, Nt, n_t, Nh, n_h, Nw, n_w, C)
        .permute(0, 1, 3, 5, 2, 4, 6, 7)
        .reshape(B, N, V, C)
    )
    return x, (T_p, H_p, W_p, Nt, Nh, Nw)


def cuboid_reorder_reverse(
    x: torch.Tensor,
    cuboid_size: Tuple[int, int, int],
    orig_size: Tuple[int, int, int],
    info: Tuple[int, int, int, int, int, int],
) -> torch.Tensor:
    """Reverse :func:`cuboid_reorder`.

    Args:
        x: ``(B, N, V, C)`` reordered tensor.
        cuboid_size: ``(n_t, n_h, n_w)``.
        orig_size: ``(T, H, W)`` original (unpadded) sizes.
        info: ``(T_p, H_p, W_p, Nt, Nh, Nw)`` from :func:`cuboid_reorder`.

    Returns:
        Restored tensor ``(B, T, H, W, C)``.
    """
    B = x.shape[0]
    C = x.shape[-1]
    n_t, n_h, n_w = cuboid_size
    T_p, H_p, W_p, Nt, Nh, Nw = info
    T, H, W = orig_size

    x = (
        x.reshape(B, Nt, Nh, Nw, n_t, n_h, n_w, C)
        .permute(0, 1, 4, 2, 5, 3, 6, 7)
        .reshape(B, T_p, H_p, W_p, C)
    )
    return x[:, :T, :H, :W, :]


# ====================================================================
# 1D helpers – window reorder
# ====================================================================

def window_reorder(
    x: torch.Tensor,
    window_size: int,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Partition ``(B, T, C)`` into non-overlapping temporal windows.

    Args:
        x: Input tensor ``(B, T, C)``.
        window_size: Number of time steps per window.

    Returns:
        Tuple of the reordered tensor ``(B, N_w, W, C)``, where ``N_w``
        is the number of windows and ``W = window_size``, and the
        padding / grid info ``(T_p, N_w)`` used to reverse the partition.
    """
    B, T, C = x.shape

    pad_t = (window_size - T % window_size) % window_size
    if pad_t > 0:
        x = torch.cat([x, x[:, -1:].expand(-1, pad_t, -1)], dim=1)
    T_p = T + pad_t
    N_w = T_p // window_size

    # (B, N_w, window_size, C)
    x = x.reshape(B, N_w, window_size, C)
    return x, (T_p, N_w)


def window_reorder_reverse(
    x: torch.Tensor,
    orig_T: int,
) -> torch.Tensor:
    """Reverse :func:`window_reorder`.

    Args:
        x: ``(B, N_w, W, C)`` windowed tensor.
        orig_T: Original (unpadded) temporal length.

    Returns:
        Restored tensor ``(B, T, C)``.
    """
    B, N_w, W, C = x.shape
    x = x.reshape(B, N_w * W, C)
    return x[:, :orig_T, :]


# ====================================================================
# 3D attention layers
# ====================================================================

class CuboidSelfAttentionLayer(nn.Module):
    """Multi-head self-attention inside each cuboid.

    Partitions the input into cuboids of size ``cuboid_size``, applies
    multi-head attention **independently** in each cuboid, and
    reassembles the output.

    Args:
        dim: Input/output channel dimension.
        num_heads: Number of attention heads.
        cuboid_size: ``(n_t, n_h, n_w)`` cuboid dimensions.
        qkv_bias: Whether QKV projections use bias.
        attn_drop: Dropout on attention weights.
        proj_drop: Dropout on output projection.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        cuboid_size: Tuple[int, int, int] = (2, 7, 7),
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.cuboid_size = cuboid_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply cuboid self-attention.

        Args:
            x: ``(B, T, H, W, C)``

        Returns:
            ``(B, T, H, W, C)``
        """
        B, T, H, W, C = x.shape
        shortcut = x
        x = self.norm(x)

        # Partition into cuboids: (B, N, V, C)
        x_cub, info = cuboid_reorder(x, self.cuboid_size)
        N, V = x_cub.shape[1], x_cub.shape[2]

        # QKV: (B, N, V, 3*C) → 3 × (B, N, num_heads, V, head_dim)
        qkv = self.qkv(x_cub).reshape(B, N, V, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(3, 0, 1, 4, 2, 5)  # (3, B, N, H, V, D)
        q, k, v = qkv.unbind(0)

        # Scaled dot-product attention
        # q, k: (B, N, H, V, D) → attn: (B, N, H, V, V)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # (B, N, H, V, D) → (B, N, V, H, D) → (B, N, V, C)
        out = (attn @ v).transpose(2, 3).reshape(B, N, V, C)

        out = self.proj(out)
        out = self.proj_drop(out)

        # Reverse cuboid partition
        out = cuboid_reorder_reverse(out, self.cuboid_size, (T, H, W), info)
        return shortcut + out


class CuboidCrossAttentionLayer(nn.Module):
    """Multi-head cross-attention between decoder and encoder cuboids.

    The query comes from the decoder tensor *x*, and keys/values from
    the encoder memory *mem*.  Both are partitioned into temporal
    groups and spatial cuboids; cross-attention is applied per spatial
    cuboid across temporal groups.

    Args:
        dim: Channel dimension.
        num_heads: Number of attention heads.
        cuboid_size: ``(n_t, n_h, n_w)`` cuboid dimensions.
        qkv_bias: Whether QKV projections use bias.
        attn_drop: Dropout on attention weights.
        proj_drop: Dropout on output projection.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        cuboid_size: Tuple[int, int, int] = (2, 7, 7),
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.cuboid_size = cuboid_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.norm_x = nn.LayerNorm(dim)
        self.norm_mem = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        """Apply cuboid cross-attention.

        Uses temporal grouping (per ``cuboid_size[0]``) and spatial
        cuboid partitioning.  When query and memory have different
        temporal lengths, they are grouped independently and
        cross-attention is applied per spatial cuboid.

        Args:
            x: Decoder query ``(B, T_x, H, W, C)``.
            mem: Encoder memory ``(B, T_m, H, W, C)``.

        Returns:
            ``(B, T_x, H, W, C)``
        """
        B, T_x, H, W, C = x.shape
        T_m = mem.shape[1]
        shortcut = x

        x = self.norm_x(x)
        mem = self.norm_mem(mem)

        n_t, n_h, n_w = self.cuboid_size

        # Spatial cuboid partitioning
        pad_h = (n_h - H % n_h) % n_h
        pad_w = (n_w - W % n_w) % n_w
        Nh = (H + pad_h) // n_h
        Nw = (W + pad_w) // n_w
        N_s = Nh * Nw

        def _spatial_cuboid(tensor: torch.Tensor) -> torch.Tensor:
            """(B, T, H, W, C) → (B, T, N_s, n_h*n_w, C)."""
            Bt, Tt, Ht, Wt, Ct = tensor.shape
            if pad_h or pad_w:
                if pad_h > 0:
                    tensor = torch.cat([tensor, tensor[:, :, -1:].expand(-1, -1, pad_h, -1, -1)], dim=2)
                if pad_w > 0:
                    tensor = torch.cat([tensor, tensor[:, :, :, -1:].expand(-1, -1, -1, pad_w, -1)], dim=3)
                Ht += pad_h
                Wt += pad_w
            tensor = (
                tensor.reshape(Bt, Tt, Nh, n_h, Nw, n_w, Ct)
                .permute(0, 1, 2, 4, 3, 5, 6)
                .reshape(Bt, Tt, N_s, n_h * n_w, Ct)
            )
            return tensor

        def _spatial_cuboid_reverse(tensor: torch.Tensor, orig_H: int, orig_W: int) -> torch.Tensor:
            """(B, T, N_s, n_h*n_w, C) → (B, T, H, W, C)."""
            Bt, Tt = tensor.shape[0], tensor.shape[1]
            Ct = tensor.shape[-1]
            tensor = (
                tensor.reshape(Bt, Tt, Nh, Nw, n_h, n_w, Ct)
                .permute(0, 1, 2, 4, 3, 5, 6)
                .reshape(Bt, Tt, Nh * n_h, Nw * n_w, Ct)
            )
            return tensor[:, :, :orig_H, :orig_W, :]

        # (B, T_x, N_s, V_s, C) and (B, T_m, N_s, V_s, C)
        x_cub = _spatial_cuboid(x)
        mem_cub = _spatial_cuboid(mem)
        V_s = n_h * n_w

        # Group temporal dimension
        pad_tx = (n_t - T_x % n_t) % n_t
        pad_tm = (n_t - T_m % n_t) % n_t

        if pad_tx > 0:
            x_cub = torch.cat([x_cub, x_cub[:, -1:].expand(-1, pad_tx, -1, -1, -1)], dim=1)
        if pad_tm > 0:
            mem_cub = torch.cat([mem_cub, mem_cub[:, -1:].expand(-1, pad_tm, -1, -1, -1)], dim=1)

        T_xp = T_x + pad_tx
        T_mp = T_m + pad_tm
        Nt_x = T_xp // n_t
        Nt_m = T_mp // n_t

        # Q from x: (B, Nt_x, n_t, N_s, V_s, C) → merge per spatial cuboid
        x_cub = x_cub.reshape(B, Nt_x, n_t, N_s, V_s, C)
        # (B, N_s, Nt_x, n_t * V_s, C)
        x_cub = x_cub.permute(0, 3, 1, 2, 4, 5).reshape(B, N_s, Nt_x, n_t * V_s, C)

        mem_cub = mem_cub.reshape(B, Nt_m, n_t, N_s, V_s, C)
        mem_cub = mem_cub.permute(0, 3, 1, 2, 4, 5).reshape(B, N_s, Nt_m, n_t * V_s, C)

        # For cross-attention: iterate over temporal groups of query
        # Each query group attends to ALL memory groups
        V_q = n_t * V_s
        V_m = Nt_m * n_t * V_s
        mem_flat = mem_cub.reshape(B, N_s, V_m, C)

        # Q: (B, N_s, Nt_x * V_q, C)
        x_flat = x_cub.reshape(B, N_s, Nt_x * V_q, C)

        # Project
        q = self.q_proj(x_flat)  # (B, N_s, L_q, C)
        kv = self.kv_proj(mem_flat)  # (B, N_s, L_m, 2*C)

        L_q = q.shape[2]
        L_m = kv.shape[2]

        q = q.reshape(B, N_s, L_q, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        kv = kv.reshape(B, N_s, L_m, 2, self.num_heads, self.head_dim).permute(3, 0, 1, 4, 2, 5)
        k, v = kv.unbind(0)

        # (B, N_s, H, L_q, D) @ (B, N_s, H, D, L_m) → (B, N_s, H, L_q, L_m)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # (B, N_s, H, L_q, D)
        out = (attn @ v).permute(0, 1, 3, 2, 4).reshape(B, N_s, L_q, C)

        out = self.proj(out)
        out = self.proj_drop(out)

        # Reverse: (B, N_s, Nt_x * V_q, C) → (B, N_s, Nt_x, n_t, V_s, C)
        out = out.reshape(B, N_s, Nt_x, n_t, V_s, C)
        # → (B, Nt_x, n_t, N_s, V_s, C) → (B, T_xp, N_s, V_s, C)
        out = out.permute(0, 2, 3, 1, 4, 5).reshape(B, T_xp, N_s, V_s, C)

        # Reverse spatial cuboid
        out = _spatial_cuboid_reverse(out, H, W)
        out = out[:, :T_x]

        return shortcut + out


# ====================================================================
# 1D attention layers
# ====================================================================

class WindowSelfAttentionLayer(nn.Module):
    """Multi-head self-attention inside temporal windows.

    This is the 1-D adaptation of :class:`CuboidSelfAttentionLayer`.
    Partitions the input into windows of ``window_size`` time steps,
    applies multi-head attention independently in each window, and
    reassembles.

    Args:
        dim: Input/output channel dimension.
        num_heads: Number of attention heads.
        window_size: Number of time steps per window.
        qkv_bias: Whether QKV projections use bias.
        attn_drop: Dropout on attention weights.
        proj_drop: Dropout on output projection.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        window_size: int = 4,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply windowed self-attention.

        Args:
            x: ``(B, T, C)``

        Returns:
            ``(B, T, C)``
        """
        B, T, C = x.shape
        shortcut = x
        x = self.norm(x)

        # Partition: (B, N_w, W, C)
        x_win, (T_p, N_w) = window_reorder(x, self.window_size)
        W = self.window_size

        # QKV: (B, N_w, W, 3C) → 3 × (B, N_w, num_heads, W, head_dim)
        qkv = self.qkv(x_win).reshape(B, N_w, W, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(3, 0, 1, 4, 2, 5)  # (3, B, N_w, H, W, D)
        q, k, v = qkv.unbind(0)

        # Attention: (B, N_w, H, W, W)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # (B, N_w, H, W, D) → (B, N_w, W, C)
        out = (attn @ v).transpose(2, 3).reshape(B, N_w, W, C)

        out = self.proj(out)
        out = self.proj_drop(out)

        # Reverse window partition
        out = window_reorder_reverse(out, T)
        return shortcut + out


class WindowCrossAttentionLayer(nn.Module):
    """Multi-head cross-attention between decoder and encoder windows.

    The 1-D adaptation of :class:`CuboidCrossAttentionLayer`.  Query
    comes from the decoder tensor *x* and keys/values from the encoder
    memory *mem*.  Both are partitioned into temporal windows.  Each
    query window attends to **all** memory tokens.

    Args:
        dim: Channel dimension.
        num_heads: Number of attention heads.
        window_size: Temporal window size for the query.
        qkv_bias: Whether projections use bias.
        attn_drop: Dropout on attention weights.
        proj_drop: Dropout on output projection.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        window_size: int = 4,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.norm_x = nn.LayerNorm(dim)
        self.norm_mem = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        """Apply windowed cross-attention.

        Each query window attends to all memory tokens (global
        key/value context).

        Args:
            x: Decoder query ``(B, T_x, C)``.
            mem: Encoder memory ``(B, T_m, C)``.

        Returns:
            ``(B, T_x, C)``
        """
        B, T_x, C = x.shape
        T_m = mem.shape[1]
        shortcut = x

        x = self.norm_x(x)
        mem = self.norm_mem(mem)

        # Q from windowed x: (B, N_w, W, C) → (B, N_w * W, C)
        x_win, (T_xp, N_w) = window_reorder(x, self.window_size)
        L_q = N_w * self.window_size
        x_flat = x_win.reshape(B, L_q, C)

        # KV from full memory
        q = self.q_proj(x_flat)    # (B, L_q, C)
        kv = self.kv_proj(mem)     # (B, T_m, 2C)

        q = q.reshape(B, L_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = kv.reshape(B, T_m, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        # (B, H, L_q, D) @ (B, H, D, T_m) → (B, H, L_q, T_m)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # (B, H, L_q, D) → (B, L_q, C)
        out = (attn @ v).transpose(1, 2).reshape(B, L_q, C)

        out = self.proj(out)
        out = self.proj_drop(out)

        # Trim padding
        out = out[:, :T_x]
        return shortcut + out
