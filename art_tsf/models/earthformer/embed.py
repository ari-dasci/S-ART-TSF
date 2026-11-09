"""
Earthformer embedding and spatial modules.

Implements both **3D** (spatiotemporal: ``B, T, H, W, C``) and **1D**
(tabular time series: ``B, T, C``) variants:

3D modules (original architecture):
- ``PosEmbed`` - learned spatiotemporal positional embedding.
- ``PatchMerging3D`` - 3-D patch merging for spatial/temporal downsampling.
- ``Upsample3DLayer`` - nearest-neighbour upsample + Conv2D.
- ``InitialEncoder`` - ``[K x Conv2D] → PatchMerge`` projection.
- ``FinalDecoder`` - ``Upsample → [K x Conv2D]`` back to target resolution.

1D modules (tabular time series adaptation):
- ``PosEmbed1D`` - learned temporal positional embedding.
- ``PatchMerging1D`` - temporal-only patch merging via linear projection.
- ``Upsample1DLayer`` - nearest-neighbour upsample + Conv1D.
- ``InitialEncoder1D`` - ``[K x Conv1D] → PatchMerge1D`` projection.
- ``FinalDecoder1D`` - ``Upsample1D → [K x Conv1D]`` back to target length.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ====================================================================
# Utility helpers
# ====================================================================

def get_activation(act: str) -> nn.Module:
    """Return an activation module by name.

    Args:
        act: One of ``'leaky'``, ``'gelu'``, ``'relu'``, ``'sigmoid'``,
            ``'tanh'``, ``'elu'``.

    Returns:
        An ``nn.Module`` implementing the requested activation.
    """
    act = act.lower()
    if act == "leaky":
        return nn.LeakyReLU(0.1, inplace=True)
    if act == "gelu":
        return nn.GELU()
    if act == "relu":
        return nn.ReLU(inplace=True)
    if act == "sigmoid":
        return nn.Sigmoid()
    if act == "tanh":
        return nn.Tanh()
    if act == "elu":
        return nn.ELU(inplace=True)
    raise NotImplementedError(f"Activation '{act}' not supported.")


def get_norm_layer(
    normalization: str = "layer_norm",
    in_channels: int = 0,
    epsilon: float = 1e-5,
) -> nn.Module:
    """Return a normalisation layer by name.

    Args:
        normalization: ``'layer_norm'`` or ``'no_norm'``.
        in_channels: Number of channels (last dimension).
        epsilon: Epsilon for LayerNorm.

    Returns:
        Normalisation module.
    """
    if normalization == "layer_norm":
        return nn.LayerNorm(in_channels, eps=epsilon)
    if normalization == "no_norm":
        return nn.Identity()
    raise NotImplementedError(
        f"Normalization '{normalization}' not supported."
    )


def _generalize_padding(
    x: torch.Tensor,
    pad_t: int,
    pad_h: int,
    pad_w: int,
    padding_type: str = "nearest",
) -> torch.Tensor:
    """Pad a 5-D tensor ``(B, T, H, W, C)`` along the spatial/temporal axes.

    Args:
        x: Input of shape ``(B, T, H, W, C)``.
        pad_t: Padding for the temporal dimension.
        pad_h: Padding for the height dimension.
        pad_w: Padding for the width dimension.
        padding_type: ``'zeros'``, ``'nearest'``, or ``'ignore'``.

    Returns:
        Padded tensor.
    """
    if pad_t == 0 and pad_h == 0 and pad_w == 0:
        return x
    if padding_type == "zeros":
        # F.pad expects (last_dim_left, last_dim_right, ...)
        # x layout: B, T, H, W, C → pad W then H then T (skip C)
        return F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_t))
    if padding_type == "nearest":
        # Replicate the last element
        if pad_t > 0:
            x = torch.cat([x, x[:, -1:].expand(-1, pad_t, -1, -1, -1)], dim=1)
        if pad_h > 0:
            x = torch.cat([x, x[:, :, -1:].expand(-1, -1, pad_h, -1, -1)], dim=2)
        if pad_w > 0:
            x = torch.cat([x, x[:, :, :, -1:].expand(-1, -1, -1, pad_w, -1)], dim=3)
        return x
    if padding_type == "ignore":
        return F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_t))
    raise NotImplementedError(f"padding_type '{padding_type}' not supported.")


def _generalize_padding_1d(
    x: torch.Tensor,
    pad_t: int,
    padding_type: str = "nearest",
) -> torch.Tensor:
    """Pad a 3-D tensor ``(B, T, C)`` along the temporal axis.

    Args:
        x: Input of shape ``(B, T, C)``.
        pad_t: Padding for the temporal dimension.
        padding_type: ``'zeros'``, ``'nearest'``, or ``'ignore'``.

    Returns:
        Padded tensor.
    """
    if pad_t == 0:
        return x
    if padding_type == "zeros":
        return F.pad(x, (0, 0, 0, pad_t))
    if padding_type == "nearest":
        return torch.cat([x, x[:, -1:].expand(-1, pad_t, -1)], dim=1)
    if padding_type == "ignore":
        return F.pad(x, (0, 0, 0, pad_t))
    raise NotImplementedError(f"padding_type '{padding_type}' not supported.")


def round_to(x: int, multiple: int) -> int:
    """Round *x* up to the nearest *multiple*."""
    return int(math.ceil(x / multiple)) * multiple


# ====================================================================
# 3D modules (spatiotemporal - original architecture)
# ====================================================================

class PosEmbed(nn.Module):
    """Learned spatiotemporal positional embedding.

    Supports two decomposition modes:

    - ``'t+h+w'`` - separate embeddings for T, H, W axes, added
      element-wise.
    - ``'t+hw'``  - separate temporal embedding and a joint spatial
      embedding indexed by ``h * W + w``.

    Args:
        embed_dim: Channel dimension of the embedding.
        maxT: Maximum temporal length.
        maxH: Maximum spatial height.
        maxW: Maximum spatial width.
        typ: ``'t+h+w'`` or ``'t+hw'``.
    """

    def __init__(
        self,
        embed_dim: int,
        maxT: int,
        maxH: int,
        maxW: int,
        typ: str = "t+h+w",
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        assert typ in ("t+h+w", "t+hw")
        self.typ = typ
        self.maxT = maxT
        self.maxH = maxH
        self.maxW = maxW
        self.embed_dim = embed_dim

        if typ == "t+h+w":
            self.T_embed = nn.Embedding(maxT, embed_dim)
            self.H_embed = nn.Embedding(maxH, embed_dim)
            self.W_embed = nn.Embedding(maxW, embed_dim)
        else:
            self.T_embed = nn.Embedding(maxT, embed_dim)
            self.HW_embed = nn.Embedding(maxH * maxW, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional embeddings to *x*.

        Args:
            x: ``(B, T, H, W, C)``

        Returns:
            ``x + pos_embed``  with shape ``(B, T, H, W, C)``.
        """
        _, T, H, W, _ = x.shape
        t_idx = torch.arange(T, device=x.device)
        h_idx = torch.arange(H, device=x.device)
        w_idx = torch.arange(W, device=x.device)

        if self.typ == "t+h+w":
            return (
                x
                + self.T_embed(t_idx).reshape(T, 1, 1, self.embed_dim)
                + self.H_embed(h_idx).reshape(1, H, 1, self.embed_dim)
                + self.W_embed(w_idx).reshape(1, 1, W, self.embed_dim)
            )
        spatial_idx = (
            h_idx.unsqueeze(-1) * self.maxW + w_idx
        )
        return (
            x
            + self.T_embed(t_idx).reshape(T, 1, 1, self.embed_dim)
            + self.HW_embed(spatial_idx)
        )

    def __repr__(self) -> str:
        """Return the class name and its main settings."""
        return (
            f"{self.__class__.__name__}(embed_dim={self.embed_dim}, "
            f"maxT={self.maxT}, maxH={self.maxH}, maxW={self.maxW}, "
            f"typ='{self.typ}')"
        )


class PatchMerging3D(nn.Module):
    """3-D patch merging layer.

    Down-samples ``(B, T, H, W, C)`` by grouping neighbouring elements
    according to *downsample* factors and projecting concatenated features.

    Args:
        dim: Number of input channels.
        out_dim: Number of output channels.
        downsample: ``(dt, dh, dw)`` down-sampling factors.
        norm_layer: Normalisation type.
        padding_type: How to pad when dimensions are not divisible.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int | None = None,
        downsample: Tuple[int, int, int] = (1, 2, 2),
        norm_layer: str = "layer_norm",
        padding_type: str = "nearest",
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.dim = dim
        if out_dim is None:
            out_dim = max(downsample) * dim
        self.out_dim = out_dim
        self.downsample = downsample
        self.padding_type = padding_type

        merge_dim = downsample[0] * downsample[1] * downsample[2] * dim
        self.reduction = nn.Linear(merge_dim, out_dim, bias=False)
        self.norm = get_norm_layer(norm_layer, in_channels=merge_dim)

    def get_out_shape(
        self, data_shape: Tuple[int, int, int, int]
    ) -> Tuple[int, int, int, int]:
        """Compute output ``(T', H', W', C_out)`` given ``(T, H, W, C)``.

        Args:
            data_shape: ``(T, H, W, C_in)``.

        Returns:
            ``(T', H', W', out_dim)``.
        """
        T, H, W, _ = data_shape
        pad_t = (self.downsample[0] - T % self.downsample[0]) % self.downsample[0]
        pad_h = (self.downsample[1] - H % self.downsample[1]) % self.downsample[1]
        pad_w = (self.downsample[2] - W % self.downsample[2]) % self.downsample[2]
        return (
            (T + pad_t) // self.downsample[0],
            (H + pad_h) // self.downsample[1],
            (W + pad_w) // self.downsample[2],
            self.out_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Merge patches.

        Args:
            x: ``(B, T, H, W, C)``

        Returns:
            ``(B, T', H', W', out_dim)``
        """
        B, T, H, W, C = x.shape

        pad_t = (self.downsample[0] - T % self.downsample[0]) % self.downsample[0]
        pad_h = (self.downsample[1] - H % self.downsample[1]) % self.downsample[1]
        pad_w = (self.downsample[2] - W % self.downsample[2]) % self.downsample[2]
        if pad_t or pad_h or pad_w:
            T += pad_t
            H += pad_h
            W += pad_w
            x = _generalize_padding(x, pad_t, pad_h, pad_w, self.padding_type)

        dt, dh, dw = self.downsample
        x = (
            x.reshape(B, T // dt, dt, H // dh, dh, W // dw, dw, C)
            .permute(0, 1, 3, 5, 2, 4, 6, 7)
            .reshape(B, T // dt, H // dh, W // dw, dt * dh * dw * C)
        )
        x = self.norm(x)
        x = self.reduction(x)
        return x

    def __repr__(self) -> str:
        """Return the class name and its main settings."""
        return (
            f"{self.__class__.__name__}(dim={self.dim}, "
            f"out_dim={self.out_dim}, downsample={self.downsample})"
        )


class Upsample3DLayer(nn.Module):
    """Nearest-neighbour upsample followed by a Conv2D.

    Args:
        dim: Input channels.
        out_dim: Output channels.
        target_size: ``(T_new, H_new, W_new)``.
        temporal_upsample: Whether to upsample the temporal axis.
        kernel_size: Conv2D kernel size.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int,
        target_size: Tuple[int, int, int],
        temporal_upsample: bool = False,
        kernel_size: int = 3,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.target_size = target_size
        self.out_dim = out_dim
        self.temporal_upsample = temporal_upsample
        pad = kernel_size // 2

        if temporal_upsample:
            self.up = nn.Upsample(size=target_size, mode="nearest")
            self.conv = nn.Conv2d(dim, out_dim, kernel_size, padding=pad)
        else:
            self.up = nn.Upsample(
                size=(target_size[1], target_size[2]), mode="nearest"
            )
            self.conv = nn.Conv2d(dim, out_dim, kernel_size, padding=pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample *x*.

        Args:
            x: ``(B, T, H, W, C)``

        Returns:
            ``(B, T_new, H_new, W_new, out_dim)``
        """
        B, T, H, W, C = x.shape
        if self.temporal_upsample:
            # (B, C, T, H, W) for 3-D upsample
            x = x.permute(0, 4, 1, 2, 3)
            x = self.up(x)  # (B, C, T', H', W')
            # Apply 2-D conv per frame
            Tn = x.shape[2]
            x = x.permute(0, 2, 1, 3, 4).reshape(B * Tn, C, x.shape[3], x.shape[4])
            x = self.conv(x)  # (B*T', out_dim, H', W')
            return x.reshape(B, Tn, self.out_dim, x.shape[2], x.shape[3]).permute(
                0, 1, 3, 4, 2
            )
        # Spatial-only upsample
        assert self.target_size[0] == T
        x = x.reshape(B * T, H, W, C).permute(0, 3, 1, 2)  # (B*T, C, H, W)
        x = self.up(x)
        x = self.conv(x)  # (B*T, out_dim, H', W')
        return x.permute(0, 2, 3, 1).reshape(
            B, T, self.target_size[1], self.target_size[2], self.out_dim
        )

    def __repr__(self) -> str:
        """Return the class name and its main settings."""
        return (
            f"{self.__class__.__name__}(target_size={self.target_size}, "
            f"out_dim={self.out_dim}, temporal_upsample={self.temporal_upsample})"
        )


class InitialEncoder(nn.Module):
    """Initial projection: ``[K x Conv2D] → PatchMerge``.

    Maps from the raw input channels to *out_dim* using 2-D convolutions
    per time-step followed by ``PatchMerging3D``.

    Args:
        dim: Input channel dimension (``C_in``).
        out_dim: Output channel dimension (``base_units``).
        downsample_scale: Spatial down-sampling factor.
        num_conv_layers: Number of Conv2D + GroupNorm + Act blocks.
        activation: Activation function name.
        padding_type: Padding type for the patch-merge layer.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int,
        downsample_scale: Union[int, Sequence[int]] = 1,
        num_conv_layers: int = 2,
        activation: str = "leaky",
        padding_type: str = "nearest",
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.num_conv_layers = num_conv_layers

        conv_block: list[nn.Module] = []
        for i in range(num_conv_layers):
            c_in = dim if i == 0 else out_dim
            conv_block.append(
                nn.Conv2d(c_in, out_dim, kernel_size=3, padding=1)
            )
            conv_block.append(nn.GroupNorm(max(1, out_dim // 4), out_dim))
            conv_block.append(get_activation(activation))
        self.conv_block = nn.Sequential(*conv_block)

        # Build patch-merge downsample tuple
        if isinstance(downsample_scale, int):
            ds = (1, downsample_scale, downsample_scale)
        elif len(downsample_scale) == 2:
            ds = (1, downsample_scale[0], downsample_scale[1])
        elif len(downsample_scale) == 3:
            ds = tuple(downsample_scale)
        else:
            raise ValueError(
                f"downsample_scale format {downsample_scale} not supported."
            )
        self.patch_merge = PatchMerging3D(
            dim=out_dim,
            out_dim=out_dim,
            downsample=ds,
            padding_type=padding_type,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode the input.

        Args:
            x: ``(B, T, H, W, C_in)``

        Returns:
            ``(B, T', H', W', out_dim)``
        """
        B, T, H, W, C = x.shape
        if self.num_conv_layers > 0:
            x = x.reshape(B * T, H, W, C).permute(0, 3, 1, 2)
            x = self.conv_block(x).permute(0, 2, 3, 1)
            x = self.patch_merge(x.reshape(B, T, H, W, -1))
        else:
            x = self.patch_merge(x)
        return x


class FinalDecoder(nn.Module):
    """Final reconstruction: ``Upsample → [K x Conv2D]``.

    Reverses the spatial down-sampling of :class:`InitialEncoder`.

    Args:
        target_thw: ``(T_out, H_out, W_out)`` target resolution.
        dim: Channel dimension of the decoder features.
        num_conv_layers: Number of Conv2D + GroupNorm + Act blocks.
        activation: Activation function name.
    """

    def __init__(
        self,
        target_thw: Tuple[int, int, int],
        dim: int,
        num_conv_layers: int = 2,
        activation: str = "leaky",
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.target_thw = target_thw
        self.dim = dim
        self.num_conv_layers = num_conv_layers

        conv_block: list[nn.Module] = []
        for _ in range(num_conv_layers):
            conv_block.append(
                nn.Conv2d(dim, dim, kernel_size=3, padding=1)
            )
            conv_block.append(nn.GroupNorm(max(1, dim // 4), dim))
            conv_block.append(get_activation(activation))
        self.conv_block = nn.Sequential(*conv_block)

        self.upsample = Upsample3DLayer(
            dim=dim,
            out_dim=dim,
            target_size=target_thw,
            kernel_size=3,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode features back to target resolution.

        Args:
            x: ``(B, T, H, W, C)``

        Returns:
            ``(B, T_out, H_out, W_out, C)``
        """
        x = self.upsample(x)
        if self.num_conv_layers > 0:
            B, T, H, W, C = x.shape
            x = x.reshape(B * T, H, W, C).permute(0, 3, 1, 2)
            x = self.conv_block(x).permute(0, 2, 3, 1).reshape(B, T, H, W, -1)
        return x


# ====================================================================
# 1D modules (tabular time series adaptation)
# ====================================================================

class PosEmbed1D(nn.Module):
    """Learned temporal positional embedding for 1-D time series.

    Args:
        embed_dim: Channel dimension of the embedding.
        maxT: Maximum temporal length.
    """

    def __init__(self, embed_dim: int, maxT: int):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.embed_dim = embed_dim
        self.maxT = maxT
        self.T_embed = nn.Embedding(maxT, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add temporal positional embedding to *x*.

        Args:
            x: ``(B, T, C)``

        Returns:
            ``x + pos_embed`` with shape ``(B, T, C)``.
        """
        T = x.shape[1]
        t_idx = torch.arange(T, device=x.device)
        return x + self.T_embed(t_idx).unsqueeze(0)

    def __repr__(self) -> str:
        """Return the class name and its main settings."""
        return (
            f"{self.__class__.__name__}(embed_dim={self.embed_dim}, "
            f"maxT={self.maxT})"
        )


class PatchMerging1D(nn.Module):
    """1-D temporal patch merging layer.

    Down-samples ``(B, T, C)`` by grouping *downsample* consecutive
    time steps and projecting the concatenated features to *out_dim*.

    Args:
        dim: Number of input channels.
        out_dim: Number of output channels.
        downsample: Temporal down-sampling factor.
        norm_layer: Normalisation type.
        padding_type: How to pad when T is not divisible.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int | None = None,
        downsample: int = 2,
        norm_layer: str = "layer_norm",
        padding_type: str = "nearest",
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.dim = dim
        self.downsample = downsample
        if out_dim is None:
            out_dim = downsample * dim
        self.out_dim = out_dim
        self.padding_type = padding_type

        merge_dim = downsample * dim
        self.norm = get_norm_layer(norm_layer, in_channels=merge_dim)
        self.reduction = nn.Linear(merge_dim, out_dim, bias=False)

    def get_out_shape(self, data_shape: Tuple[int, int]) -> Tuple[int, int]:
        """Compute output ``(T', C_out)`` given ``(T, C)``.

        Args:
            data_shape: ``(T, C_in)``.

        Returns:
            ``(T', out_dim)``.
        """
        T, _ = data_shape
        pad_t = (self.downsample - T % self.downsample) % self.downsample
        return ((T + pad_t) // self.downsample, self.out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Merge temporal patches.

        Args:
            x: ``(B, T, C)``

        Returns:
            ``(B, T', out_dim)``
        """
        B, T, C = x.shape
        pad_t = (self.downsample - T % self.downsample) % self.downsample
        if pad_t > 0:
            x = _generalize_padding_1d(x, pad_t, self.padding_type)
            T += pad_t

        dt = self.downsample
        # (B, T//dt, dt, C) → (B, T//dt, dt*C)
        x = x.reshape(B, T // dt, dt, C).reshape(B, T // dt, dt * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x

    def __repr__(self) -> str:
        """Return the class name and its main settings."""
        return (
            f"{self.__class__.__name__}(dim={self.dim}, "
            f"out_dim={self.out_dim}, downsample={self.downsample})"
        )


class Upsample1DLayer(nn.Module):
    """Nearest-neighbour temporal upsample followed by Conv1D.

    Args:
        dim: Input channels.
        out_dim: Output channels.
        target_len: Target temporal length ``T_new``.
        kernel_size: Conv1D kernel size.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int,
        target_len: int,
        kernel_size: int = 3,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.target_len = target_len
        self.out_dim = out_dim
        pad = kernel_size // 2
        self.up = nn.Upsample(size=target_len, mode="nearest")
        self.conv = nn.Conv1d(dim, out_dim, kernel_size, padding=pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample *x* temporally.

        Args:
            x: ``(B, T, C)``

        Returns:
            ``(B, T_new, out_dim)``
        """
        # (B, T, C) → (B, C, T) for Conv1d
        x = x.permute(0, 2, 1)
        x = self.up(x)
        x = self.conv(x)
        # (B, out_dim, T_new) → (B, T_new, out_dim)
        return x.permute(0, 2, 1)

    def __repr__(self) -> str:
        """Return the class name and its main settings."""
        return (
            f"{self.__class__.__name__}(target_len={self.target_len}, "
            f"out_dim={self.out_dim})"
        )


class InitialEncoder1D(nn.Module):
    """Initial 1-D projection: ``[K x Conv1D] → PatchMerge1D``.

    Maps from raw input channels to *out_dim* using 1-D convolutions
    followed by :class:`PatchMerging1D`.

    Args:
        dim: Input channel dimension (``C_in``).
        out_dim: Output channel dimension (``base_units``).
        downsample_scale: Temporal down-sampling factor.
        num_conv_layers: Number of Conv1D + GroupNorm + Act blocks.
        activation: Activation function name.
        padding_type: Padding type for the patch-merge layer.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int,
        downsample_scale: int = 1,
        num_conv_layers: int = 2,
        activation: str = "leaky",
        padding_type: str = "nearest",
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.num_conv_layers = num_conv_layers

        conv_block: list[nn.Module] = []
        for i in range(num_conv_layers):
            c_in = dim if i == 0 else out_dim
            conv_block.append(nn.Conv1d(c_in, out_dim, kernel_size=3, padding=1))
            conv_block.append(nn.GroupNorm(max(1, out_dim // 4), out_dim))
            conv_block.append(get_activation(activation))
        self.conv_block = nn.Sequential(*conv_block)

        self.patch_merge = PatchMerging1D(
            dim=out_dim,
            out_dim=out_dim,
            downsample=downsample_scale,
            padding_type=padding_type,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode the input.

        Args:
            x: ``(B, T, C_in)``

        Returns:
            ``(B, T', out_dim)``
        """
        B, T, C = x.shape
        if self.num_conv_layers > 0:
            # (B, T, C) → (B, C, T) for Conv1d
            x = x.permute(0, 2, 1)
            x = self.conv_block(x)
            # (B, out_dim, T) → (B, T, out_dim)
            x = x.permute(0, 2, 1)
        x = self.patch_merge(x)
        return x


class FinalDecoder1D(nn.Module):
    """Final 1-D reconstruction: ``Upsample1D → [K x Conv1D]``.

    Reverses the temporal down-sampling of :class:`InitialEncoder1D`.

    Args:
        target_len: Target temporal length ``T_out``.
        dim: Channel dimension of the decoder features.
        num_conv_layers: Number of Conv1D + GroupNorm + Act blocks.
        activation: Activation function name.
    """

    def __init__(
        self,
        target_len: int,
        dim: int,
        num_conv_layers: int = 2,
        activation: str = "leaky",
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.target_len = target_len
        self.dim = dim
        self.num_conv_layers = num_conv_layers

        conv_block: list[nn.Module] = []
        for _ in range(num_conv_layers):
            conv_block.append(nn.Conv1d(dim, dim, kernel_size=3, padding=1))
            conv_block.append(nn.GroupNorm(max(1, dim // 4), dim))
            conv_block.append(get_activation(activation))
        self.conv_block = nn.Sequential(*conv_block)

        self.upsample = Upsample1DLayer(
            dim=dim,
            out_dim=dim,
            target_len=target_len,
            kernel_size=3,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode features back to target temporal resolution.

        Args:
            x: ``(B, T, C)``

        Returns:
            ``(B, T_out, C)``
        """
        x = self.upsample(x)
        if self.num_conv_layers > 0:
            # (B, T, C) → (B, C, T)
            x = x.permute(0, 2, 1)
            x = self.conv_block(x)
            # (B, C, T) → (B, T, C)
            x = x.permute(0, 2, 1)
        return x
