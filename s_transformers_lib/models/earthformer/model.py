"""
Earthformer model implementation.

**Earthformer** is a space-time Transformer with **Cuboid Attention**
designed for Earth system forecasting.  This implementation supports
two operating modes:

- **3D mode** (``data_mode="3d"``): processes 5-D spatiotemporal tensors
  ``(B, T, H, W, C)`` through cuboid attention.
- **1D mode** (``data_mode="1d"``): processes standard 3-D time series
  ``(B, T, C)`` through window attention — a natural temporal-only
  adaptation of the cuboid paradigm.

The config default is ``data_mode="1d"``. With ``data_mode="auto"`` the mode is selected based on the
spatial dimensions: if ``input_height == input_width == 1`` the model
uses **1D** mode, otherwise **3D**.

Architecture overview (both modes)::

    x  →  InitialEncoder  →  (+pos_embed)  →  Encoder  →  mem_l
                                                             │
    dec_init  (+pos_embed)  →  Decoder  ←────────────────────┘
                                  │
    y  ←  final_proj  ←  FinalDecoder  ←──┘

Based on: https://github.com/amazon-science/earth-forecasting-transformer
Paper: "Earthformer: Exploring Space-Time Transformers for Earth System
        Forecasting" — NeurIPS 2022
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...interfaces.base_model import BaseTransformerModel
from .config import EarthformerConfig

# 3D modules
from .embed import (
    InitialEncoder,
    FinalDecoder,
    PosEmbed,
    InitialEncoder1D,
    FinalDecoder1D,
    PosEmbed1D,
)
from .encoder import (
    CuboidTransformerEncoder,
    WindowTransformerEncoder,
)
from .decoder import (
    CuboidTransformerDecoder,
    WindowTransformerDecoder,
)


class Earthformer(BaseTransformerModel):
    """
    Earthformer: Cuboid Transformer for Earth System Forecasting.

    Supports two data modes:

    - **3D** (spatiotemporal): input ``(B, T_in, H, W, C_in)`` →
      output ``(B, T_out, H, W, C_out)``.
    - **1D** (tabular time series): input ``(B, T_in, C_in)`` →
      output ``(B, T_out, C_out)``.

    The mode is controlled by ``config.data_mode`` (``"auto"``,
    ``"1d"``, or ``"3d"``).

    Args:
        config: Dictionary or :class:`EarthformerConfig` with model
                hyper-parameters.
    """

    def __init__(self, config: Dict[str, Any]):
        """Build the 1D or 3D encoder-decoder from the config; see the class docstring for the arguments."""
        if isinstance(config, dict):
            config_obj = EarthformerConfig(**config)
        else:
            config_obj = config
        super().__init__(config_obj.to_dict())
        self.config_obj = config_obj

        # Resolve data mode
        mode = config_obj.data_mode
        if mode == "auto":
            if config_obj.input_height <= 1 and config_obj.input_width <= 1:
                mode = "1d"
            else:
                mode = "3d"
        assert mode in ("1d", "3d"), f"Invalid data_mode: {mode}"
        self.mode = mode

        if mode == "1d":
            self._build_1d(config_obj)
        else:
            self._build_3d(config_obj)

    # ==================================================================
    # 1D construction
    # ==================================================================

    def _build_1d(self, c: EarthformerConfig) -> None:
        """Build the 1-D (tabular time series) architecture."""
        seq_len = c.seq_len
        pred_len = c.pred_len
        enc_in = c.enc_in
        c_out = c.c_out
        base_units = c.base_units
        num_blocks = c.num_blocks
        ds = c.downsample_scale_1d

        # Initial encoder: Conv1d + PatchMerge1D
        self.initial_encoder = InitialEncoder1D(
            dim=enc_in,
            out_dim=base_units,
            downsample_scale=ds,
            num_conv_layers=c.num_conv_layers,
            activation=c.activation,
            padding_type=c.padding_type,
        )

        # Compute temporal length after initial encoder
        from .embed import PatchMerging1D
        _pm = PatchMerging1D(dim=base_units, out_dim=base_units, downsample=ds)
        T_enc = _pm.get_out_shape((seq_len, base_units))[0]
        enc_input_shape = (T_enc, base_units)

        # Encoder positional embedding
        self.enc_pos_embed = PosEmbed1D(
            embed_dim=base_units, maxT=T_enc,
        )

        # Window Transformer Encoder
        depth_list = [1] * num_blocks
        window_sizes = [ws for ws in c.window_sizes[0]]

        self.encoder = WindowTransformerEncoder(
            input_shape=enc_input_shape,
            base_units=base_units,
            depth=depth_list,
            downsample=ds,
            window_sizes=window_sizes,
            num_heads=c.num_heads,
            qkv_bias=c.qkv_bias,
            attn_drop=c.attn_drop,
            proj_drop=c.proj_drop,
            ffn_drop=c.ffn_drop,
            ffn_activation=c.activation,
            padding_type=c.padding_type,
        )

        # Encoder memory shapes
        self.mem_shapes = self.encoder.get_mem_shapes()

        # Decoder initialisation: learnable parameter
        coarse_T, coarse_C = self.mem_shapes[-1]
        self.dec_init = nn.Parameter(
            torch.randn(1, coarse_T, coarse_C) * 0.02
        )
        self.z_proj = nn.Linear(coarse_C, coarse_C)

        # Decoder positional embedding
        self.dec_pos_embed = PosEmbed1D(
            embed_dim=coarse_C, maxT=coarse_T,
        )

        # Window Transformer Decoder
        dec_depth = [1] * num_blocks
        if len(dec_depth) < len(self.mem_shapes):
            dec_depth = dec_depth + [dec_depth[-1]] * (
                len(self.mem_shapes) - len(dec_depth)
            )
        self.decoder = WindowTransformerDecoder(
            target_len=T_enc,
            mem_shapes=self.mem_shapes,
            depth=dec_depth,
            window_sizes=window_sizes,
            num_heads=c.num_heads,
            qkv_bias=c.qkv_bias,
            attn_drop=c.attn_drop,
            proj_drop=c.proj_drop,
            ffn_drop=c.ffn_drop,
            ffn_activation=c.activation,
        )

        # Final decoder: Upsample1D + Conv1D
        finest_C = self.mem_shapes[0][-1]
        self.final_decoder = FinalDecoder1D(
            target_len=T_enc,
            dim=finest_C,
            num_conv_layers=c.num_conv_layers,
            activation=c.activation,
        )

        # Temporal projection: T_enc → pred_len
        self.temporal_proj = nn.Linear(T_enc, pred_len)

        # Channel projection → c_out
        self.dec_final_proj = nn.Linear(finest_C, c_out)

    # ==================================================================
    # 3D construction
    # ==================================================================

    def _build_3d(self, c: EarthformerConfig) -> None:
        """Build the 3-D (spatiotemporal) architecture."""
        seq_len = c.seq_len
        pred_len = c.pred_len
        enc_in = c.enc_in
        c_out = c.c_out
        H = c.input_height
        W = c.input_width
        base_units = c.base_units
        num_blocks = c.num_blocks
        ds = c.downsample_scale_3d

        if isinstance(ds, int):
            ds = (1, ds, ds)
        ds = tuple(ds)

        # Initial encoder: Conv2D + PatchMerge3D
        self.initial_encoder = InitialEncoder(
            dim=enc_in,
            out_dim=base_units,
            downsample_scale=ds[1] if ds[1] == ds[2] else ds[1:],
            num_conv_layers=c.num_conv_layers,
            activation=c.activation,
            padding_type=c.padding_type,
        )

        # Compute spatial shape after initial encoder
        ds_s = ds[1]  # spatial downsample factor
        H_enc = H // ds_s if ds_s > 1 else H
        W_enc = W // ds_s if ds_s > 1 else W
        T_enc = seq_len
        enc_input_shape = (T_enc, H_enc, W_enc, base_units)

        # Encoder positional embedding
        self.enc_pos_embed = PosEmbed(
            embed_dim=base_units,
            maxT=T_enc,
            maxH=H_enc,
            maxW=W_enc,
            typ=c.pos_embed_type,
        )

        # Cuboid Transformer Encoder
        depth_list = [1] * num_blocks
        cuboid_size = [tuple(c.cuboid_size)]

        self.encoder = CuboidTransformerEncoder(
            input_shape=enc_input_shape,
            base_units=base_units,
            depth=depth_list,
            downsample=ds_s,
            block_cuboid_size=cuboid_size,
            num_heads=c.num_heads,
            qkv_bias=c.qkv_bias,
            attn_drop=c.attn_drop,
            proj_drop=c.proj_drop,
            ffn_drop=c.ffn_drop,
            ffn_activation=c.activation,
            padding_type=c.padding_type,
        )

        # Encoder memory shapes
        self.mem_shapes = self.encoder.get_mem_shapes()

        # Decoder initialisation: learnable parameter
        coarse_shape = self.mem_shapes[-1]  # (T_c, H_c, W_c, C_c)
        self.dec_init = nn.Parameter(
            torch.randn(1, *coarse_shape) * 0.02
        )
        self.z_proj = nn.Linear(coarse_shape[-1], coarse_shape[-1])

        # Decoder positional embedding
        self.dec_pos_embed = PosEmbed(
            embed_dim=coarse_shape[-1],
            maxT=coarse_shape[0],
            maxH=coarse_shape[1],
            maxW=coarse_shape[2],
            typ=c.pos_embed_type,
        )

        # Cuboid Transformer Decoder
        dec_depth = [1] * num_blocks
        if len(dec_depth) < len(self.mem_shapes):
            dec_depth = dec_depth + [dec_depth[-1]] * (
                len(self.mem_shapes) - len(dec_depth)
            )
        cross_cuboid_size = [tuple(c.cross_cuboid_size)]

        self.decoder = CuboidTransformerDecoder(
            target_temporal_length=T_enc,
            mem_shapes=self.mem_shapes,
            depth=dec_depth,
            block_cuboid_size=cross_cuboid_size,
            num_heads=c.num_heads,
            qkv_bias=c.qkv_bias,
            attn_drop=c.attn_drop,
            proj_drop=c.proj_drop,
            ffn_drop=c.ffn_drop,
            ffn_activation=c.activation,
            padding_type=c.padding_type,
        )

        # Final decoder: Upsample3D + Conv2D (back to original H, W)
        finest_C = self.mem_shapes[0][-1]
        target_thw = (T_enc, H, W)

        self.final_decoder = FinalDecoder(
            target_thw=target_thw,
            dim=finest_C,
            num_conv_layers=c.num_conv_layers,
            activation=c.activation,
        )

        # Temporal projection: seq_len → pred_len
        self.temporal_proj = nn.Linear(seq_len, pred_len)

        # Channel projection → c_out
        self.dec_final_proj = nn.Linear(finest_C, c_out)

        # Save spatial dims for forward
        self._H = H
        self._W = W
        self._W_enc = W_enc

    # ==================================================================
    # Forward
    # ==================================================================

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: Input tensor.
                - **1D mode**: ``(B, T_in, C_in)``
                - **3D mode**: ``(B, T_in, H, W, C_in)``

        Returns:
            Predictions.
                - **1D mode**: ``(B, T_out, C_out)``
                - **3D mode**: ``(B, T_out, H, W, C_out)``
        """
        if self.mode == "1d":
            return self._forecast_1d(input_ids)
        return self._forecast_3d(input_ids)

    def _forecast_1d(self, x: torch.Tensor) -> torch.Tensor:
        """1-D forecasting pipeline.

        Args:
            x: ``(B, T_in, C_in)``

        Returns:
            ``(B, T_out, C_out)``
        """
        B = x.shape[0]

        # 1. Initial encoder
        x = self.initial_encoder(x)  # (B, T_enc, base_units)

        # 2. Positional embedding
        x = self.enc_pos_embed(x)

        # 3. Encode
        mem_l = self.encoder(x)

        # 4. Decoder init (learnable, expand to batch)
        z = self.dec_init.expand(B, -1, -1)  # (B, T_coarse, C_coarse)

        # 5. Decoder pos embed + project
        z = self.dec_pos_embed(z)
        z = self.z_proj(z)

        # 6. Decode
        dec_out = self.decoder(z, mem_l)

        # 7. Final decoder
        dec_out = self.final_decoder(dec_out)  # (B, T_enc, C)

        # 8. Channel projection
        dec_out = self.dec_final_proj(dec_out)  # (B, T_enc, c_out)

        # 9. Temporal projection: (B, c_out, T_enc) → (B, c_out, pred_len)
        out = self.temporal_proj(dec_out.transpose(1, 2)).transpose(1, 2)

        return out

    def _forecast_3d(self, x: torch.Tensor) -> torch.Tensor:
        """3-D forecasting pipeline.

        Args:
            x: ``(B, T_in, H, W, C_in)``

        Returns:
            ``(B, T_out, H, W, C_out)``
        """
        B, T_in, H, W, C_in = x.shape

        # 1. Initial encoder
        x = self.initial_encoder(x)  # (B, T, H', W', base_units)

        # 2. Positional embedding
        x = self.enc_pos_embed(x)

        # 3. Encode
        mem_l = self.encoder(x)

        # 4. Decoder init (learnable, expand to batch)
        z = self.dec_init.expand(B, -1, -1, -1, -1)

        # 5. Decoder pos embed + project
        z = self.dec_pos_embed(z)
        z = self.z_proj(z)

        # 6. Decode
        dec_out = self.decoder(z, mem_l)

        # 7. Final decoder
        dec_out = self.final_decoder(dec_out)  # (B, T, H', W', C)

        # 8. Channel projection
        dec_out = self.dec_final_proj(dec_out)  # (B, T, H', W', c_out)

        # 9. Temporal projection:
        # (B, T_in, H, W, c_out) → (B, c_out*H*W, T_in) → temporal_proj
        # → (B, c_out*H*W, pred_len) → reshape
        Hp, Wp = dec_out.shape[2], dec_out.shape[3]
        c_out = dec_out.shape[4]
        # Flatten spatial + channel, project temporal
        flat = dec_out.permute(0, 2, 3, 4, 1).reshape(B, Hp * Wp * c_out, T_in)
        flat = self.temporal_proj(flat)  # (B, Hp*Wp*c_out, pred_len)
        out = flat.reshape(B, Hp, Wp, c_out, -1).permute(0, 4, 1, 2, 3)

        return out

    # ==================================================================
    # BaseTransformerModel interface
    # ==================================================================

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config_obj
        return [
            ("mode", self.mode),
            ("seq_len", c.seq_len),
            ("pred_len", c.pred_len),
            ("enc_in", c.enc_in),
            ("c_out", c.c_out),
            ("base_units", c.base_units),
            ("num_heads", c.num_heads),
            ("num_blocks", c.num_blocks),
        ]

    def _validate_config(self) -> None:
        """Validate that required Earthformer configuration keys exist."""
        required = ["seq_len", "pred_len", "enc_in", "c_out"]
        for key in required:
            if key not in self.config:
                raise ValueError(
                    f"Missing required parameter '{key}' in Earthformer "
                    f"configuration."
                )

    # ==================================================================
    # Training / evaluation
    # ==================================================================

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """Perform a single training step.

        Args:
            batch: Dictionary with keys ``x`` and ``y``.
            optimizer: Optimizer instance.
            loss_fn: Loss function.
            device: Device string.

        Returns:
            Scalar loss value.
        """
        self.train()
        x = batch["x"].to(device)
        y = batch["y"].to(device)

        optimizer.zero_grad()
        pred = self.forward(x)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        return loss.item()

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """Perform a single evaluation step.

        Args:
            batch: Dictionary with keys ``x`` and ``y``.
            loss_fn: Loss function.
            device: Device string.

        Returns:
            Tuple of (loss_value, metrics_dict).
        """
        self.eval()
        with torch.no_grad():
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            pred = self.forward(x)
            loss = loss_fn(pred, y)
        return loss.item(), {"predictions": pred}
