"""
Earthformer model implementation.

**Earthformer** is a space-time Transformer with **Cuboid Attention**
designed for Earth system forecasting.  It processes 5-D
spatiotemporal tensors ``(B, T, H, W, C)`` through a hierarchical
encoder-decoder architecture:

1. **InitialEncoder** – optional Conv2D + PatchMerge to project from
   raw input channels to ``base_units``.
2. **CuboidTransformerEncoder** – multi-scale encoder with
   StackCuboidSelfAttention blocks and PatchMerging3D downsampling.
3. **Decoder initialisation** – generate the initial decoder input
   from the encoder's final memory (``z_init_method``).
4. **CuboidTransformerDecoder** – hierarchical decoder with
   self-attention, cross-attention, and upsampling.
5. **FinalDecoder** – Upsample + Conv2D back to the original spatial
   resolution.
6. **Final projection** – linear layer to map to ``C_out``.

Adaptation notes
----------------
The original implementation (Amazon Science) uses ``einops`` for tensor
reshaping.  This version replaces all ``einops`` calls with native
PyTorch ``reshape`` / ``permute`` / ``expand`` operations.

Based on: https://github.com/amazon-science/earth-forecasting-transformer
Paper: "Earthformer: Exploring Space-Time Transformers for Earth System
        Forecasting" — NeurIPS 2022
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.interfaces.base_model import BaseTransformerModel
from src.models.earthformer.config import EarthformerConfig
from src.models.earthformer.embed import (
    InitialEncoder,
    FinalDecoder,
    PosEmbed,
)
from src.models.earthformer.encoder import CuboidTransformerEncoder
from src.models.earthformer.decoder import CuboidTransformerDecoder


class Earthformer(BaseTransformerModel):
    """
    Earthformer: Cuboid Transformer for Earth System Forecasting.

    Architecture overview::

        x  →  InitialEncoder  →  (+enc_pos_embed)  →  Encoder  →  mem_l
                                                                     │
        initial_z (+dec_pos_embed) → z_proj  →  Decoder  ←──────────┘
                                                   │
        y  ←  dec_final_proj  ←  FinalDecoder  ←───┘

    The model operates on 5-D spatiotemporal tensors with layout
    ``(B, T, H, W, C)`` throughout the pipeline.

    Args:
        config: Dictionary or :class:`EarthformerConfig` with model
                hyper-parameters.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize Earthformer model.

        Args:
            config: Configuration dictionary or :class:`EarthformerConfig`.
        """
        if isinstance(config, dict):
            config_obj = EarthformerConfig(**config)
        else:
            config_obj = config
        super().__init__(config_obj.to_dict())
        self.config_obj = config_obj

        T_in, H_in, W_in, C_in = config_obj.input_shape
        T_out, H_out, W_out, C_out = config_obj.target_shape
        base_units = config_obj.base_units

        # ==============================================================
        # Initial Encoder  (Conv2D + PatchMerge → base_units)
        # ==============================================================
        self.initial_encoder = InitialEncoder(
            dim=C_in,
            out_dim=base_units,
            downsample_scale=config_obj.initial_downsample_scale,
            num_conv_layers=config_obj.initial_downsample_conv_layers,
            activation=config_obj.initial_downsample_activation,
            padding_type=config_obj.padding_type,
        )

        # Compute the spatial shape after the initial encoder
        # PatchMerging3D with downsample=(1, scale, scale)
        ds = config_obj.initial_downsample_scale
        H_enc = H_in // ds if ds > 1 else H_in
        W_enc = W_in // ds if ds > 1 else W_in
        T_enc = T_in  # temporal dimension unchanged in initial encoder
        enc_input_shape = (T_enc, H_enc, W_enc, base_units)

        # ==============================================================
        # Encoder positional embedding
        # ==============================================================
        self.enc_pos_embed = PosEmbed(
            embed_dim=base_units,
            maxT=T_enc,
            maxH=H_enc,
            maxW=W_enc,
            typ=config_obj.pos_embed_type,
        )

        # ==============================================================
        # Cuboid Transformer Encoder
        # ==============================================================
        self.encoder = CuboidTransformerEncoder(
            input_shape=enc_input_shape,
            base_units=base_units,
            block_units=config_obj.block_units,
            scale_alpha=config_obj.scale_alpha,
            depth=config_obj.enc_depth,
            downsample=config_obj.downsample,
            downsample_type=config_obj.downsample_type,
            block_cuboid_size=config_obj.enc_cuboid_size,
            block_strategy=config_obj.enc_cuboid_strategy,
            block_shift_size=config_obj.enc_shift_size,
            num_heads=config_obj.num_heads,
            attn_drop=config_obj.attn_drop,
            proj_drop=config_obj.proj_drop,
            ffn_drop=config_obj.ffn_drop,
            ffn_activation=config_obj.ffn_activation,
            gated_ffn=config_obj.gated_ffn,
            norm_layer=config_obj.norm_layer,
            use_inter_ffn=config_obj.enc_use_inter_ffn,
            padding_type=config_obj.padding_type,
            use_relative_pos=config_obj.use_relative_pos,
            self_attn_use_final_proj=config_obj.self_attn_use_final_proj,
        )

        # Encoder memory shapes (fine → coarse)
        self.mem_shapes = self.encoder.get_mem_shapes()

        # ==============================================================
        # Decoder initialisation (z_init)
        # ==============================================================
        self.z_init_method = config_obj.z_init_method
        coarse_shape = self.mem_shapes[-1]  # (T_c, H_c, W_c, C_c)

        # Derive temporal length of decoder at coarsest scale
        self.T_out = T_out

        # z_proj: project initial decoder input to coarsest channel dim
        self.z_proj = nn.Linear(coarse_shape[-1], coarse_shape[-1])

        # Decoder positional embedding at coarsest resolution
        self.dec_pos_embed = PosEmbed(
            embed_dim=coarse_shape[-1],
            maxT=T_out,
            maxH=coarse_shape[1],
            maxW=coarse_shape[2],
            typ=config_obj.pos_embed_type,
        )

        # ==============================================================
        # Cuboid Transformer Decoder
        # ==============================================================
        # Decoder depth list must match number of encoder scales
        dec_depth = config_obj.dec_depth
        num_enc_scales = len(self.mem_shapes)
        if len(dec_depth) < num_enc_scales:
            # Pad with the last depth value
            dec_depth = list(dec_depth) + [dec_depth[-1]] * (
                num_enc_scales - len(dec_depth)
            )

        self.decoder = CuboidTransformerDecoder(
            target_temporal_length=T_out,
            mem_shapes=self.mem_shapes,
            cross_start=config_obj.dec_cross_start,
            depth=dec_depth,
            upsample_type=config_obj.upsample_type,
            upsample_kernel_size=config_obj.upsample_kernel_size,
            block_self_cuboid_size=config_obj.dec_self_cuboid_size,
            block_self_cuboid_strategy=config_obj.dec_self_cuboid_strategy,
            block_self_shift_size=config_obj.dec_self_shift_size,
            block_cross_cuboid_hw=config_obj.dec_cross_cuboid_hw,
            block_cross_cuboid_strategy=config_obj.dec_cross_cuboid_strategy,
            block_cross_shift_hw=config_obj.dec_cross_shift_hw,
            block_cross_n_temporal=config_obj.dec_cross_n_temporal,
            num_heads=config_obj.num_heads,
            attn_drop=config_obj.attn_drop,
            proj_drop=config_obj.proj_drop,
            ffn_drop=config_obj.ffn_drop,
            ffn_activation=config_obj.ffn_activation,
            gated_ffn=config_obj.gated_ffn,
            norm_layer=config_obj.norm_layer,
            use_inter_ffn=config_obj.dec_use_inter_ffn,
            max_temporal_relative=config_obj.max_temporal_relative,
            padding_type=config_obj.padding_type,
            hierarchical_pos_embed=config_obj.dec_hierarchical_pos_embed,
            pos_embed_type=config_obj.pos_embed_type,
            use_relative_pos=config_obj.use_relative_pos,
            self_attn_use_final_proj=config_obj.self_attn_use_final_proj,
            use_first_self_attn=config_obj.dec_use_first_self_attn,
        )

        # ==============================================================
        # Final Decoder (Upsample + Conv2D → original resolution)
        # ==============================================================
        finest_C = self.mem_shapes[0][-1]  # channel dim at finest scale
        target_thw = (T_out, H_enc, W_enc)

        self.final_decoder = FinalDecoder(
            target_thw=target_thw,
            dim=finest_C,
            num_conv_layers=config_obj.final_upsample_conv_layers,
            activation=config_obj.ffn_activation,
        )

        # Final linear projection → C_out
        self.dec_final_proj = nn.Linear(finest_C, C_out)

    # ------------------------------------------------------------------
    # z initialisation
    # ------------------------------------------------------------------

    def _get_initial_z(
        self, final_mem: torch.Tensor, T_out: int
    ) -> torch.Tensor:
        """Generate the initial decoder input from encoder memory.

        Args:
            final_mem: Coarsest encoder memory
                ``(B, T_c, H_c, W_c, C_c)``.
            T_out: Target temporal length.

        Returns:
            ``(B, T_out, H_c, W_c, C_c)``
        """
        B, T_c, H_c, W_c, C_c = final_mem.shape

        if self.z_init_method == "zeros":
            return torch.zeros(
                B, T_out, H_c, W_c, C_c,
                device=final_mem.device, dtype=final_mem.dtype,
            )
        if self.z_init_method == "mean":
            # Average over the temporal dimension
            mean_val = final_mem.mean(dim=1, keepdim=True)  # (B,1,H,W,C)
            return mean_val.expand(B, T_out, H_c, W_c, C_c)
        if self.z_init_method == "last":
            # Repeat the last frame
            last_frame = final_mem[:, -1:, :, :, :]  # (B,1,H,W,C)
            return last_frame.expand(B, T_out, H_c, W_c, C_c)
        if self.z_init_method == "nearest_interp":
            # Nearest-neighbour interpolation along T
            # (B, C, T, H, W) for F.interpolate
            x = final_mem.permute(0, 4, 1, 2, 3)
            x = F.interpolate(
                x, size=(T_out, H_c, W_c), mode="nearest"
            )
            return x.permute(0, 2, 3, 4, 1)  # back to BTHWC
        raise ValueError(
            f"Unknown z_init_method '{self.z_init_method}'. "
            f"Expected one of: 'zeros', 'mean', 'last', 'nearest_interp'."
        )

    # ------------------------------------------------------------------
    # BaseTransformerModel interface
    # ------------------------------------------------------------------

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return architecture-specific parameters for ``__repr__``."""
        c = self.config_obj
        return [
            ("input_shape", c.input_shape),
            ("target_shape", c.target_shape),
            ("base_units", c.base_units),
            ("num_heads", c.num_heads),
            ("enc_depth", c.enc_depth),
            ("dec_depth", c.dec_depth),
            ("downsample", c.downsample),
            ("z_init_method", c.z_init_method),
            ("pos_embed_type", c.pos_embed_type),
        ]

    def _validate_config(self) -> None:
        """Validate that required Earthformer configuration keys exist."""
        required = ["input_shape", "target_shape"]
        for key in required:
            if key not in self.config:
                raise ValueError(
                    f"Missing required parameter '{key}' in Earthformer "
                    f"configuration."
                )

        # Validate shapes are 4-tuples
        for key in required:
            shape = self.config[key]
            if not isinstance(shape, (tuple, list)) or len(shape) != 4:
                raise ValueError(
                    f"'{key}' must be a 4-tuple (T, H, W, C), got {shape}."
                )

        # Spatial dims must match
        in_shape = self.config["input_shape"]
        tgt_shape = self.config["target_shape"]
        if in_shape[1] != tgt_shape[1] or in_shape[2] != tgt_shape[2]:
            raise ValueError(
                f"Input spatial dims {in_shape[1:3]} must match "
                f"target spatial dims {tgt_shape[1:3]}."
            )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: Input spatiotemporal tensor
                ``(B, T_in, H, W, C_in)``.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            Predictions ``(B, T_out, H, W, C_out)``.
        """
        # 1. Initial encoder: project to base_units + optional downsample
        x = self.initial_encoder(input_ids)  # (B, T, H', W', base_units)

        # 2. Add encoder positional embeddings
        x = self.enc_pos_embed(x)

        # 3. Encode → list of multi-scale memories
        mem_l = self.encoder(x)  # [fine, …, coarse]

        # 4. Generate initial decoder input from coarsest memory
        initial_z = self._get_initial_z(mem_l[-1], self.T_out)

        # 5. Add decoder positional embeddings + project
        initial_z = self.dec_pos_embed(initial_z)
        initial_z = self.z_proj(initial_z)

        # 6. Decode (coarse → fine)
        dec_out = self.decoder(initial_z, mem_l)

        # 7. Final decoder (upsample back to encoder spatial resolution)
        dec_out = self.final_decoder(dec_out)

        # 8. Final linear projection → C_out
        out = self.dec_final_proj(dec_out)

        return out

    # ------------------------------------------------------------------
    # Training / evaluation
    # ------------------------------------------------------------------

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """Perform a single training step.

        Args:
            batch: Dictionary with keys ``input`` and ``target``.
            optimizer: Optimizer instance.
            loss_fn: Loss function.
            device: Device string.

        Returns:
            Scalar loss value.
        """
        self.train()
        x = batch["input"].to(device)
        y = batch["target"].to(device)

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
            batch: Dictionary with keys ``input`` and ``target``.
            loss_fn: Loss function.
            device: Device string.

        Returns:
            Tuple of (loss_value, metrics_dict).
        """
        self.eval()
        with torch.no_grad():
            x = batch["input"].to(device)
            y = batch["target"].to(device)
            pred = self.forward(x)
            loss = loss_fn(pred, y)
        return loss.item(), {"predictions": pred}
