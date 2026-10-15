"""
MultiPatchFormer model implementation.

**MultiPatchFormer** uses multi-scale patch embeddings at four
resolutions, temporal self-attention (channel-independent), a
channel-wise encoder, and a semi-autoregressive decoder.

Architecture overview::

    x (B, L, N)  →  [Instance Norm]
                 →  MultiScalePatchEmbedding → (B*N, P, D)
                 →  Temporal Encoder (e_layers, channel-independent)
                 →  Reshape → (B, N, P*D) → Conv1d(P*D, D, 1) → (B, N, D)
                 →  Channel Encoder (1 layer, channel-wise attention)
                 →  Semi-Autoregressive Decoder (n_sar_steps linear projections)
                 →  (B, pred_len, N)  →  [Instance Denorm]  →  output

Based on: https://github.com/thuml/Time-Series-Library
Paper: "MultiPatchFormer: A Multi-Scale Multi-Patch Transformer for time
        series forecasting" (Nature Scientific Reports, 2024)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ...data.revin import RevIN
from ...interfaces.base_model import BaseTransformerModel
from .config import MultiPatchFormerConfig
from .embed import MultiScalePatchEmbedding
from .encoder import EncoderLayer


class MultiPatchFormer(BaseTransformerModel):
    """
    MultiPatchFormer: A Multi-Scale Multi-Patch Transformer.

    The model receives raw encoder input ``(B, seq_len, enc_in)`` and
    produces predictions ``(B, pred_len, c_out)``.  It does **not**
    require a decoder input or time marks.

    Args:
        config: Dictionary or :class:`MultiPatchFormerConfig`.
    """

    def __init__(self, config: Dict[str, Any] | MultiPatchFormerConfig):
        """Build the module; see the class docstring for the arguments."""
        if isinstance(config, dict):
            config = MultiPatchFormerConfig(**config)

        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.enc_in = config.enc_in
        self.d_model = config.d_model

        # Instance normalization via RevIN
        self.revin = RevIN(num_features=config.enc_in, affine=False)

        assert config.pred_len >= config.n_sar_steps, (
            f"pred_len ({config.pred_len}) must be >= "
            f"n_sar_steps ({config.n_sar_steps})"
        )

        # ---- Multi-scale patch embedding ----
        self.enc_embedding = MultiScalePatchEmbedding(
            seq_len=config.seq_len,
            d_model=config.d_model,
            patch_sizes=config.patch_sizes,
            patch_strides=config.patch_strides,
        )
        self.num_patches = self.enc_embedding.num_patches

        # ---- Temporal encoder (channel-independent) ----
        self.temporal_encoder = nn.ModuleList([
            EncoderLayer(
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
                channel_wise=False,
                use_causal=config.use_causal,
            )
            for _ in range(config.e_layers)
        ])

        # ---- Channel embedding: flatten patch tokens → d_model ----
        self.channel_embed = nn.Conv1d(
            in_channels=config.d_model * self.num_patches,
            out_channels=config.d_model,
            kernel_size=1,
        )

        # ---- Channel encoder (single layer, channel-wise) ----
        # Channels have no temporal order — causal masking is nonsensical here
        self.channel_encoder = EncoderLayer(
            d_model=config.d_model,
            n_heads=config.n_heads,
            d_ff=config.d_ff,
            dropout=config.dropout,
            channel_wise=True,
            use_causal=False,
        )

        # ---- Semi-autoregressive decoder ----
        chunk_size = config.pred_len // config.n_sar_steps
        self.sar_linears = nn.ModuleList()
        for i in range(config.n_sar_steps):
            in_dim = config.d_model + i * chunk_size
            if i < config.n_sar_steps - 1:
                out_dim = chunk_size
            else:
                # last step picks up the remainder
                out_dim = config.pred_len - (config.n_sar_steps - 1) * chunk_size
            self.sar_linears.append(nn.Linear(in_dim, out_dim))

    # ==================================================================
    # repr / validate
    # ==================================================================

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config_obj
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("e_layers", c.e_layers),
            ("d_ff", c.d_ff),
            ("n_scales", len(c.patch_sizes)),
            ("n_sar_steps", c.n_sar_steps),
            ("dropout", c.dropout),
        ]

    def _validate_config(self) -> None:
        """Check that the required config keys are present.

        Raises:
            ValueError: If a required key is missing.
        """
        required = [
            "seq_len", "pred_len", "enc_in", "c_out",
            "d_model", "n_heads", "e_layers",
        ]
        for key in required:
            if key not in self.config:
                raise ValueError(
                    f"Missing required parameter '{key}' in "
                    "MultiPatchFormer config."
                )

    # ==================================================================
    # Forward
    # ==================================================================

    def forward(
        self,
        input_ids: torch.Tensor,
        input_marks: Optional[torch.Tensor] = None,
        decoder_input_ids: Optional[torch.Tensor] = None,
        decoder_input_marks: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: ``(B, seq_len, enc_in)``
            input_marks: Ignored.
            decoder_input_ids: Ignored.
            decoder_input_marks: Ignored.

        Returns:
            ``(B, pred_len, c_out)``
        """
        x_enc = input_ids  # (B, L, C)
        B, L, C = x_enc.shape

        # ---- Instance normalization ----
        x_enc = self.revin(x_enc, "norm")

        # ---- Multi-scale patch embedding ----
        # (B, L, C) → (B*C, P, D)
        enc_out = self.enc_embedding(x_enc)

        # ---- Temporal encoding (channel-independent) ----
        for layer in self.temporal_encoder:
            enc_out, _ = layer(enc_out)  # (B*C, P, D)

        # ---- Reshape for channel encoding ----
        P = self.num_patches
        D = self.d_model
        # (B*C, P, D) → (B, C, P*D) → permute → (B, P*D, C)
        x_ch = enc_out.reshape(B, C, P * D)
        # Conv1d(P*D, D, 1): (B, P*D, C) → (B, D, C) → transpose → (B, C, D)
        x_ch = self.channel_embed(x_ch.permute(0, 2, 1)).transpose(1, 2)

        # ---- Channel encoding ----
        x_ch, _ = self.channel_encoder(x_ch)  # (B, C, D)

        # ---- Semi-autoregressive decoder ----
        accumulated = x_ch  # (B, C, D)
        forecasts = []
        for i, linear in enumerate(self.sar_linears):
            chunk = linear(accumulated)  # (B, C, chunk_size)
            forecasts.append(chunk)
            if i < len(self.sar_linears) - 1:
                accumulated = torch.cat([accumulated, chunk], dim=-1)

        # (B, C, pred_len) → (B, pred_len, C)
        dec_out = torch.cat(forecasts, dim=-1).permute(0, 2, 1)

        # ---- Instance de-normalization ----
        dec_out = self.revin(dec_out, "denorm")

        return dec_out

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
        """
        Single training step.

        Accepted batch formats:

        * Encoder-only: ``{'x': ..., 'y': ...}``
        * Seq2Seq-compatible: ``{'x': ..., 'x_mark': ..., 'y': ...,
          'y_full': ..., 'y_mark': ...}``

        Only ``x`` and ``y`` are used; the rest are silently ignored.
        """
        self.train()
        x = batch["x"].float().to(device)
        y = batch["y"].float().to(device)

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
        """Single evaluation step."""
        self.eval()
        with torch.no_grad():
            x = batch["x"].float().to(device)
            y = batch["y"].float().to(device)
            pred = self.forward(x)
            loss = loss_fn(pred, y)
        return loss.item(), {"predictions": pred}
