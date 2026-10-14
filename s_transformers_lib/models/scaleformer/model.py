"""
Scaleformer – main model file.

Reference: https://github.com/BorealisAI/scaleformer
Paper:     https://arxiv.org/abs/2206.04038  (ICLR 2023)

Scaleformer is a *multi-scale framework* that wraps a standard Transformer
encoder-decoder.  It iteratively refines a forecasted time series from the
coarsest scale to the original resolution using **shared weights**,
**scale-aware embeddings**, and **cross-scale normalisation**.
"""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...interfaces.base_model import BaseTransformerModel
from .config import ScaleformerConfig
from .embed import ScaleAwareDataEmbedding
from .encoder import Encoder, EncoderLayer
from .decoder import Decoder, DecoderLayer


# ───────────────────────── helper: avg-pool downsampler ──────────────────


class MovingAvgDownsample(nn.Module):
    """Down-sample a time series by average-pooling with stride = scale."""

    def forward(self, x: torch.Tensor, scale: int = 1) -> torch.Tensor:
        """
        Args:
            x: (B, L, C) or ``None``.
            scale: pooling kernel / stride.
        Returns:
            (B, L // scale, C) or ``None``.
        """
        if x is None:
            return None
        if scale == 1:
            return x
        # avg_pool1d expects (B, C, L)
        return F.avg_pool1d(
            x.transpose(1, 2), kernel_size=scale, stride=scale
        ).transpose(1, 2)


class ScaleformerDefaultBackbone(nn.Module):
    """Default shared encoder-decoder backbone for Scaleformer."""

    def __init__(self, config: ScaleformerConfig) -> None:
        """Build the default transformer encoder and decoder.

        Args:
            config: The model configuration.
        """
        super().__init__()
        c = config
        self.encoder = Encoder(
            layers=[
                EncoderLayer(
                    d_model=c.d_model,
                    n_heads=c.n_heads,
                    d_ff=c.d_ff,
                    dropout=c.dropout,
                    activation=c.activation,
                )
                for _ in range(c.e_layers)
            ],
            d_model=c.d_model,
        )
        self.decoder = Decoder(
            layers=[
                DecoderLayer(
                    d_model=c.d_model,
                    n_heads=c.n_heads,
                    d_ff=c.d_ff,
                    dropout=c.dropout,
                    activation=c.activation,
                )
                for _ in range(c.d_layers)
            ],
            d_model=c.d_model,
            c_out=c.c_out,
        )

    def forward(self, enc_emb: torch.Tensor, dec_emb: torch.Tensor) -> torch.Tensor:
        """Encode, then decode with cross-attention to the encoder output.

        Args:
            enc_emb: Encoder embedding ``(B, L_enc, d_model)``.
            dec_emb: Decoder embedding ``(B, L_dec, d_model)``.

        Returns:
            Decoder output ``(B, L_dec, c_out)``.
        """
        memory = self.encoder(enc_emb)
        return self.decoder(dec_emb, memory)


# ────────────────────────────── Scaleformer ─────────────────────────────


class Scaleformer(BaseTransformerModel):
    """
    Scaleformer: Iterative Multi-scale Refining Transformers for Time Series
    Forecasting (ICLR 2023).

    The model processes the input at *multiple* temporal resolutions, from
    the coarsest to the finest, using a **shared** Transformer encoder-decoder.
    At each scale the decoder is initialised either from scratch (first scale)
    or from the *upsampled* output of the previous, coarser scale.  A
    cross-scale normalisation scheme (mean and optional std) keeps the
    signal well-conditioned across resolutions.
    """

    def __init__(
        self,
        config: ScaleformerConfig,
        backbone: Optional[nn.Module] = None,
    ):
        """Validate the configuration and build the multi-scale model.

        Args:
            config: A :class:`ScaleformerConfig`.
            backbone: Optional encoder-decoder replacing the default one.

        Raises:
            TypeError: If ``config`` is not a :class:`ScaleformerConfig`.
            AssertionError: If ``ScaleformerConfig.validate()`` rejects a value.
        """
        self.config = config
        self._validate_config()
        super().__init__(config)
        self._external_backbone = backbone
        self._build_model()

    # ---------------------------------------------------------------- repr

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("e_layers", c.e_layers),
            ("d_layers", c.d_layers),
            ("d_ff", c.d_ff),
            ("scales", c.scales),
            ("scale_factor", c.scale_factor),
            ("backbone", c.backbone),
            ("dropout", c.dropout),
        ]

    # -------------------------------------------------------------- config

    def _validate_config(self) -> None:
        """Check the config type and run its own validation.

        Raises:
            TypeError: If the config is not a :class:`ScaleformerConfig`.
            AssertionError: If ``ScaleformerConfig.validate()`` rejects a value.
        """
        if not isinstance(self.config, ScaleformerConfig):
            raise TypeError(
                f"config must be ScaleformerConfig, got {type(self.config)}"
            )
        self.config.validate()

    # --------------------------------------------------------- build model

    def _build_model(self) -> None:
        """Create the scale-aware embeddings, the (default or injected) backbone and the moving-average downsampler.

        Raises:
            ValueError: If ``config.backbone`` is not supported and no backbone was injected.
        """
        c = self.config

        # Shared encoder / decoder embeddings
        self.enc_embedding = ScaleAwareDataEmbedding(
            c_in=c.enc_in,
            d_model=c.d_model,
            n_time_features=c.n_time_features,
            dropout=c.dropout,
            is_decoder=False,
        )
        self.dec_embedding = ScaleAwareDataEmbedding(
            c_in=c.dec_in,
            d_model=c.d_model,
            n_time_features=c.n_time_features,
            dropout=c.dropout,
            is_decoder=True,
        )

        # Shared encoder-decoder backbone (injectable)
        if self._external_backbone is not None:
            self.backbone = self._external_backbone
        elif c.backbone == "default":
            self.backbone = ScaleformerDefaultBackbone(c)
        else:
            raise ValueError(f"Unsupported Scaleformer backbone: {c.backbone}")

        # Compatibility attributes expected by existing code/tests.
        self.encoder = getattr(self.backbone, "encoder", None)
        self.decoder = getattr(self.backbone, "decoder", None)

        # Multi-scale helpers
        self.mv = MovingAvgDownsample()

    # ------------------------------------------------------------- forward

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor,
        x_dec: torch.Tensor,
        x_mark_dec: torch.Tensor,
        return_all_scales: bool = False,
        **kwargs,
    ) -> torch.Tensor | List[torch.Tensor]:
        """
        Multi-scale iterative refinement forward pass.

        Args:
            x_enc:      (B, seq_len, enc_in)    – encoder input values.
            x_mark_enc: (B, seq_len, n_time)    – encoder time features.
            x_dec:      (B, label_len+pred_len, dec_in) – decoder input values
                        (known label part + zeros/placeholders for forecast).
            x_mark_dec: (B, label_len+pred_len, n_time) – decoder time features.
            return_all_scales: if ``True`` return a list of per-scale outputs.
        Returns:
            If ``return_all_scales`` is ``False``: (B, pred_len, c_out).
            Otherwise: list of tensors at each scale.
        """
        c = self.config
        scales = c.scales
        first_scale = scales[0]
        label_len = x_dec.size(1) - c.pred_len

        dec_out_coarse: torch.Tensor | None = None
        prev_scale: int | None = None
        outputs: List[torch.Tensor] = []

        for scale in scales:
            # --- Down-sample encoder input to current scale ---
            enc_ds = self.mv(x_enc, scale)  # (B, seq_len/s, enc_in)

            # --- Construct decoder input at current scale ---
            if scale == first_scale:
                # First (coarsest) scale: simply down-sample
                dec_ds = self.mv(x_dec, scale)
            else:
                # Up-sample forecast from the previous (coarser) scale
                # Dynamic scale factor based on ratio between consecutive scales
                ratio = prev_scale // scale
                dec_ds = F.interpolate(
                    dec_out_coarse.detach().transpose(1, 2),
                    scale_factor=float(ratio),
                    mode="linear",
                ).transpose(1, 2)  # (B, L_new, c_out)
                # Replace the *known* part with actual down-sampled values
                ll_s = label_len // scale
                dec_ds[:, :ll_s, :] = self.mv(
                    x_dec[:, :label_len, :], scale
                )

            # --- Cross-scale normalisation ---
            ll_s = label_len // scale
            forecast_part = dec_ds[:, ll_s:, :]
            mean = torch.cat([enc_ds, forecast_part], dim=1).mean(
                dim=1, keepdim=True
            )
            enc_normed = enc_ds - mean
            dec_normed = dec_ds - mean

            if c.use_stdev_norm:
                stdev = torch.sqrt(
                    torch.cat([enc_ds, forecast_part], dim=1).var(
                        dim=1, keepdim=True, unbiased=False
                    )
                    + 1e-5
                ).detach()
                enc_normed = enc_normed / stdev
                dec_normed = dec_normed / stdev

            # --- Scale-aware embeddings ---
            enc_mark_s = x_mark_enc[:, scale // 2 :: scale]
            dec_mark_s = x_mark_dec[:, scale // 2 :: scale]

            enc_emb = self.enc_embedding(
                enc_normed,
                enc_mark_s,
                scale=scale,
                first_scale=first_scale,
                label_len_scaled=0,
            )
            dec_emb = self.dec_embedding(
                dec_normed,
                dec_mark_s,
                scale=scale,
                first_scale=first_scale,
                label_len_scaled=ll_s,
            )

            # --- Shared encoder → decoder ---
            backbone_out = self.backbone(enc_emb, dec_emb)
            if isinstance(backbone_out, tuple):
                dec_out_coarse = backbone_out[0]
            else:
                dec_out_coarse = backbone_out

            if dec_out_coarse.ndim != 3:
                raise ValueError(
                    "Scaleformer backbone must return a 3D tensor (B, L, C)."
                )

            # --- De-normalise ---
            if c.use_stdev_norm:
                dec_out_coarse = dec_out_coarse * stdev + mean
            else:
                dec_out_coarse = dec_out_coarse + mean

            pred_len_s = c.pred_len // scale
            outputs.append(dec_out_coarse[:, -pred_len_s:, :])
            prev_scale = scale

        if return_all_scales:
            return outputs
        # Final (finest) scale output
        return outputs[-1]

    # -------------------------------------------------------- train / eval

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """
        Single training step.

        Expected batch format::

            {
                'x':      (B, seq_len, enc_in),
                'x_mark': (B, seq_len, n_time_features),
                'y':      (B, pred_len, c_out),
                'y_mark': (B, label_len+pred_len, n_time_features),
            }
        """
        self.train()
        self.to(device)

        x = batch["x"].float().to(device)
        _xm = batch.get("x_mark")
        x_mark = _xm.float().to(device) if _xm is not None else None
        y = batch["y"].float().to(device)
        _ym = batch.get("y_mark")
        y_mark = _ym.float().to(device) if _ym is not None else None

        # Build decoder input: [label_part | zeros]
        y_full = batch.get("y_full")
        if y_full is not None:
            y_full = y_full.float().to(device)
        else:
            y_full = torch.cat([x[:, -self.config.label_len :, :], y], dim=1)

        dec_inp = torch.zeros(
            y_full.size(0), self.config.pred_len, y_full.size(-1),
            device=device,
        )
        dec_inp = torch.cat(
            [y_full[:, : self.config.label_len, :], dec_inp], dim=1
        )

        outputs = self.forward(x, x_mark, dec_inp, y_mark)
        loss = loss_fn(outputs, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """Evaluate the model on ``batch`` without gradients.

        The decoder input is the first ``label_len`` steps of ``y_full`` (built from
        the end of ``x`` and ``y`` when absent) followed by ``pred_len`` zeros.

        Args:
            batch: Dict with ``x``, ``y`` and optionally ``x_mark``, ``y_mark``, ``y_full``.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            ``(loss, {"mse": loss, "mae": ...})``; the ``"mse"`` entry holds the value
            of ``loss_fn``.
        """
        self.eval()
        self.to(device)

        with torch.no_grad():
            x = batch["x"].float().to(device)
            _xm = batch.get("x_mark")
            x_mark = _xm.float().to(device) if _xm is not None else None
            y = batch["y"].float().to(device)
            _ym = batch.get("y_mark")
            y_mark = _ym.float().to(device) if _ym is not None else None

            y_full = batch.get("y_full")
            if y_full is not None:
                y_full = y_full.float().to(device)
            else:
                y_full = torch.cat(
                    [x[:, -self.config.label_len :, :], y], dim=1
                )

            dec_inp = torch.zeros(
                y_full.size(0), self.config.pred_len, y_full.size(-1),
                device=device,
            )
            dec_inp = torch.cat(
                [y_full[:, : self.config.label_len, :], dec_inp], dim=1
            )

            outputs = self.forward(x, x_mark, dec_inp, y_mark)
            loss = loss_fn(outputs, y)
            metrics = {
                "mse": loss.item(),
                "mae": torch.mean(torch.abs(outputs - y)).item(),
            }
        return loss.item(), metrics
