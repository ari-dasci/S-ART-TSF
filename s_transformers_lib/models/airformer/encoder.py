"""
Encoder modules for AirFormer.

This module contains the higher-level building blocks that compose the
AirFormer encoder:

- **CT_MSA** (Causal Temporal Multi-head Self-Attention block):
  wraps :class:`TemporalAttention` with ``PreNorm`` and a feed-forward
  network, following the original AirFormer temporal encoder layer.
- **DS_MSA** (Spatial Multi-head Self-Attention block):
  wraps :class:`SpatialAttention` with ``PreNorm`` and a feed-forward
  network.  The original AirFormer uses dartboard-based spatial
  partitioning; this adaptation uses standard cross-channel attention
  for general time series.
- **AirFormerBlock**: one full encoder block consisting of an optional
  spatial attention sub-layer followed by a temporal attention sub-layer
  and batch normalisation.
- **LatentLayer** / **StochasticModel**: optional stochastic latent
  variable module for probabilistic forecasting (following the top-down
  generative model in the AirFormer paper).

Based on: https://github.com/yoshall/AirFormer
Paper: "AirFormer: Predicting Nationwide Air Quality in China with Transformers"
       https://arxiv.org/abs/2211.15979 / https://ojs.aaai.org/index.php/AAAI/article/view/26676
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .attention import (
    FeedForward,
    SpatialAttention,
    TemporalAttention,
)


# ------------------------------------------------------------------
# Encoder sub-layers
# ------------------------------------------------------------------

class CT_MSA(nn.Module):
    """Causal Temporal Multi-head Self-Attention block.

    Applies ``PreNorm`` → ``TemporalAttention`` → residual, then
    ``PreNorm`` → ``FeedForward`` → residual.

    Inputs and outputs have shape ``[B, d_model, N, T]``.

    Args:
        d_model: Hidden dimension of the Transformer.
        n_heads: Number of attention heads.
        mlp_expansion: Expansion factor for the feed-forward network.
        dropout: Dropout probability. Default: 0.0
        window_size: Causal window size (``None`` for full). Default: ``None``
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_expansion: int = 2,
        dropout: float = 0.0,
        window_size: Optional[int] = None,
    ):
        """Initialize CT_MSA block.

        Args:
            d_model: Model hidden dimension.
            n_heads: Number of attention heads.
            mlp_expansion: Feed-forward expansion factor.
            dropout: Dropout probability.
            window_size: Local causal window size.
        """
        super().__init__()
        self.temporal_attn = TemporalAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            window_size=window_size,
        )
        # PreNorm + FFN operate on the last dimension, so we need to
        # permute to [..., d_model] before and after.
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(
            dim=d_model,
            hidden_dim=d_model * mlp_expansion,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CT-MSA block.

        Args:
            x: Input tensor of shape ``[B, d_model, N, T]``.

        Returns:
            Output tensor of shape ``[B, d_model, N, T]``.
        """
        B, C, N, T = x.shape

        # --- Temporal attention sub-layer ---
        # Permute to [B, N, T, C] for LayerNorm on last dim
        residual = x
        x_perm = x.permute(0, 2, 3, 1)          # [B, N, T, C]
        x_perm = self.norm1(x_perm)
        x_normed = x_perm.permute(0, 3, 1, 2)   # [B, C, N, T]
        x = residual + self.dropout(self.temporal_attn(x_normed))

        # --- Feed-forward sub-layer ---
        residual = x
        x_perm = x.permute(0, 2, 3, 1)          # [B, N, T, C]
        x_perm = self.norm2(x_perm)
        x_perm = self.ff(x_perm)                 # [B, N, T, C]
        x = residual + self.dropout(x_perm.permute(0, 3, 1, 2))

        return x


class DS_MSA(nn.Module):
    """Spatial Multi-head Self-Attention block.

    Applies ``PreNorm`` → ``SpatialAttention`` → residual, then
    ``PreNorm`` → ``FeedForward`` → residual.

    The original AirFormer uses dartboard-based spatial partitioning
    (DS-MSA).  This adaptation performs standard cross-channel
    self-attention, which is applicable to any multivariate time series
    without requiring external geographic metadata.

    Inputs and outputs have shape ``[B, d_model, N, T]``.

    Args:
        d_model: Hidden dimension of the Transformer.
        n_heads: Number of attention heads.
        mlp_expansion: Expansion factor for the feed-forward network.
        dropout: Dropout probability. Default: 0.0
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_expansion: int = 2,
        dropout: float = 0.0,
    ):
        """Initialize DS_MSA block.

        Args:
            d_model: Model hidden dimension.
            n_heads: Number of attention heads.
            mlp_expansion: Feed-forward expansion factor.
            dropout: Dropout probability.
        """
        super().__init__()
        self.spatial_attn = SpatialAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(
            dim=d_model,
            hidden_dim=d_model * mlp_expansion,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the DS-MSA block.

        Args:
            x: Input tensor of shape ``[B, d_model, N, T]``.

        Returns:
            Output tensor of shape ``[B, d_model, N, T]``.
        """
        B, C, N, T = x.shape

        # --- Spatial attention sub-layer ---
        residual = x
        x_perm = x.permute(0, 2, 3, 1)          # [B, N, T, C]
        x_perm = self.norm1(x_perm)
        x_normed = x_perm.permute(0, 3, 1, 2)   # [B, C, N, T]
        x = residual + self.dropout(self.spatial_attn(x_normed))

        # --- Feed-forward sub-layer ---
        residual = x
        x_perm = x.permute(0, 2, 3, 1)          # [B, N, T, C]
        x_perm = self.norm2(x_perm)
        x_perm = self.ff(x_perm)                 # [B, N, T, C]
        x = residual + self.dropout(x_perm.permute(0, 3, 1, 2))

        return x


# ------------------------------------------------------------------
# Complete encoder block
# ------------------------------------------------------------------

class AirFormerBlock(nn.Module):
    """One full AirFormer encoder block.

    Each block applies:

    1. (Optional) **DS_MSA** — spatial attention across channels.
    2. **CT_MSA** — causal temporal attention.
    3. **BatchNorm2d** on the ``[B, d_model, N, T]`` feature maps.

    Args:
        d_model: Hidden dimension.
        n_heads: Number of attention heads.
        mlp_expansion: Feed-forward expansion factor.
        dropout: Dropout probability. Default: 0.0
        spatial_flag: Whether to include the spatial attention layer.
            Default: True
        window_size: Causal window size for temporal attention. Default: ``None``
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_expansion: int = 2,
        dropout: float = 0.0,
        spatial_flag: bool = True,
        window_size: Optional[int] = None,
    ):
        """Initialize AirFormerBlock.

        Args:
            d_model: Model hidden dimension.
            n_heads: Number of attention heads.
            mlp_expansion: Feed-forward expansion factor.
            dropout: Dropout probability.
            spatial_flag: Include spatial attention.
            window_size: Local causal window size for temporal attention.
        """
        super().__init__()
        self.spatial_flag = spatial_flag

        if spatial_flag:
            self.spatial_module = DS_MSA(
                d_model=d_model,
                n_heads=n_heads,
                mlp_expansion=mlp_expansion,
                dropout=dropout,
            )

        self.temporal_module = CT_MSA(
            d_model=d_model,
            n_heads=n_heads,
            mlp_expansion=mlp_expansion,
            dropout=dropout,
            window_size=window_size,
        )

        self.bn = nn.BatchNorm2d(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through one AirFormer block.

        Args:
            x: Input tensor of shape ``[B, d_model, N, T]``.

        Returns:
            Output tensor of shape ``[B, d_model, N, T]``.
        """
        if self.spatial_flag:
            x = self.spatial_module(x)
        x = self.temporal_module(x)
        x = self.bn(x)
        return x


# ------------------------------------------------------------------
# Stochastic latent variable model
# ------------------------------------------------------------------

class LatentLayer(nn.Module):
    """Single latent variable layer.

    Encodes the input into a Gaussian distribution (mean and log-variance)
    using ``Conv2d`` layers.  During training, samples from the distribution
    via the reparameterisation trick; during evaluation, returns the mean.

    Args:
        d_model: Input channel dimension.
        latent_dim: Latent variable dimension (same as ``d_model`` by
            default).
        logvar_clamp: If set, bound the log-variance to
            ``[-logvar_clamp, +logvar_clamp]`` (see ``AirFormerConfig``).
    """

    def __init__(
        self,
        d_model: int,
        latent_dim: Optional[int] = None,
        logvar_clamp: Optional[float] = None,
    ):
        """Initialize LatentLayer.

        Args:
            d_model: Input / output channel dimension.
            latent_dim: Latent dimension; defaults to ``d_model``.
            logvar_clamp: Optional bound for the log-variance.
        """
        super().__init__()
        latent_dim = latent_dim or d_model
        self.logvar_clamp = logvar_clamp

        self.encoder = nn.Sequential(
            nn.Conv2d(d_model, latent_dim, kernel_size=1),
            nn.GELU(),
        )
        self.mu_layer = nn.Conv2d(latent_dim, d_model, kernel_size=1)
        self.logvar_layer = nn.Conv2d(latent_dim, d_model, kernel_size=1)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode input to Gaussian parameters and sample.

        Args:
            x: Input tensor of shape ``[B, d_model, N, T]``.

        Returns:
            Tuple of ``(z, mu, logvar)`` each of shape
            ``[B, d_model, N, T]``.
        """
        h = self.encoder(x)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        if self.logvar_clamp is not None:
            logvar = logvar.clamp(-self.logvar_clamp, self.logvar_clamp)

        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu

        return z, mu, logvar


class StochasticModel(nn.Module):
    """Top-down stochastic latent variable model.

    Stacks multiple :class:`LatentLayer` instances.  Each layer produces
    a latent sample that is added to the deterministic hidden state from
    the corresponding encoder block.  The KL divergence between the
    inference distribution (conditioned on full encoder states) and the
    generative prior is accumulated for use as a regularisation loss.

    Args:
        d_model: Hidden dimension.
        num_layers: Number of latent layers (should match the number of
            encoder blocks). Default: 4
        logvar_clamp: Optional bound for the log-variance of every layer.
    """

    def __init__(
        self,
        d_model: int,
        num_layers: int = 4,
        logvar_clamp: Optional[float] = None,
    ):
        """Initialize StochasticModel.

        Args:
            d_model: Hidden dimension.
            num_layers: Number of stacked latent layers.
            logvar_clamp: Optional bound for the log-variance.
        """
        super().__init__()
        self.num_layers = num_layers

        # Generative (prior) layers
        self.gen_layers = nn.ModuleList(
            [LatentLayer(d_model, logvar_clamp=logvar_clamp) for _ in range(num_layers)]
        )
        # Inference (posterior) layers — used during training
        self.inf_layers = nn.ModuleList(
            [LatentLayer(d_model, logvar_clamp=logvar_clamp) for _ in range(num_layers)]
        )

    @staticmethod
    def _kl_divergence(
        mu_q: torch.Tensor,
        logvar_q: torch.Tensor,
        mu_p: torch.Tensor,
        logvar_p: torch.Tensor,
    ) -> torch.Tensor:
        """Compute KL(q || p) for diagonal Gaussians.

        Args:
            mu_q: Mean of the approximate posterior.
            logvar_q: Log-variance of the approximate posterior.
            mu_p: Mean of the prior.
            logvar_p: Log-variance of the prior.

        Returns:
            Scalar KL divergence averaged over all elements.
        """
        kl = 0.5 * (
            logvar_p - logvar_q
            + (logvar_q.exp() + (mu_q - mu_p).pow(2)) / logvar_p.exp()
            - 1.0
        )
        return kl.mean()

    def forward(
        self,
        det_states: list,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the stochastic model.

        During **training** both the generative (prior) and inference
        (posterior) paths are executed and the KL divergence is
        accumulated.  During **evaluation** only the generative path
        is used.

        Args:
            det_states: List of deterministic encoder hidden states, one
                per encoder block.  Each element has shape
                ``[B, d_model, N, T]``.  The list is traversed in
                **reverse** order (top → bottom) following the top-down
                generative structure.

        Returns:
            Tuple of ``(z, kl_loss)`` where ``z`` has shape
            ``[B, d_model, N, T]`` and ``kl_loss`` is a scalar tensor.
        """
        kl_loss = torch.tensor(0.0, device=det_states[0].device)
        z = torch.zeros_like(det_states[-1])

        for i in range(self.num_layers):
            # Top-down: use the topmost block first
            idx = -(i + 1)
            det_i = det_states[idx]

            # Generative (prior) distribution
            gen_input = det_i + z
            z_gen, mu_gen, logvar_gen = self.gen_layers[i](gen_input)

            if self.training:
                # Inference (posterior) distribution
                z_inf, mu_inf, logvar_inf = self.inf_layers[i](det_i)
                kl_loss = kl_loss + self._kl_divergence(
                    mu_inf, logvar_inf, mu_gen, logvar_gen
                )
                z = z_inf
            else:
                z = z_gen

        return z, kl_loss
