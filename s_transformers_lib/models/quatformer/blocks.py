"""Encoder / Decoder blocks and TrendNorm for Quatformer."""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ #
#  Decomposition helpers
# ------------------------------------------------------------------ #

class MovingAvg(nn.Module):
    """Moving average block to highlight the trend of time series."""

    def __init__(self, kernel_size: int, stride: int = 1) -> None:
        """Create the average pooling.

        Args:
            kernel_size: Window of the moving average.
            stride: Pooling stride.
        """
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(
            kernel_size=kernel_size, stride=stride, padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Moving average along time, with both ends replicate-padded.

        Args:
            x: Input ``(B, L, C)``.

        Returns:
            Tensor ``(B, L, C)`` for stride 1.
        """
        # Replicate-pad both ends
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x


class SeriesDecomp(nn.Module):
    """Series decomposition into trend and residual."""

    def __init__(self, kernel_size: int) -> None:
        """Create the moving average that extracts the trend.

        Args:
            kernel_size: Window of the moving average.
        """
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x: torch.Tensor):
        """Split ``x`` into residual (seasonal) and trend parts.

        Args:
            x: Input ``(B, L, C)``.

        Returns:
            ``(residual, trend)``, both ``(B, L, C)``.
        """
        moving_mean = self.moving_avg(x)
        residual = x - moving_mean
        return residual, moving_mean


class TrendNorm(nn.Module):
    """TrendNorm: detrend → scale → re-trend normalization."""

    def __init__(
        self,
        dimension: int,
        seq_len: int,
        order: int = 1,
        kernel_size: int = 25,
        eps: float = 1e-5,
        affine: bool = True,
    ) -> None:
        """Create the scale and the polynomial-trend coefficients.

        Args:
            dimension: Feature width.
            seq_len: Longest sequence (positions of the polynomial trend).
            order: Order of the polynomial trend added back.
            kernel_size: Window of the moving average used to detrend.
            eps: Added to the standard deviation for stability.
            affine: Learn the scale and the trend.
        """
        super().__init__()
        self.eps = eps
        self.order = order
        self.affine = affine

        if affine:
            self.gamma = nn.Parameter(torch.ones(dimension))
            self.register_buffer(
                "position", torch.arange(0.0, seq_len, 1.0) / seq_len,
            )
            self.betas = nn.ParameterList(
                [nn.Parameter(torch.zeros(dimension)) for _ in range(order + 1)]
            )
        self.detrend = SeriesDecomp(kernel_size)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        """Detrend, normalise by the standard deviation and add a learned polynomial trend.

        Args:
            tensor: Input ``(B, L, E)``.

        Returns:
            Tensor ``(B, L, E)``.
        """
        B, L, E = tensor.shape
        tensor, _ = self.detrend(tensor)
        std = tensor.std(1, unbiased=False, keepdim=True)

        if self.affine:
            trend = torch.einsum("l,e->le", self.position[:L] ** 0, self.betas[0])
            for i in range(1, self.order + 1):
                trend = trend + torch.einsum(
                    "l,e->le", self.position[:L] ** i, self.betas[i]
                )
            trend = trend.unsqueeze(0).expand(B, -1, -1)
            return self.gamma * tensor / (std + self.eps) + trend
        return tensor / (std + self.eps)


# ------------------------------------------------------------------ #
#  Encoder
# ------------------------------------------------------------------ #

class QuatEncoderLayer(nn.Module):
    """Quatformer encoder layer: LRA attention + FFN + TrendNorm."""

    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        seq_len: int,
        d_ff: int | None = None,
        moving_avg: int = 25,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        """Create the feed-forward and trend-normalisation layers around the attention.

        Args:
            attention: Quaternion attention layer.
            d_model: Model width.
            seq_len: Input length.
            d_ff: Feed-forward width (default ``4 * d_model``).
            moving_avg: Moving-average window of the trend normalisation.
            dropout: Dropout probability.
            activation: ``"relu"`` or anything else for GELU.
        """
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1, bias=False)
        self.norm1 = TrendNorm(d_model, seq_len, kernel_size=moving_avg)
        self.norm2 = TrendNorm(d_model, seq_len, kernel_size=moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None, is_training=False):
        """Attention and feed-forward, each with residual and trend normalisation.

        Args:
            x: Input ``(B, L, d_model)``.
            attn_mask: Optional attention mask.
            is_training: Passed to the attention.

        Returns:
            ``(output, attention, omegas_penalty, thetas_penalty)``; the penalties regularise
            the smoothness of the learned frequencies and the size of the phases.
        """
        new_x, attn, omegas_penalty, thetas_penalty = self.attention(
            x, x, x, attn_mask=attn_mask, is_training=is_training,
        )
        x = x + self.dropout(new_x)
        x = self.norm1(x)
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        res = self.norm2(x + y)
        return res, attn, omegas_penalty, thetas_penalty


class QuatEncoder(nn.Module):
    """Stack of QuatEncoderLayers."""

    def __init__(self, attn_layers, norm_layer=None) -> None:
        """Store the layers and the optional final norm.

        Args:
            attn_layers: Encoder layers.
            norm_layer: Applied after the last layer, if given.
        """
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None, is_training=False):
        """Run every encoder layer, then the norm.

        Args:
            x: Input ``(B, L, d_model)``.
            attn_mask: Optional attention mask.
            is_training: Passed to the layers.

        Returns:
            ``(x, attentions, omegas_penalties, thetas_penalties)``, one list entry per layer.
        """
        attns = []
        omegas_penalties = []
        thetas_penalties = []
        for attn_layer in self.attn_layers:
            x, attn, omegas_penalty, thetas_penalty = attn_layer(
                x, attn_mask=attn_mask, is_training=is_training,
            )
            attns.append(attn)
            omegas_penalties.append(omegas_penalty)
            thetas_penalties.append(thetas_penalty)
        if self.norm is not None:
            x = self.norm(x)
        return x, attns, omegas_penalties, thetas_penalties


# ------------------------------------------------------------------ #
#  Decoder
# ------------------------------------------------------------------ #

class QuatDecoderLayer(nn.Module):
    """Quatformer decoder layer: self-attn + cross-attn + FFN + TrendNorm."""

    def __init__(
        self,
        self_attention: nn.Module,
        cross_attention: nn.Module,
        d_model: int,
        c_out: int,
        seq_len: int,
        d_ff: int | None = None,
        moving_avg: int = 25,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        """Create the feed-forward and trend-normalisation layers around the two attentions.

        Args:
            self_attention: Decoder self-attention.
            cross_attention: Attention over the encoder output.
            d_model: Model width.
            c_out: Number of output channels.
            seq_len: Decoder length.
            d_ff: Feed-forward width (default ``4 * d_model``).
            moving_avg: Moving-average window of the trend normalisation.
            dropout: Dropout probability.
            activation: ``"relu"`` or anything else for GELU.
        """
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1, bias=False)
        self.norm1 = TrendNorm(d_model, seq_len, kernel_size=moving_avg)
        self.norm2 = TrendNorm(d_model, seq_len, kernel_size=moving_avg)
        self.norm3 = TrendNorm(d_model, seq_len, kernel_size=moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None, is_training=False):
        """Self-attention, cross-attention and feed-forward, each with residual and trend normalisation.

        Args:
            x: Decoder input ``(B, L, d_model)``.
            cross: Encoder output ``(B, S, d_model)``.
            x_mask: Self-attention mask.
            cross_mask: Cross-attention mask.
            is_training: Passed to the cross-attention.

        Returns:
            ``(x, omegas_penalty, thetas_penalty)``, summed over both attentions.
        """
        new_x_1, _, omegas_pen_1, thetas_pen_1 = self.self_attention(
            x, x, x, attn_mask=x_mask,
        )
        x = x + self.dropout(new_x_1)
        x = self.norm1(x)

        new_x_2, _, omegas_pen_2, thetas_pen_2 = self.cross_attention(
            x, cross, cross, attn_mask=cross_mask, is_training=is_training,
        )
        x = self.norm2(x + self.dropout(new_x_2))

        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        x = self.norm3(x + y)

        return x, omegas_pen_1 + omegas_pen_2, thetas_pen_1 + thetas_pen_2


class QuatDecoder(nn.Module):
    """Stack of QuatDecoderLayers with optional final projection."""

    def __init__(self, layers, norm_layer=None, projection=None) -> None:
        """Store the layers and the optional final norm and projection.

        Args:
            layers: Decoder layers.
            norm_layer: Applied after the last layer, if given.
            projection: Applied after the norm, if given.
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross, x_mask=None, cross_mask=None, is_training=False):
        """Run every decoder layer, then the norm and the projection.

        Args:
            x: Decoder input ``(B, L, d_model)``.
            cross: Encoder output ``(B, S, d_model)``.
            x_mask: Self-attention mask.
            cross_mask: Cross-attention mask.
            is_training: Passed to the layers.

        Returns:
            ``(x, omegas_penalties, thetas_penalties)``, one list entry per layer.
        """
        omegas_penalties = []
        thetas_penalties = []
        for layer in self.layers:
            x, omegas_penalty, thetas_penalty = layer(
                x, cross, x_mask=x_mask, cross_mask=cross_mask,
                is_training=is_training,
            )
            omegas_penalties.append(omegas_penalty)
            thetas_penalties.append(thetas_penalty)

        if self.norm is not None:
            x = self.norm(x)
        if self.projection is not None:
            x = self.projection(x)
        return x, omegas_penalties, thetas_penalties
