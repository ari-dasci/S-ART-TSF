"""Quaternion rotation attention for Quatformer."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...utils.masking import TriangularCausalMask


# ------------------------------------------------------------------ #
#  Core quaternion attention
# ------------------------------------------------------------------ #

class QuaternionAttention(nn.Module):
    """Multi-head attention with quaternion-based rotation of Q/K.

    Q and K are split into four components (quaternion parts), then
    rotated by learned angular parameters (omega, theta) before the
    dot-product.
    """

    def __init__(
        self,
        query_size: int,
        key_size: int,
        mask_flag: bool = False,
        scale: float | None = None,
        attention_dropout: float = 0.1,
        output_attention: bool = False,
    ) -> None:
        """Store the settings and the normalised query/key positions.

        Args:
            query_size: Query length.
            key_size: Key length.
            mask_flag: Apply a causal mask.
            scale: Score scale (default ``1 / sqrt(d)``).
            attention_dropout: Dropout on the attention weights.
            output_attention: Also return the attention weights.
        """
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        self.query_size = query_size
        self.key_size = key_size

        query_pos = (torch.arange(0.0, query_size, 1.0) / query_size).view(-1, 1, 1)
        key_pos = (torch.arange(0.0, key_size, 1.0) / key_size).view(-1, 1, 1)
        self.register_buffer("query_pos", query_pos)
        self.register_buffer("key_pos", key_pos)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        query_omegas: torch.Tensor,
        query_thetas: torch.Tensor,
        key_omegas: torch.Tensor,
        key_thetas: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ):
        """
        Args:
            queries: (B, L, H, E)
            keys:    (B, S, H, E)
            values:  (B, S, H, D)
            query_omegas: (B, L, H, M)
            query_thetas: (B, L, H, M)
            key_omegas:   (B, S, H, M)
            key_thetas:   (B, S, H, M)
        """
        B, L, H, E = queries.shape
        _, S, _, _ = keys.shape
        _, _, _, M = query_omegas.shape

        # Rotation angles
        Q_angles = query_omegas * self.query_pos[:L] + query_thetas  # (B, L, H, M)
        K_angles = key_omegas * self.key_pos[:S] + key_thetas        # (B, S, H, M)

        Q_cos, Q_sin = Q_angles.cos(), Q_angles.sin()
        K_cos, K_sin = K_angles.cos(), K_angles.sin()

        # Split into quaternion components
        Qq = torch.chunk(queries, 4, dim=-1)  # 4 x (B, L, H, E//4)
        Kq = torch.chunk(keys, 4, dim=-1)     # 4 x (B, S, H, E//4)

        # Quaternion rotation of Q
        Q_rotation = torch.cat([
            torch.einsum("blhe,blhm->blhme", Qq[0], Q_cos) - torch.einsum("blhe,blhm->blhme", Qq[1], Q_sin),
            torch.einsum("blhe,blhm->blhme", Qq[1], Q_cos) + torch.einsum("blhe,blhm->blhme", Qq[0], Q_sin),
            torch.einsum("blhe,blhm->blhme", Qq[2], Q_cos) + torch.einsum("blhe,blhm->blhme", Qq[3], Q_sin),
            torch.einsum("blhe,blhm->blhme", Qq[3], Q_cos) - torch.einsum("blhe,blhm->blhme", Qq[2], Q_sin),
        ], dim=-1)  # (B, L, H, M, E)

        # Quaternion rotation of K
        K_rotation = torch.cat([
            torch.einsum("bshe,bshm->bshme", Kq[0], K_cos) - torch.einsum("bshe,bshm->bshme", Kq[2], K_sin),
            torch.einsum("bshe,bshm->bshme", Kq[1], K_cos) - torch.einsum("bshe,bshm->bshme", Kq[3], K_sin),
            torch.einsum("bshe,bshm->bshme", Kq[2], K_cos) + torch.einsum("bshe,bshm->bshme", Kq[0], K_sin),
            torch.einsum("bshe,bshm->bshme", Kq[3], K_cos) + torch.einsum("bshe,bshm->bshme", Kq[1], K_sin),
        ], dim=-1)  # (B, S, H, M, E)

        scale = self.scale or 1.0 / math.sqrt(E)
        scores = torch.einsum("blhme,bshme->bhls", Q_rotation, K_rotation) / M

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A
        return V.contiguous(), None


# ------------------------------------------------------------------ #
#  Wrapper layer with omega/theta projections
# ------------------------------------------------------------------ #

class LearningToRotateAttentionLayer(nn.Module):
    """Projects input into Q/K/V and omega/theta rotation parameters,
    then applies :class:`QuaternionAttention`."""

    def __init__(
        self,
        attention: nn.Module,
        query_size: int,
        key_size: int,
        d_model: int,
        n_heads: int,
        period_type: str = "variant",
        n_periods: int = 2,
        d_keys: int | None = None,
        d_values: int | None = None,
    ) -> None:
        """Create the Q/K/V projections and the networks that predict rotation frequencies and phases.

        Args:
            attention: Inner :class:`QuaternionAttention`.
            query_size: Query length.
            key_size: Key length.
            d_model: Model width.
            n_heads: Number of heads.
            period_type: ``"variant"`` for frequencies that vary along the sequence; otherwise
                one set per sequence, predicted from the time-averaged input.
            n_periods: Number of periods (frequencies) per head.
            d_keys: Width per head of queries and keys (default ``d_model // n_heads``).
            d_values: Width per head of values (default ``d_model // n_heads``).
        """
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)

        # D matrices for omega smoothness penalty
        self.register_buffer("query_D_matrix", self._gen_D_matrix(query_size))
        self.register_buffer("key_D_matrix", self._gen_D_matrix(key_size))

        kernel_size = 1
        padding = kernel_size // 2
        if period_type == "variant":
            self.query_omega_projection = nn.Conv1d(
                d_model, n_periods * n_heads,
                kernel_size=kernel_size, padding=padding, padding_mode="zeros",
            )
            self.key_omega_projection = nn.Conv1d(
                d_model, n_periods * n_heads,
                kernel_size=kernel_size, padding=padding, padding_mode="zeros",
            )
        else:
            self.query_omega_projection = nn.Linear(d_model, n_periods * n_heads)
            self.key_omega_projection = nn.Linear(d_model, n_periods * n_heads)

        self.query_theta_projection = nn.Conv1d(
            d_model, n_periods * n_heads,
            kernel_size=kernel_size, padding=padding, padding_mode="zeros",
        )
        self.key_theta_projection = nn.Conv1d(
            d_model, n_periods * n_heads,
            kernel_size=kernel_size, padding=padding, padding_mode="zeros",
        )

        self.out_projection = nn.Linear(d_values * n_heads, d_model)

        self.n_heads = n_heads
        self.period_type = period_type
        self.n_periods = n_periods

    # ----------------------------------------------------------- #

    def forward(self, queries, keys, values, attn_mask=None, is_training=False):
        """Project the inputs, predict frequencies and phases, and apply quaternion attention.

        Args:
            queries: ``(B, L, d_model)``.
            keys: ``(B, S, d_model)``.
            values: ``(B, S, d_model)``.
            attn_mask: Optional attention mask.
            is_training: Unused here (kept for a uniform signature).

        Returns:
            ``(output, attention, omegas_penalty, thetas_penalty)``; the penalties regularise
            the smoothness of the learned frequencies and the size of the phases. Output ``(B, L, d_model)``.
        """
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        # Omega (frequency) projections
        if self.period_type == "variant":
            query_omegas = F.relu(
                self.query_omega_projection(queries.transpose(1, 2))
            ).transpose(1, 2).view(B, L, H, -1)
            key_omegas = F.relu(
                self.key_omega_projection(keys.transpose(1, 2))
            ).transpose(1, 2).view(B, S, H, -1)
        else:
            query_omegas = F.relu(
                self.query_omega_projection(queries.mean(dim=1))
            ).view(B, 1, H, -1).expand(-1, L, -1, -1)
            key_omegas = F.relu(
                self.key_omega_projection(keys.mean(dim=1))
            ).view(B, 1, H, -1).expand(-1, S, -1, -1)

        # Theta (phase) projections
        query_thetas = (
            torch.tanh(self.query_theta_projection(queries.transpose(1, 2)).transpose(1, 2))
            * math.pi
        ).view(B, L, H, -1)
        key_thetas = (
            torch.tanh(self.key_theta_projection(keys.transpose(1, 2)).transpose(1, 2))
            * math.pi
        ).view(B, S, H, -1)

        # Q / K / V projections
        queries_proj = self.query_projection(queries).view(B, L, H, -1)
        keys_proj = self.key_projection(keys).view(B, S, H, -1)
        values_proj = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(
            queries_proj, keys_proj, values_proj,
            query_omegas, query_thetas,
            key_omegas, key_thetas,
            attn_mask,
        )
        out = self.out_projection(out.view(B, L, -1))

        # Smoothness penalties
        query_omegas_diff = torch.einsum("ji,bihm->bjhm", self.query_D_matrix, query_omegas)
        key_omegas_diff = torch.einsum("ji,bihm->bjhm", self.key_D_matrix, key_omegas)

        omegas_penalty = torch.sum(query_omegas_diff ** 2) + torch.sum(key_omegas_diff ** 2)
        thetas_penalty = torch.sum(query_thetas ** 2) + torch.sum(key_thetas ** 2)

        return out, attn, omegas_penalty, thetas_penalty

    # ----------------------------------------------------------- #

    @staticmethod
    def _gen_D_matrix(length: int) -> torch.Tensor:
        """First-order difference matrix for a sequence of given length."""
        D = torch.zeros(length - 1, length)
        D[:, 1:] = torch.eye(length - 1)
        D[:, :-1] -= torch.eye(length - 1)
        return D


# ------------------------------------------------------------------ #
#  Decoupling variant (linear complexity via inducing points)
# ------------------------------------------------------------------ #

class DecouplingLearningToRotateAttentionLayer(nn.Module):
    """Two-stage attention via learnable inducing points for O(L)
    complexity, as described in the Quatformer paper."""

    def __init__(
        self,
        query_size: int,
        key_size: int,
        d_model: int,
        n_heads: int,
        period_type: str = "variant",
        n_periods: int = 2,
        d_keys: int | None = None,
        d_values: int | None = None,
        mask_flag: bool = False,
        scale: float | None = None,
        attention_dropout: float = 0.1,
        output_attention: bool = False,
        inducing_size: int = 96,
    ) -> None:
        """Create the two attention stages that pass through learned inducing points.

        Attention from the queries to the keys is decoupled into keys -> inducing
        points -> queries, so its cost is linear in the sequence length.

        Args:
            query_size: Query length.
            key_size: Key length.
            d_model: Model width.
            n_heads: Number of heads.
            period_type: ``"variant"`` for frequencies that vary along the sequence.
            n_periods: Number of periods per head.
            d_keys: Width per head of queries and keys.
            d_values: Width per head of values.
            mask_flag: Apply a causal mask.
            scale: Score scale.
            attention_dropout: Dropout on the attention weights.
            output_attention: Also return the attention weights.
            inducing_size: Number of inducing points.
        """
        super().__init__()
        self.inducing_size = inducing_size

        # Learnable inducing points
        self.register_buffer(
            "I", self._init_tensor(torch.zeros(1, inducing_size, d_model))
        )

        attn_1 = QuaternionAttention(
            inducing_size, key_size, mask_flag, scale,
            attention_dropout, output_attention,
        )
        attn_2 = QuaternionAttention(
            query_size, inducing_size, mask_flag, scale,
            attention_dropout, output_attention,
        )

        from .blocks import TrendNorm
        self.norm = TrendNorm(d_model, inducing_size, kernel_size=25)

        self.attn_layer_1 = LearningToRotateAttentionLayer(
            attn_1, inducing_size, key_size, d_model, n_heads,
            period_type=period_type, n_periods=n_periods,
        )
        self.attn_layer_2 = LearningToRotateAttentionLayer(
            attn_2, query_size, inducing_size, d_model, n_heads,
            period_type=period_type, n_periods=n_periods,
        )

    def forward(self, queries, keys, values, attn_mask=None, is_training=False):
        """Attend keys -> inducing points -> queries.

        In training mode the inducing points are updated as a slow moving average
        (rate 1e-4) of their batch mean.

        Args:
            queries: ``(B, L, d_model)``.
            keys: ``(B, S, d_model)``.
            values: ``(B, S, d_model)``.
            attn_mask: Unused (kept for a uniform signature).
            is_training: Update the inducing points.

        Returns:
            ``(output, None, omegas_penalty, thetas_penalty)`` with output ``(B, L, d_model)``.
        """
        inducings = self.I.expand(queries.size(0), -1, -1)

        inducings, _, omegas_penalty_1, thetas_penalty_1 = self.attn_layer_1(
            inducings, keys, values,
        )
        inducings = self.norm(inducings)

        if is_training:
            I_new = inducings.detach().mean(0, keepdim=True)
            self.I = (1 - 1e-4) * self.I + 1e-4 * I_new

        out, _, omegas_penalty_2, thetas_penalty_2 = self.attn_layer_2(
            queries, inducings, inducings,
        )

        omegas_penalty = omegas_penalty_1 + omegas_penalty_2
        thetas_penalty = thetas_penalty_1 + thetas_penalty_2
        return out, None, omegas_penalty, thetas_penalty

    @staticmethod
    def _init_tensor(tensor: torch.Tensor) -> torch.Tensor:
        """Fill ``tensor`` uniformly in ``[-1/sqrt(dim), 1/sqrt(dim)]`` and return it."""
        dim = tensor.shape[-1]
        std = 1.0 / math.sqrt(dim)
        tensor.uniform_(-std, std)
        return tensor
