"""Embedding modules for Spacetimeformer."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


# ────────────────────────── Helper Functions ──────────────────────────


def flatten_spatiotemporal(inp: torch.Tensor) -> torch.Tensor:
    """Flatten (batch, length, dy) → (batch, dy*length, 1) for spatiotemporal mode."""
    return rearrange(inp, "batch len dy -> batch (dy len) 1")


def fold_for_pred(inp: torch.Tensor, dy: int) -> torch.Tensor:
    """Reverse spatiotemporal flattening: (batch, dy*len, 1) → (batch, len, dy)."""
    out = rearrange(inp, "batch (dy len) dim -> dim batch len dy", dy=dy)
    return out.squeeze(0)


# ────────────────────────── Time2Vec ─────────────────────────────────


class Time2Vec(nn.Module):
    """Time2Vec learnable time embedding (Kazemi et al., 2019)."""

    def __init__(self, input_dim: int, embed_dim: int):
        """Create the linear and periodic projections.

        Args:
            input_dim: Number of time covariates.
            embed_dim: Output width (one linear + ``embed_dim - 1`` periodic components).
        """
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        self.periodic = nn.Linear(input_dim, embed_dim - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Time2Vec embedding: one linear component and ``embed_dim - 1`` sinusoids.

        Args:
            x: Time covariates ``(B, L, input_dim)``.

        Returns:
            Tensor ``(B, L, embed_dim)``.
        """
        # x: (B, L, input_dim)
        lin_part = self.linear(x)                      # (B, L, 1)
        per_part = torch.sin(self.periodic(x))         # (B, L, embed_dim-1)
        return torch.cat([lin_part, per_part], dim=-1)  # (B, L, embed_dim)


# ─────────────────────── ConvBlock (downsampling) ────────────────────


class ConvBlock(nn.Module):
    """1-D convolution + batch norm + activation + max-pool for downsampling."""

    def __init__(self, split_length_into: int, d_model: int):
        """Create the circular convolution, batch norm, GELU and max-pool (stride 2).

        Args:
            split_length_into: Number of independent sub-sequences (variables) in the token axis.
            d_model: Model width.
        """
        super().__init__()
        self.split_length = split_length_into
        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=3, stride=1, padding=1,
            padding_mode="circular",
        )
        self.norm = nn.BatchNorm1d(d_model)
        self.activation = nn.GELU()
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convolve and halve the length of each sub-sequence independently.

        Args:
            x: Tokens ``(B, split_length_into * L, d_model)``.

        Returns:
            Tensor ``(B, split_length_into * ceil(L / 2), d_model)``.
        """
        # x: (batch, seq, d_model)  —  seq may be (split_length * sub_len)
        x = rearrange(
            x, "batch (sl len) d -> (batch sl) d len",
            sl=self.split_length,
        )
        x = self.pool(self.activation(self.norm(self.conv(x))))
        x = rearrange(
            x, "(batch sl) d len -> batch (sl len) d",
            sl=self.split_length,
        )
        return x


# ─────────────────────── Normalization wrapper ───────────────────────


class Normalization(nn.Module):
    """Flexible normalization: 'layer', 'batch', or 'none'."""

    def __init__(self, method: str, d_model: int):
        """Create the normalisation.

        Args:
            method: ``"layer"``, ``"batch"`` or anything else for identity.
            d_model: Model width.
        """
        super().__init__()
        self.method = method
        if method == "layer":
            self.norm = nn.LayerNorm(d_model)
        elif method == "batch":
            self.norm = nn.BatchNorm1d(d_model)
        else:
            self.norm = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise the last dimension (batch norm runs over the channel axis).

        Args:
            x: Input ``(B, L, d_model)``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        if self.method == "batch":
            return self.norm(x.transpose(-1, 1)).transpose(-1, 1)
        return self.norm(x)


# ──────────────────── Spatiotemporal Embedding ───────────────────────


class SpacetimeformerEmbedding(nn.Module):
    """
    Spacetimeformer embedding that maps multivariate time series into a
    sequence of tokens.

    In *spatio-temporal* mode each variable at each timestep becomes a
    separate token, producing a sequence of length (L * N_vars).  
    In *temporal* mode the standard (L) sequence is used with all variables
    as the feature dimension.
    """

    def __init__(
        self,
        d_y: int,
        d_x: int,
        d_model: int,
        time_emb_dim: int = 6,
        method: str = "spatio-temporal",
        downsample_convs: int = 0,
        start_token_len: int = 0,
        is_encoder: bool = True,
        position_emb: str = "abs",
        max_seq_len: int = 512,
        use_val: bool = True,
        use_time: bool = True,
        use_space: bool = True,
        use_given: bool = True,
    ):
        """Create the value, time, position, "given" and variable embeddings.

        Args:
            d_y: Number of variables.
            d_x: Number of time covariates.
            d_model: Model width.
            time_emb_dim: Time2Vec width per time covariate.
            method: ``"spatio-temporal"`` (one token per variable and step) or ``"temporal"``.
            downsample_convs: Number of :class:`ConvBlock` downsampling layers (encoder only).
            start_token_len: Steps of known context at the start of the decoder input.
            is_encoder: Embed the encoder (applies the downsampling convolutions).
            position_emb: ``"t2v"`` for Time2Vec positions, anything else for a learned table.
            max_seq_len: Longest sequence for the position table.
            use_val: Embed the values (zeros otherwise).
            use_time: Embed the time covariates (zeros otherwise).
            use_space: Embed the variable index (zeros otherwise).
            use_given: Embed whether each value is given or to be predicted.
        """
        super().__init__()
        self.method = method
        self.d_y = d_y
        self.d_model = d_model
        self.is_encoder = is_encoder
        self.start_token_len = start_token_len
        self.use_val = use_val
        self.use_time = use_time
        self.use_space = use_space
        self.use_given = use_given

        # Time embedding: Time2Vec applied to each time covariate
        time_dim = time_emb_dim * d_x
        self.time_emb = Time2Vec(d_x, embed_dim=time_dim)

        # Position embedding
        self.position_emb = position_emb
        self.max_seq_len = max_seq_len
        if position_emb == "t2v":
            self.local_emb = Time2Vec(1, embed_dim=d_model + 1)
        else:  # "abs"
            self.local_emb = nn.Embedding(
                num_embeddings=max_seq_len, embedding_dim=d_model,
            )

        # Value-time projection: concat(time_emb, y_val) → d_model
        y_inp_dim = d_y if method == "temporal" else 1
        self.val_time_proj = nn.Linear(y_inp_dim + time_dim, d_model)

        # Space (variable) embedding — only for spatio-temporal
        if method == "spatio-temporal":
            self.space_emb = nn.Embedding(
                num_embeddings=d_y, embedding_dim=d_model,
            )
            split_length_into = d_y
        else:
            split_length_into = 1

        # Given embedding: marks known vs. unknown tokens
        self.given_emb = nn.Embedding(num_embeddings=2, embedding_dim=d_model)

        # Optional initial downsampling convolutions
        self.downsize_convs = nn.ModuleList(
            [ConvBlock(split_length_into, d_model) for _ in range(downsample_convs)]
        )

    def forward(
        self, y: torch.Tensor, x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Args:
            y: values tensor (B, L, d_y)
            x: time features tensor (B, L, d_x)
        Returns:
            val_time_emb: (B, seq_out, d_model)
            space_emb:    (B, seq_out, d_model)
            var_idxs:     (B, seq_out) or None
        """
        if self.method == "spatio-temporal":
            return self._spatio_temporal_embed(y, x)
        else:
            return self._temporal_embed(y, x)

    # ─────────────── Temporal embedding (standard) ───────────────────

    def _temporal_embed(
        self, y: torch.Tensor, x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Embed in temporal mode: one token per step with all variables as features.

        Args:
            y: Values ``(B, L, d_y)`` (NaNs are zeroed).
            x: Time covariates ``(B, L, d_x)``.

        Returns:
            ``(embedding, zeros_like(embedding), None)``.
        """
        bs, length, d_y = y.shape

        y = torch.nan_to_num(y)
        x = torch.nan_to_num(x)

        if not self.use_time:
            x = torch.zeros_like(x)
        if not self.use_val:
            y = torch.zeros_like(y)

        # Position embedding
        local_pos = torch.arange(length, device=x.device)
        if self.position_emb == "t2v":
            local_emb = self.local_emb(
                local_pos.view(1, -1, 1).expand(bs, -1, -1).float()
            )[:, :, 1:]  # drop first (unbounded) component
        else:
            local_emb = self.local_emb(
                local_pos.long().unsqueeze(0).expand(bs, -1)
            )

        # Time embedding
        time_emb = self.time_emb(x)

        # Value-time embedding
        val_time_inp = torch.cat([time_emb, y], dim=-1)
        val_time_emb = self.val_time_proj(val_time_inp)

        # Given embedding
        given = torch.ones(bs, length, dtype=torch.long, device=x.device)
        if not self.is_encoder and self.use_given:
            given[:, self.start_token_len:] = 0
        given_emb = self.given_emb(given)

        emb = local_emb + val_time_emb + given_emb

        # Optional downsampling
        if self.is_encoder:
            for conv in self.downsize_convs:
                emb = conv(emb)

        # Space embedding not used for temporal mode
        space_emb = torch.zeros_like(emb)
        return emb, space_emb, None

    # ─────────────── Spatio-temporal embedding ───────────────────────

    def _spatio_temporal_embed(
        self, y: torch.Tensor, x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed in spatio-temporal mode: one token per variable and step.

        Args:
            y: Values ``(B, L, d_y)``.
            x: Time covariates ``(B, L, d_x)``.

        Returns:
            ``(value_time_embedding, space_embedding, variable_index)``; the embeddings
            are ``(B, d_y * L', d_model)`` with ``L'`` the length after downsampling.
        """
        batch, length, dy = y.shape

        # Position embedding — repeated for each variable
        local_pos = repeat(
            torch.arange(length, device=x.device),
            f"length -> {batch} ({dy} length)",
        )
        if self.position_emb == "t2v":
            local_emb = self.local_emb(
                local_pos.float().unsqueeze(-1)
            )[:, :, 1:]
        else:
            local_emb = self.local_emb(local_pos.long())

        # Time embedding — repeated for each variable
        if not self.use_time:
            x = torch.zeros_like(x)
        x = torch.nan_to_num(x)
        x = repeat(x, f"batch len x_dim -> batch ({dy} len) x_dim")
        time_emb = self.time_emb(x)

        # Handle NaNs in y but track for Given embedding
        true_null = torch.isnan(y)
        y = torch.nan_to_num(y)
        if not self.use_val:
            y = torch.zeros_like(y)

        # Keep pre-flatten copy for the Given embedding
        y_original = y.clone()
        y_original = flatten_spatiotemporal(y_original)
        y = flatten_spatiotemporal(y)

        # Concat time_emb + flattened y → project
        val_time_inp = torch.cat([time_emb, y], dim=-1)
        val_time_emb = self.val_time_proj(val_time_inp)

        # Given embedding
        if self.use_given:
            given = torch.ones(batch, length, dy, dtype=torch.long, device=x.device)
            if not self.is_encoder:
                given[:, self.start_token_len:, :] = 0
            # NaN → not given
            given = given * (~true_null).long()
            given = rearrange(given, "batch len dy -> batch (dy len)")
            given_emb = self.given_emb(given)
        else:
            given_emb = 0.0

        val_time_emb = local_emb + val_time_emb + given_emb

        # Downsampling
        if self.is_encoder:
            for conv in self.downsize_convs:
                val_time_emb = conv(val_time_emb)

        # Space (variable) embedding
        var_idx = repeat(
            torch.arange(dy, dtype=torch.long, device=x.device),
            f"dy -> {batch} (dy {length})",
        )
        var_idx_true = var_idx.clone()
        if not self.use_space:
            var_idx = torch.zeros_like(var_idx)
        space_emb = self.space_emb(var_idx)

        return val_time_emb, space_emb, var_idx_true
