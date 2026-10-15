"""LLaMA-style backbone matching the official Lag-Llama safetensors checkpoint.

Key names are chosen to match exactly the official HuggingFace state-dict so
that ``model.load_state_dict(sf.load_file(...))`` works without remapping:

    model.embed_inputs          Linear(input_dim, d_model, bias=True)
    model.layers.X.input_layernorm          RMSNorm(d_model)
    model.layers.X.self_attn.{q,k,v}_proj  Linear(d_model, d_model, bias=False)
    model.layers.X.self_attn.o_proj         Linear(d_model, d_model, bias=False)
    model.layers.X.post_attention_layernorm RMSNorm(d_model)
    model.layers.X.mlp.gate_proj            Linear(d_model, d_ff, bias=False)
    model.layers.X.mlp.up_proj              Linear(d_model, d_ff, bias=False)
    model.layers.X.mlp.down_proj            Linear(d_ff, d_model, bias=False)
    model.norm                              RMSNorm(d_model)
    parameter_projection.proj.X             Linear(d_model, 1, bias=True)  (×3)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Sub-modules
# ---------------------------------------------------------------------------

class _RMSNorm(nn.Module):
    """Root-mean-square normalisation (no bias, weight-only)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Create the learnable scale.

        Args:
            dim: Size of the normalised (last) dimension.
            eps: Added to the mean square for stability.
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise ``x`` by its root mean square over the last dimension and scale it.

        Args:
            x: Input ``(..., dim)``.

        Returns:
            Tensor of the same shape.
        """
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def _apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings (RoPE) to (B, H, T, head_dim) tensors."""
    _, _, t, d = q.shape
    if d % 2 != 0:
        return q, k  # skip if head_dim is odd (safety guard)

    pos = torch.arange(t, device=q.device, dtype=q.dtype)
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=q.device, dtype=q.dtype) / d))
    freqs = torch.outer(pos, inv_freq)  # (T, d//2)
    cos = freqs.cos()[None, None]       # (1, 1, T, d//2)
    sin = freqs.sin()[None, None]

    # Interleaved RoPE: (even, odd) pairs
    q_e, q_o = q[..., ::2], q[..., 1::2]
    k_e, k_o = k[..., ::2], k[..., 1::2]
    q_rot = torch.stack((q_e * cos - q_o * sin, q_e * sin + q_o * cos), dim=-1).flatten(-2)
    k_rot = torch.stack((k_e * cos - k_o * sin, k_e * sin + k_o * cos), dim=-1).flatten(-2)
    return q_rot, k_rot


class _SelfAttn(nn.Module):
    """Causal multi-head self-attention with separate Q/K/V/O projections and RoPE."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0) -> None:
        """Create the bias-free Q, K, V and output projections.

        Args:
            d_model: Model width.
            n_head: Number of heads (``d_model`` must be divisible by it).
            dropout: Attention dropout, used only in training mode.
        """
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Causal multi-head self-attention with rotary position embeddings.

        Args:
            x: Input ``(B, T, d_model)``.

        Returns:
            Output ``(B, T, d_model)``.
        """
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k)
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, C))


class _MLP(nn.Module):
    """SwiGLU feed-forward network (gate_proj × SiLU(up_proj) → down_proj)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        """Create the gate, up and down projections (no biases).

        Args:
            d_model: Model width.
            d_ff: Hidden width.
        """
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj   = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """SwiGLU feed-forward: ``down(silu(gate(x)) * up(x))``.

        Args:
            x: Input ``(..., d_model)``.

        Returns:
            Tensor ``(..., d_model)``.
        """
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DecoderLayer(nn.Module):
    """One LLaMA decoder block: pre-norm + attention + pre-norm + MLP."""

    def __init__(self, d_model: int, n_head: int, d_ff: int, dropout: float = 0.0) -> None:
        """Create the pre-norm attention and MLP sub-layers.

        Args:
            d_model: Model width.
            n_head: Number of attention heads.
            d_ff: MLP hidden width.
            dropout: Attention dropout.
        """
        super().__init__()
        self.input_layernorm         = _RMSNorm(d_model)
        self.self_attn               = _SelfAttn(d_model, n_head, dropout)
        self.post_attention_layernorm = _RMSNorm(d_model)
        self.mlp                     = _MLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the residual attention and MLP sub-layers (pre-norm).

        Args:
            x: Input ``(B, T, d_model)``.

        Returns:
            Output ``(B, T, d_model)``.
        """
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


# ---------------------------------------------------------------------------
# Parameter projection (Student-t distribution head)
# ---------------------------------------------------------------------------

class _ParameterProjection(nn.Module):
    """Three independent linear heads → (loc, scale, df) of Student-t.

    State-dict key: ``parameter_projection.proj.{0,1,2}.{weight,bias}``.
    """

    def __init__(self, d_model: int) -> None:
        """Create one linear head per Student-t parameter (three heads of width 1).

        Args:
            d_model: Model width.
        """
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(3)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project the hidden states to the raw Student-t parameters.

        Args:
            x: Hidden states ``(B, T, d_model)``.

        Returns:
            ``(loc, scale, df)``, each ``(B, T, 1)``.
        """
        loc   = self.proj[0](x)
        scale = self.proj[1](x)
        df    = self.proj[2](x)
        return loc, scale, df


# ---------------------------------------------------------------------------
# Full backbone (matches official safetensors key layout exactly)
# ---------------------------------------------------------------------------

class LagLlamaBackbone(nn.Module):
    """LLaMA backbone + parameter projection head, key-compatible with the
    official ``time-series-foundation-models/Lag-Llama`` safetensors.

    Args:
        input_dim: Number of input features per time step
                   (= len(lags_seq) + n_static_features).
        d_model:   Hidden dimension.  Checkpoint: 144.
        n_layers:  Number of decoder layers.  Checkpoint: 8.
        n_heads:   Number of attention heads.  Must divide d_model.
                   Checkpoint: 8 (head_dim = 18).
        d_ff:      Feed-forward intermediate size.  Checkpoint: 512.
        n_dist:    Number of distribution parameters (3 for Student-t).
        dropout:   Dropout probability (0.0 during eval).
    """

    def __init__(
        self,
        input_dim: int = 92,
        d_model: int = 144,
        n_layers: int = 8,
        n_heads: int = 8,
        d_ff: int = 512,
        n_dist: int = 3,
        dropout: float = 0.0,
    ) -> None:
        """Build the decoder core and the distribution head; see the class docstring for the arguments."""
        super().__init__()

        # Named ``model`` to match top-level key in the safetensors.
        self.model = _BackboneCore(
            input_dim=input_dim,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
        )
        self.parameter_projection = _ParameterProjection(d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input features, shape (B, T, input_dim).

        Returns:
            Tuple of (loc, scale, df), each shape (B, T, 1).
        """
        hidden = self.model(x)
        return self.parameter_projection(hidden)


class _BackboneCore(nn.Module):
    """Core transformer (named 'model' in the checkpoint key hierarchy)."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
    ) -> None:
        """Create the input embedding, the decoder layers and the final norm.

        Args:
            input_dim: Features per time step (lags plus static features).
            d_model: Model width.
            n_layers: Number of decoder layers.
            n_heads: Attention heads per layer.
            d_ff: MLP hidden width.
            dropout: Attention dropout.
        """
        super().__init__()
        self.embed_inputs = nn.Linear(input_dim, d_model, bias=True)
        self.layers = nn.ModuleList([
            _DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = _RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed the features and run the decoder stack.

        Args:
            x: Features ``(B, T, input_dim)``.

        Returns:
            Hidden states ``(B, T, d_model)``.
        """
        h = self.embed_inputs(x)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)
