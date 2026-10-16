"""LLaMA-style backbone of Lag-Llama, numerically equal to the official implementation.

Reproduces ``LagLlamaModel`` of the official repository
(github.com/time-series-foundation-models/lag-llama, ``lag_llama/model/module.py``)
with the parameter names of the HuggingFace ``model.safetensors`` file, so that
``load_state_dict`` works without remapping. Correspondence with the official
names (the safetensors tensors are the checkpoint's, with ``kv_proj`` split in
two):

    model.embed_inputs                       transformer.wte
    model.layers.X.input_layernorm.weight    transformer.h.X.rms_1.scale
    model.layers.X.self_attn.q_proj          transformer.h.X.attn.q_proj
    model.layers.X.self_attn.k_proj          transformer.h.X.attn.kv_proj (first half)
    model.layers.X.self_attn.v_proj          transformer.h.X.attn.kv_proj (second half)
    model.layers.X.self_attn.o_proj          transformer.h.X.attn.c_proj
    model.layers.X.post_attention_layernorm  transformer.h.X.rms_2.scale
    model.layers.X.mlp.gate_proj             transformer.h.X.mlp.c_fc1 (SiLU branch)
    model.layers.X.mlp.up_proj               transformer.h.X.mlp.c_fc2
    model.layers.X.mlp.down_proj             transformer.h.X.mlp.c_proj
    model.norm.weight                        transformer.ln_f.scale
    parameter_projection.proj.{0,1,2}        param_proj.proj.{0,1,2} (df, loc, scale)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Sub-modules
# ---------------------------------------------------------------------------

class _RMSNorm(nn.Module):
    """Root-mean-square normalisation, computed in float32 (official ``RMSNorm``)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        """Create the learnable scale.

        Args:
            dim: Size of the normalised (last) dimension.
            eps: Added to the mean square for stability (1e-5, as in the official code).
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise ``x`` by its root mean square over the last dimension and scale it.

        Args:
            x: Input ``(..., dim)``.

        Returns:
            Tensor of the same shape and dtype.
        """
        norm_x = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        return (self.weight * (x * torch.rsqrt(norm_x + self.eps))).type_as(x)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half of the last dimension: ``(x1, x2) -> (-x2, x1)``."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rope(q: torch.Tensor, k: torch.Tensor, scaling_factor: Optional[float], base: float = 10000.0
          ) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings as the official ``LlamaRotaryEmbedding``.

    Args:
        q: Queries ``(B, H, T, head_dim)``.
        k: Keys ``(B, H, T, head_dim)``.
        scaling_factor: Linear RoPE scaling (positions divided by it), or ``None``.
        base: RoPE base.

    Returns:
        The rotated ``(q, k)``.
    """
    t, d = q.shape[-2], q.shape[-1]
    inv_freq = 1.0 / (base ** (torch.arange(0, d, 2, device=q.device, dtype=torch.float32) / d))
    pos = torch.arange(t, device=q.device, dtype=torch.float32)
    if scaling_factor is not None:
        pos = pos / scaling_factor
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)  # (T, head_dim): the "rotate half" layout
    cos, sin = emb.cos().to(q.dtype), emb.sin().to(q.dtype)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class _SelfAttn(nn.Module):
    """Causal multi-head self-attention with RoPE (official ``CausalSelfAttention``)."""

    def __init__(self, d_model: int, n_head: int, rope_scaling_factor: Optional[float] = None) -> None:
        """Create the bias-free Q, K, V and output projections.

        Args:
            d_model: Model width.
            n_head: Number of heads (``d_model`` must be divisible by it).
            rope_scaling_factor: Linear RoPE scaling factor, or ``None``.
        """
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.rope_scaling_factor = rope_scaling_factor
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Causal multi-head self-attention.

        Args:
            x: Input ``(B, T, d_model)``.

        Returns:
            Output ``(B, T, d_model)``.
        """
        B, T, C = x.shape

        def heads(t: torch.Tensor) -> torch.Tensor:
            """``(B, T, C)`` -> ``(B, H, T, head_dim)``."""
            return t.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        q, k = _rope(q, k, self.rope_scaling_factor)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, C))


class _MLP(nn.Module):
    """SwiGLU feed-forward network: ``down(silu(gate(x)) * up(x))`` (official ``MLP``)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        """Create the gate, up and down projections (no biases).

        Args:
            d_model: Model width.
            d_ff: Hidden width.
        """
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """SwiGLU feed-forward.

        Args:
            x: Input ``(..., d_model)``.

        Returns:
            Tensor ``(..., d_model)``.
        """
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DecoderLayer(nn.Module):
    """One LLaMA decoder block: pre-norm attention, then pre-norm MLP (official ``Block``)."""

    def __init__(self, d_model: int, n_head: int, d_ff: int, rope_scaling_factor: Optional[float]) -> None:
        """Create the pre-norm attention and MLP sub-layers.

        Args:
            d_model: Model width.
            n_head: Number of attention heads.
            d_ff: MLP hidden width.
            rope_scaling_factor: Linear RoPE scaling factor, or ``None``.
        """
        super().__init__()
        self.input_layernorm = _RMSNorm(d_model)
        self.self_attn = _SelfAttn(d_model, n_head, rope_scaling_factor)
        self.post_attention_layernorm = _RMSNorm(d_model)
        self.mlp = _MLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the residual attention and MLP sub-layers.

        Args:
            x: Input ``(B, T, d_model)``.

        Returns:
            Output ``(B, T, d_model)``.
        """
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


# ---------------------------------------------------------------------------
# Student-t head
# ---------------------------------------------------------------------------

class _ParameterProjection(nn.Module):
    """Three linear heads giving the Student-t parameters (GluonTS ``StudentTOutput``).

    The heads are in GluonTS's order ``(df, loc, scale)``; :meth:`forward`
    applies its domain map: ``df = 2 + softplus(.)``, ``scale = softplus(.)``
    (at least machine epsilon), ``loc`` unchanged.
    """

    def __init__(self, d_model: int) -> None:
        """Create one linear head per Student-t parameter.

        Args:
            d_model: Model width.
        """
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(3)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project hidden states to the Student-t parameters (in the scaled space).

        Args:
            x: Hidden states ``(B, T, d_model)``.

        Returns:
            ``(df, loc, scale)``, each ``(B, T)``.
        """
        df, loc, scale = (p(x).squeeze(-1) for p in self.proj)
        scale = F.softplus(scale).clamp_min(torch.finfo(scale.dtype).eps)
        return 2.0 + F.softplus(df), loc, scale


# ---------------------------------------------------------------------------
# Full backbone
# ---------------------------------------------------------------------------

def _find_multiple(n: int, k: int) -> int:
    """Smallest multiple of ``k`` that is ``>= n``."""
    return n if n % k == 0 else n + k - (n % k)


class LagLlamaBackbone(nn.Module):
    """LLaMA decoder plus Student-t head, key-compatible with the official safetensors.

    Args:
        input_dim: Features per position (lags + 2 scaling + 6 calendar = 92).
        n_layer: Decoder layers (8).
        n_head: Attention heads (9).
        n_embd_per_head: Width per head (16; model width 144).
        rope_scaling_factor: Linear RoPE scaling factor, or ``None``.
    """

    def __init__(
        self,
        input_dim: int = 92,
        n_layer: int = 8,
        n_head: int = 9,
        n_embd_per_head: int = 16,
        rope_scaling_factor: Optional[float] = None,
    ) -> None:
        """Build the decoder core and the distribution head; see the class docstring for the arguments."""
        super().__init__()
        d_model = n_head * n_embd_per_head
        # Official MLP width: 2/3 of 4 x d_model, rounded up to a multiple of 256 (512 for 144).
        d_ff = _find_multiple(int(2 * 4 * d_model / 3), 256)
        # Named ``model`` to match the top-level key in the safetensors.
        self.model = _BackboneCore(input_dim, d_model, n_layer, n_head, d_ff, rope_scaling_factor)
        self.parameter_projection = _ParameterProjection(d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Student-t parameters (in the scaled space) for every position.

        Args:
            x: Input features ``(B, T, input_dim)``.

        Returns:
            ``(df, loc, scale)``, each ``(B, T)``.
        """
        return self.parameter_projection(self.model(x))


class _BackboneCore(nn.Module):
    """Core transformer (named ``model`` in the checkpoint's key hierarchy)."""

    def __init__(self, input_dim: int, d_model: int, n_layer: int, n_head: int, d_ff: int,
                 rope_scaling_factor: Optional[float]) -> None:
        """Create the input embedding, the decoder layers and the final norm.

        Args:
            input_dim: Features per position.
            d_model: Model width.
            n_layer: Number of decoder layers.
            n_head: Attention heads per layer.
            d_ff: MLP hidden width.
            rope_scaling_factor: Linear RoPE scaling factor, or ``None``.
        """
        super().__init__()
        self.embed_inputs = nn.Linear(input_dim, d_model, bias=True)
        self.layers = nn.ModuleList([
            _DecoderLayer(d_model, n_head, d_ff, rope_scaling_factor) for _ in range(n_layer)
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
