"""
Continuous-time attention components for ContiFormer.

This module implements the attention mechanism that operates in
continuous time, including:

- **ODELinear**: Projects K/V through a learned Neural ODE, computing
  pairwise integrals between all time-step pairs.
- **InterpLinear**: Projects Q through linear interpolation of the
  input path evaluated at specified time stamps.
- **ScaledDotProductAttention**: ODE-aware scaled dot-product attention
  over the 5-D projected tensors.
- **MultiHeadAttention**: Multi-head wrapper combining the above.
- **PositionwiseFeedForward**: Standard two-layer FFN with pre- or
  post-layer normalisation.

All interpolation is implemented natively (no ``torchcde`` dependency).

Based on: https://github.com/microsoft/physiopro
          (physiopro/module/linear.py, physiopro/network/contiformer.py)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .ode import (
    TimeVariableODE,
    build_fc_odefunc,
)


# ======================================================================
# Native linear interpolation (replaces torchcde)
# ======================================================================

def _linear_interpolation_coeffs(
    x: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """Compute linear interpolation coefficients (fill NaN gaps).

    For each batch element, NaN values are linearly interpolated
    between the nearest non-NaN neighbours.  Leading/trailing NaNs
    are forward/backward-filled.

    Args:
        x: Data tensor ``[B, T, D]`` (may contain NaN).
        t: Time stamps ``[T]`` (1-D, shared across batch).

    Returns:
        Interpolated coefficients ``[B, T, D]`` (no NaN).
    """
    coeffs = x.clone()
    B, T_len, D = coeffs.shape

    for i in range(B):
        # Find non-NaN indices (check first feature channel)
        valid = ~torch.isnan(coeffs[i, :, 0])
        idx = torch.where(valid)[0]

        if len(idx) == 0:
            coeffs[i].fill_(0.0)
            continue
        if len(idx) == 1:
            coeffs[i] = coeffs[i, idx[0]].unsqueeze(0).expand_as(coeffs[i])
            continue

        # Forward-fill leading NaN
        if idx[0] > 0:
            coeffs[i, : idx[0]] = coeffs[i, idx[0]]
        # Backward-fill trailing NaN
        if idx[-1] < T_len - 1:
            coeffs[i, idx[-1] + 1 :] = coeffs[i, idx[-1]]
        # Linear interpolation between consecutive valid points
        for j in range(len(idx) - 1):
            pre, post = idx[j].item(), idx[j + 1].item()
            if post - pre <= 1:
                continue
            for k in range(pre + 1, post):
                ratio = (t[k] - t[pre]) / (t[post] - t[pre] + 1e-10)
                coeffs[i, k] = (
                    coeffs[i, pre] + ratio * (coeffs[i, post] - coeffs[i, pre])
                )
    return coeffs


class _LinearInterpolation:
    """Simple piecewise-linear interpolation evaluator.

    Args:
        coeffs: Interpolated data ``[B, T, D]``.
        t: Sorted time stamps ``[T]``.
    """

    def __init__(self, coeffs: torch.Tensor, t: torch.Tensor):
        self.coeffs = coeffs
        self.t = t

    def evaluate(self, query_t: torch.Tensor) -> torch.Tensor:
        """Evaluate the interpolation at ``query_t``.

        Args:
            query_t: 1-D tensor of query times.

        Returns:
            Tensor ``[B, len(query_t), D]``.
        """
        B, T_len, D = self.coeffs.shape
        Q = query_t.shape[0]

        # Clamp query times to valid range
        t_min = self.t[0]
        t_max = self.t[-1]
        qt = query_t.clamp(t_min, t_max)

        # Find interval indices: for each qt, the index i such that
        # t[i] <= qt < t[i+1]
        idx = torch.searchsorted(self.t, qt, right=True) - 1
        idx = idx.clamp(0, T_len - 2)

        t_lo = self.t[idx]            # [Q]
        t_hi = self.t[idx + 1]        # [Q]
        frac = ((qt - t_lo) / (t_hi - t_lo + 1e-10)).unsqueeze(0).unsqueeze(-1)  # [1, Q, 1]

        c_lo = self.coeffs[:, idx, :]    # [B, Q, D]
        c_hi = self.coeffs[:, idx + 1, :]  # [B, Q, D]

        return c_lo + frac * (c_hi - c_lo)  # [B, Q, D]


# ======================================================================
# ODELinear — K/V projection through Neural ODE
# ======================================================================

class ODELinear(nn.Module):
    """Project input through a Neural ODE for continuous-time K/V.

    For each pair of time steps ``(t_i, t_j)``, the ODE is integrated
    from ``t_i`` to ``t_j`` starting at the hidden state, yielding a
    pairwise integral representation.

    Args:
        d_model: Model dimension.
        d_out: Output dimension. Defaults to ``d_model``.
        args_ode: ODE configuration (``AttrDict`` or plain ``dict``).
        norm: Whether to normalise by interval length. Default: ``True``
    """

    def __init__(
        self,
        d_model: int,
        d_out: int | None = None,
        args_ode: object | None = None,
        norm: bool = True,
    ):
        super().__init__()
        d_out = d_out or d_model
        self.norm = norm
        self.d_model = d_model

        linear_type = getattr(args_ode, "linear_type", "inside")
        actfn = getattr(args_ode, "actfn", "softplus")
        layer_type = getattr(args_ode, "layer_type", "concat")
        zero_init = getattr(args_ode, "zero_init", True)
        atol = getattr(args_ode, "atol", 1e-2)
        rtol = getattr(args_ode, "rtol", 1e-2)
        method = getattr(args_ode, "method", "rk4")
        regularize = getattr(args_ode, "regularize", False)
        approximate_method = getattr(args_ode, "approximate_method", "last")
        nlinspace = getattr(args_ode, "nlinspace", 1)
        gradient_checkpointing = getattr(args_ode, "gradient_checkpointing", False)

        if linear_type == "inside":
            self.ode_func = build_fc_odefunc(
                d_model, out_dim=d_model, actfn=actfn,
                layer_type=layer_type, zero_init=zero_init,
                hidden_dims=[d_model],
            )
        else:
            if linear_type == "before":
                self.ode_func = build_fc_odefunc(
                    d_out, out_dim=d_out, actfn=actfn,
                    layer_type=layer_type, zero_init=zero_init,
                    hidden_dims=None,
                )
            else:
                self.ode_func = build_fc_odefunc(
                    d_model, out_dim=d_model, actfn=actfn,
                    layer_type=layer_type, zero_init=zero_init,
                    hidden_dims=None,
                )
            self.lin_outside = nn.Linear(d_model, d_out)
            nn.init.xavier_uniform_(self.lin_outside.weight)

        self.linear_type = linear_type
        self.ode = TimeVariableODE(
            self.ode_func, atol=atol, rtol=rtol,
            method=method, regularize=regularize,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.approximate_method = approximate_method

        # Gauss-Legendre weights
        self.gauss_weight: Dict[int, torch.Tensor] = {
            1: torch.tensor([2.0]),
            2: torch.tensor([1.0, 1.0]),
            3: torch.tensor([0.55555, 0.88888, 0.55555]),
            4: torch.tensor([0.34785, 0.65214, 0.65214, 0.34785]),
            5: torch.tensor([0.23692, 0.47863, 0.56888, 0.47863, 0.23692]),
        }

        self.nlinspace = nlinspace
        if self.approximate_method in ("bilinear", "last"):
            self.nlinspace = 1

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Forward: compute pairwise ODE integrals.

        Args:
            x: Hidden state ``[B, T, D]``.
            t: Event/observation times ``[B, T]``.

        Returns:
            Tensor ``[B, T, T, K, D]`` of ODE-integrated projections.
        """
        T_len, Q = t.shape[1], t.shape[1]
        BS = t.shape[0]

        x0 = x.unsqueeze(-3).repeat(1, Q, 1, 1)          # [B, Q, T, D]
        t0 = t.unsqueeze(-2).repeat(1, Q, 1)              # [B, Q, T]
        t1 = t.unsqueeze(-1).repeat(1, 1, T_len)          # [B, Q, T]

        x0 = x0.reshape(-1, self.d_model)
        t0 = t0.reshape(-1)
        t1 = t1.reshape(-1)

        if self.linear_type == "before":
            x0 = self.lin_outside(x0)

        y = self.ode.integrate(
            t0, t1, x0,
            nlinspace=self.nlinspace,
            gauss=(self.approximate_method == "gauss"),
        )

        if self.linear_type == "after":
            y = self.lin_outside(y)

        y = y.reshape(y.size(0), BS, Q, T_len, -1)  # [K, B, Q, T, D]
        y = y.permute(1, 2, 3, 0, 4)                 # [B, Q, T, K, D]

        if self.approximate_method == "bilinear":
            y = y * 0.5
        elif self.approximate_method == "gauss":
            w = self.gauss_weight[self.nlinspace].to(x.device).reshape(1, 1, 1, -1, 1)
            y = y * w * 0.5
        else:
            y = y[..., -1:, :]

        if not self.norm:
            scale = (t1 - t0).reshape(BS, Q, T_len).unsqueeze(-1).unsqueeze(-1)
            y = y * scale
        return y


# ======================================================================
# InterpLinear — Q projection through interpolation path
# ======================================================================

class InterpLinear(nn.Module):
    """Project queries through piecewise-linear interpolation.

    Instead of ODE integration, the query projection evaluates a
    continuous interpolation of the linearly-projected input at the
    desired time stamps.

    Args:
        d_model: Model dimension.
        d_out: Output dimension. Defaults to ``d_model``.
        args_interp: Interpolation configuration dict/object.
        norm: Whether to normalise by interval length.
    """

    def __init__(
        self,
        d_model: int,
        d_out: int | None = None,
        args_interp: object | None = None,
        norm: bool = True,
    ):
        super().__init__()
        d_out = d_out or d_model
        self.d_model = d_model
        self.norm = norm

        linear_type = getattr(args_interp, "linear_type", "inside")
        approximate_method = getattr(args_interp, "approximate_method", "last")
        nlinspace = getattr(args_interp, "nlinspace", 1)
        atol = getattr(args_interp, "itol", 1e-2)

        if linear_type != "inside":
            self.lin_outside = nn.Linear(d_model, d_out)
            nn.init.xavier_uniform_(self.lin_outside.weight)

        self.gauss_weight: Dict[int, torch.Tensor] = {
            1: torch.tensor([2.0]),
            2: torch.tensor([1.0, 1.0]),
            3: torch.tensor([0.55555, 0.88888, 0.55555]),
            4: torch.tensor([0.34785, 0.65214, 0.65214, 0.34785]),
            5: torch.tensor([0.23692, 0.47863, 0.56888, 0.47863, 0.23692]),
        }
        self.gauss_legendre: Dict[int, torch.Tensor] = {
            1: torch.tensor([0.0]),
            2: torch.tensor([-0.57735, 0.57735]),
            3: torch.tensor([-0.77459, 0.0, 0.77459]),
            4: torch.tensor([-0.86113, -0.33998, 0.33998, 0.86113]),
            5: torch.tensor([-0.90618, -0.53846, 0.0, 0.53846, 0.90618]),
        }

        self.nlinspace = nlinspace
        self.approximate_method = approximate_method
        self.linear_type = linear_type
        if self.approximate_method == "bilinear":
            self.nlinspace = 1
        self.atol = atol

    def _pre_integrals(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute interpolation coefficients.

        Args:
            x: Hidden state ``[B, T, D]``.
            t: Times ``[B, T]``.

        Returns:
            Tuple of ``(coeffs, time_stamps)``.
        """
        # Use the first sample's times as the common grid
        # (assuming regular time stamps across batch for simplicity)
        tt = t[0]  # [T]

        coeffs = _linear_interpolation_coeffs(x, tt)
        return coeffs, tt

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Forward: compute interpolation-based Q projection.

        Args:
            x: Hidden state ``[B, T, D]``.
            t: Times ``[B, T]``.

        Returns:
            Tensor ``[B, T, T, K, D]``.
        """
        T_len, Q = t.shape[1], t.shape[1]

        if self.linear_type == "before":
            x = self.lin_outside(x)

        coeffs, intervals = self._pre_integrals(x, t)
        X = _LinearInterpolation(coeffs, intervals)

        t0 = t.unsqueeze(-2).repeat(1, Q, 1)       # [B, Q, T]
        t1 = t.unsqueeze(-1).repeat(1, 1, T_len)   # [B, Q, T]

        if self.approximate_method == "bilinear":
            interp_t = torch.cat((t0.unsqueeze(-1), t1.unsqueeze(-1)), dim=-1)
        elif self.approximate_method == "gauss":
            rates = self.gauss_legendre[self.nlinspace].to(t0.device)
            interp_t = t0.unsqueeze(-1) + (
                (t1.unsqueeze(-1) - t0.unsqueeze(-1)) * (rates + 1) / 2
            )
        else:
            interp_t = t1.unsqueeze(-1)  # [B, Q, T, 1]

        # Discretise to grid indices
        discret_t = (interp_t / (self.atol + 1e-10)).long()

        # Build fine evaluation grid
        t_max = t.max().item()
        n_grid = int(t_max / self.atol + 6)
        linspace_t = torch.linspace(0, t_max + 5 * self.atol, n_grid, device=x.device)
        interp_f = X.evaluate(linspace_t)  # [B, n_grid, D]

        # Clamp indices
        discret_t = discret_t.clamp(0, n_grid - 1)

        # Gather interpolated values
        B = x.shape[0]
        flat_idx = discret_t.reshape(B, -1)  # [B, Q*T*K]
        batch_idx = torch.arange(B, device=x.device).unsqueeze(-1).expand_as(flat_idx)

        result = interp_f[batch_idx.reshape(-1), flat_idx.reshape(-1), :]
        K = interp_t.shape[-1]
        result = result.reshape(B, Q, T_len, K, self.d_model)

        if self.linear_type == "after":
            result = self.lin_outside(result)

        if self.approximate_method == "bilinear":
            result = result * 0.5
        elif self.approximate_method == "gauss":
            w = self.gauss_weight[self.nlinspace].to(x.device).reshape(1, 1, 1, -1, 1)
            result = result * w * 0.5
        # else: "last" — already only 1 point

        if not self.norm:
            scale = (t1 - t0).unsqueeze(-1).unsqueeze(-1)
            result = result * scale

        return result


# ======================================================================
# Scaled Dot-Product Attention (continuous-time)
# ======================================================================

class ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention for ODE-projected tensors.

    Operates on 6-D tensors (with ODE quadrature dimension) by
    reducing the inner product along the quadrature and feature
    dimensions.

    Args:
        temperature: Scaling temperature (typically ``sqrt(d_k)``).
        attn_dropout: Dropout probability for attention weights.
    """

    def __init__(self, temperature: float, attn_dropout: float = 0.2):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute continuous-time attention.

        Args:
            q: Query tensor ``[B, n_head, T, T, K, d_k]``.
            k: Key tensor ``[B, n_head, T, T, K, d_k]``.
            v: Value tensor ``[B, n_head, T, T, K, d_k]``.
            mask: Optional mask ``[B, 1, T, T]``.

        Returns:
            Tuple of ``(output, attn_weights)`` where output has shape
            ``[B, n_head, T, d_k]``.
        """
        # Sum over quadrature (K) and feature (d_k) dims for attention logits
        attn = (q / self.temperature * k).sum(dim=-1).sum(dim=-1)
        # attn: [B, n_head, T, T]

        if mask is not None:
            attn = attn.masked_fill(mask, -1e9)

        attn = self.dropout(F.softmax(attn, dim=-1))

        # Weighted sum: reduce over keys and quadrature dims
        # v.sum(dim=-2): [B, n_head, T, T, d_k] → sum over K
        output = (attn.unsqueeze(-1) * v.sum(dim=-2)).sum(dim=-2)
        # output: [B, n_head, T, d_k]
        return output, attn


# ======================================================================
# Multi-Head Attention
# ======================================================================

class MultiHeadAttention(nn.Module):
    """Multi-head attention with ODE-based K/V and interpolation-based Q.

    This is the core attention layer of ContiFormer. Queries are
    projected through ``InterpLinear`` (interpolation path), while
    Keys and Values go through ``ODELinear`` (ODE integration).

    Args:
        n_head: Number of attention heads.
        d_model: Total model dimension.
        d_k: Key dimension per head.
        d_v: Value dimension per head.
        dropout: Dropout rate.
        normalize_before: Use pre-layer-norm if ``True``.
        args_ode: ODE/interpolation configuration object.
    """

    def __init__(
        self,
        n_head: int,
        d_model: int,
        d_k: int,
        d_v: int,
        dropout: float = 0.1,
        normalize_before: bool = True,
        args_ode: object | None = None,
    ):
        super().__init__()
        self.normalize_before = normalize_before
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        assert d_model == n_head * d_k, (
            f"d_model ({d_model}) must equal n_head * d_k ({n_head} * {d_k})"
        )
        assert d_model == n_head * d_v, (
            f"d_model ({d_model}) must equal n_head * d_v ({n_head} * {d_v})"
        )

        # Q uses interpolation, K and V use ODE
        self.w_qs = InterpLinear(d_model, n_head * d_k, args_ode)
        self.w_ks = ODELinear(d_model, n_head * d_k, args_ode)
        self.w_vs = ODELinear(d_model, n_head * d_v, args_ode)

        self.fc = nn.Linear(d_v * n_head, d_model)
        nn.init.xavier_uniform_(self.fc.weight)

        self.attention = ScaledDotProductAttention(
            temperature=d_k ** 0.5,
            attn_dropout=dropout,
        )

        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        t: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            q: Query tensor ``[B, T, D]``.
            k: Key tensor ``[B, T, D]``.
            v: Value tensor ``[B, T, D]``.
            t: Time stamps ``[B, T]``.
            mask: Optional attention mask.

        Returns:
            Tuple of ``(output, attn_weights)``.
        """
        d_k, n_head = self.d_k, self.n_head
        sz_b, len_q = q.size(0), q.size(1)
        len_k, len_v = k.size(1), v.size(1)

        residual = q
        if self.normalize_before:
            q = self.layer_norm(q)

        # Project through ODE / interpolation: [B, T, T, K, D]
        q = self.w_qs(q, t).view(sz_b, len_q, len_q, -1, n_head, d_k)
        k = self.w_ks(k, t).view(sz_b, len_k, len_k, -1, n_head, d_k)
        v = self.w_vs(v, t).view(sz_b, len_v, len_v, -1, n_head, d_k)

        # Rearrange for attention: [B, n_head, T, T, K, d_k]
        q = q.permute(0, 4, 1, 2, 3, 5)
        k = k.permute(0, 4, 1, 2, 3, 5)
        v = v.permute(0, 4, 1, 2, 3, 5)

        if mask is not None:
            mask = mask.unsqueeze(1)  # for head axis broadcasting

        output, attn = self.attention(q, k, v, mask=mask)

        # Merge heads: [B, n_head, T, d_k] → [B, T, d_model]
        output = output.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        output = self.dropout(self.fc(output))
        output += residual

        if not self.normalize_before:
            output = self.layer_norm(output)

        return output, attn


# ======================================================================
# Position-wise Feed-Forward Network
# ======================================================================

class PositionwiseFeedForward(nn.Module):
    """Two-layer position-wise feed-forward network.

    Applies ``GELU → Dropout → Linear → Dropout`` with a residual
    connection and layer normalisation (pre- or post-).

    Args:
        d_in: Input (and output) dimension.
        d_hid: Hidden dimension.
        dropout: Dropout probability.
        normalize_before: Whether to apply LayerNorm before the FFN.
    """

    def __init__(
        self,
        d_in: int,
        d_hid: int,
        dropout: float = 0.1,
        normalize_before: bool = True,
    ):
        super().__init__()
        self.normalize_before = normalize_before
        self.w_1 = nn.Linear(d_in, d_hid)
        self.w_2 = nn.Linear(d_hid, d_in)
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor ``[B, T, D]``.

        Returns:
            Output tensor ``[B, T, D]``.
        """
        residual = x
        if self.normalize_before:
            x = self.layer_norm(x)

        x = F.gelu(self.w_1(x))
        x = self.dropout(x)
        x = self.w_2(x)
        x = self.dropout(x)
        x = x + residual

        if not self.normalize_before:
            x = self.layer_norm(x)
        return x
