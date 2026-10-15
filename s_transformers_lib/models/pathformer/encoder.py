"""Encoder components for Pathformer.

Contains the full multi-scale MoE pipeline:

* **MovingAvg / SeriesDecompMulti** – multi-kernel trend-seasonal decomposition
* **FourierLayer** – top-*k* frequency extraction (pure PyTorch, no ``einops``)
* **SparseDispatcher** – MoE sample routing & weighted combination
* **TransformerLayer** – single expert with intra + inter patch attention
* **AMS** – Adaptive Multi-Scale layer (router + experts)
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal

from .attention import (
    CustomLinear,
    InterPatchAttention,
    IntraPatchAttention,
    WeightGenerator,
)
from .embed import positional_encoding


# ===================================================================
#  Decomposition helpers
# ===================================================================

class MovingAvg(nn.Module):
    """Moving average block (causal-style, same-length output)."""

    def __init__(self, kernel_size: int) -> None:
        """Create the average pooling.

        Args:
            kernel_size: Window of the moving average.
        """
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Moving average along time, padded so the length is preserved.

        Args:
            x: Input ``(B, T, N)``.

        Returns:
            Tensor ``(B, T, N)``.
        """
        # asymmetric padding: total pad = kernel_size - 1
        pad_end = (self.kernel_size - 1) // 2
        pad_front = (self.kernel_size - 1) - pad_end
        front = x[:, :1, :].repeat(1, pad_front, 1)
        end = x[:, -1:, :].repeat(1, pad_end, 1)
        x = torch.cat([front, x, end], dim=1)          # pad
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)  # pool along T
        return x


class SeriesDecompMulti(nn.Module):
    """Multi-kernel decomposition with learned mixing weights."""

    def __init__(self, kernel_sizes: Tuple[int, ...]) -> None:
        """Create one moving average per kernel and the layer that mixes them.

        Args:
            kernel_sizes: Windows of the moving averages.
        """
        super().__init__()
        self.moving_avgs = nn.ModuleList([MovingAvg(k) for k in kernel_sizes])
        self.layer = nn.Linear(1, len(kernel_sizes))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decompose ``x`` with a learned mixture of moving averages.

        Args:
            x: Input ``(B, T, N)``.

        Returns:
            ``(seasonal, trend)``, each ``(B, T, N)``.
        """
        trends = [m(x) for m in self.moving_avgs]
        trends = torch.stack(trends, dim=-1)                 # (B, T, N, K)
        weights = torch.softmax(
            self.layer(torch.ones(1, device=x.device).unsqueeze(0)),
            dim=-1,
        )                                                     # (1, K)
        trend = (trends * weights).sum(dim=-1)               # (B, T, N)
        seasonal = x - trend
        return seasonal, trend


# ===================================================================
#  Fourier Layer (pure PyTorch – no einops)
# ===================================================================

class FourierLayer(nn.Module):
    """Extract top-*k* Fourier components and reconstruct signal."""

    def __init__(self, pred_len: int = 0, k: int = 3) -> None:
        """Store the number of Fourier components kept.

        Args:
            pred_len: Steps to extrapolate beyond the input (0 reconstructs the input only).
            k: Number of strongest frequencies kept.
        """
        super().__init__()
        self.pred_len = pred_len
        self.k = k

    # ------------------------------------------------------------------

    def _topk_freq(
        self, x_freq: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Select top-k frequencies per (batch, feature).

        Args:
            x_freq: (B, F, D) complex tensor
        Returns:
            x_sel:      (B, k, D) complex
            index_tuple: fancy-indexing tuple for reuse
        """
        B, F_dim, D = x_freq.shape
        _, indices = torch.topk(x_freq.abs(), self.k, dim=1)  # (B, k, D)

        # build meshgrid for batch & feature dims
        mesh_a, mesh_b = torch.meshgrid(
            torch.arange(B, device=x_freq.device),
            torch.arange(D, device=x_freq.device),
            indexing="ij",
        )
        idx_tuple = (mesh_a.unsqueeze(1), indices, mesh_b.unsqueeze(1))
        return x_freq[idx_tuple], idx_tuple                       # (B, k, D)

    # ------------------------------------------------------------------

    def _extrapolate(
        self,
        x_freq: torch.Tensor,
        freq: torch.Tensor,
        t: int,
    ) -> torch.Tensor:
        """Reconstruct signal from top-k frequency components.

        Args:
            x_freq: (B, k, D) complex
            freq:   (B, k, 1, D) real – frequency values
            t:      original sequence length
        Returns:
            x_time: (B, t + pred_len, D)
        """
        # mirror: cat positive & negative frequencies
        x_freq = torch.cat([x_freq, x_freq.conj()], dim=1)   # (B, 2k, D)
        freq = torch.cat([freq, -freq], dim=1)                # (B, 2k, 1, D)

        t_total = t + self.pred_len
        t_val = torch.arange(t_total, dtype=freq.dtype, device=freq.device)
        t_val = t_val.reshape(1, 1, t_total, 1)               # (1, 1, T', 1)

        amp = (x_freq.abs() / t).unsqueeze(2)                 # (B, 2k, 1, D)
        phase = x_freq.angle().unsqueeze(2)                    # (B, 2k, 1, D)

        x_time = amp * torch.cos(2 * math.pi * freq * t_val + phase)  # (B, 2k, T', D)
        return x_time.sum(dim=1)                               # (B, T', D)

    # ------------------------------------------------------------------

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, None]:
        """
        Args:
            x: (B, T, D)
        Returns:
            reconstruction: (B, T [+ pred_len], D)
        """
        B, t, D = x.shape
        x_freq = torch.fft.rfft(x, dim=1)                      # (B, F, D)

        # drop DC and Nyquist (if even)
        if t % 2 == 0:
            x_freq = x_freq[:, 1:-1, :]
        else:
            x_freq = x_freq[:, 1:, :]

        # frequency axis
        all_freqs = torch.fft.rfftfreq(t, device=x.device)     # (F_all,)
        if t % 2 == 0:
            all_freqs = all_freqs[1:-1]
        else:
            all_freqs = all_freqs[1:]

        # top-k selection
        x_freq, idx_tuple = self._topk_freq(x_freq)            # (B, k, D)

        # matching frequency values
        f = all_freqs.unsqueeze(0).unsqueeze(-1).expand(B, -1, D)  # (B, F, D)
        f = f[idx_tuple]                                         # (B, k, D)
        f = f.unsqueeze(2)                                       # (B, k, 1, D)

        return self._extrapolate(x_freq, f, t), None


# ===================================================================
#  Sparse Dispatcher (MoE routing)
# ===================================================================

class SparseDispatcher:
    """Route batches to top-K experts and combine their outputs.

    Unlike the reference implementation this uses a *direct weighted average*
    (no ``exp`` / ``log`` wrappers) which is numerically stable for
    continuous-valued expert outputs.
    """

    def __init__(self, num_experts: int, gates: torch.Tensor) -> None:
        """
        Args:
            gates: (B, E) – sparse gate matrix (only top-K entries non-zero).
        """
        self._gates = gates
        self._num_experts = num_experts

        # sorted by expert index → allows split-by-expert via part_sizes
        sorted_experts, index_sorted = torch.nonzero(gates).sort(0)

        _, self._expert_index = sorted_experts.split(1, dim=1)        # (total, 1)
        self._batch_index = torch.nonzero(gates)[index_sorted[:, 1], 0]  # (total,)
        self._part_sizes: List[int] = (gates > 0).sum(0).tolist()

        gates_exp = gates[self._batch_index.flatten()]                 # (total, E)
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)  # (total, 1)

    # ------------------------------------------------------------------

    def dispatch(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Split *x* into per-expert subsets.

        Args:
            x: (B, *)
        Returns:
            list of (B_i, *) tensors, one per expert.
        """
        x_exp = x[self._batch_index]
        return list(torch.split(x_exp, self._part_sizes, dim=0))

    def combine(self, expert_out: List[torch.Tensor]) -> torch.Tensor:
        """Weighted-average combination of expert outputs.

        Args:
            expert_out: list of (B_i, *) tensors.
        Returns:
            combined: (B, *)
        """
        stitched = torch.cat(expert_out, dim=0)                        # (total, *)

        # broadcast gate weights  (total, 1) → match stitched ndim
        gate_weights = self._nonzero_gates
        while gate_weights.dim() < stitched.dim():
            gate_weights = gate_weights.unsqueeze(-1)
        stitched = stitched * gate_weights

        B = self._gates.size(0)
        combined = torch.zeros(
            B, *stitched.shape[1:],
            device=stitched.device,
            dtype=stitched.dtype,
        )
        combined.index_add_(0, self._batch_index, stitched)
        return combined

    def expert_to_gates(self) -> List[torch.Tensor]:
        """Return per-expert gate values."""
        return list(torch.split(self._nonzero_gates, self._part_sizes, dim=0))


# ===================================================================
#  Transpose helper (for optional BatchNorm path)
# ===================================================================

class _Transpose(nn.Module):
    """Swap two dimensions (lets BatchNorm1d run inside an ``nn.Sequential``)."""
    def __init__(self, d0: int, d1: int) -> None:
        """Store the dimensions to swap.

        Args:
            d0: First dimension.
            d1: Second dimension.
        """
        super().__init__()
        self.d0, self.d1 = d0, d1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x.transpose(d0, d1)``.

        Args:
            x: Input tensor.

        Returns:
            The transposed tensor.
        """
        return x.transpose(self.d0, self.d1)


# ===================================================================
#  Transformer Layer (single expert)
# ===================================================================

class TransformerLayer(nn.Module):
    """One expert in the AMS mixture – handles a *single* patch size.

    Contains:
    * Intra-patch attention (with learnable query embeddings)
    * Inter-patch attention
    * Feed-forward network (with optional BatchNorm)
    """

    def __init__(
        self,
        seq_len: int,
        d_model: int,
        d_ff: int,
        num_nodes: int,
        patch_size: int,
        batch_norm: bool = False,
        dropout: float = 0.1,
    ) -> None:
        """Build the intra-patch, inter-patch and feed-forward sub-layers for one patch size.

        Args:
            seq_len: Input length (divisible by ``patch_size``).
            d_model: Model width.
            d_ff: Feed-forward width.
            num_nodes: Number of channels.
            patch_size: Patch length handled by this expert.
            batch_norm: Use batch normalisation instead of layer normalisation.
            dropout: Dropout probability.
        """
        super().__init__()

        self.d_model = d_model
        self.patch_size = patch_size
        self.patch_nums = seq_len // patch_size
        self.num_nodes = num_nodes
        self.batch_norm = batch_norm

        # ---------- intra-patch learnable embeddings ----------
        self.intra_embeddings = nn.Parameter(
            torch.randn(self.patch_nums, 1, 1, num_nodes, 16)
        )
        self.embeddings_generator = nn.ModuleList(
            [nn.Linear(16, d_model) for _ in range(self.patch_nums)]
        )

        # ---------- weight generators ----------
        self.wg_distinct = WeightGenerator(
            d_model, d_model, mem_dim=d_model,
            num_nodes=num_nodes, factorized=True, number_of_weights=2,
        )
        self.wg_shared = WeightGenerator(
            d_model, d_model, mem_dim=d_model,
            num_nodes=num_nodes, factorized=False, number_of_weights=2,
        )

        # ---------- attention ----------
        self.intra_attention = IntraPatchAttention(d_model, factorized=True)

        inter_d = d_model * patch_size
        self.inter_attention = InterPatchAttention(
            d_model=inter_d, n_heads=d_model, proj_dropout=dropout,
        )

        # ---------- intra → full-length linear ----------
        self.intra_linear = nn.Linear(self.patch_nums, self.patch_nums * patch_size)

        # ---------- inter positional encoding & linear ----------
        self.W_pos = positional_encoding(self.patch_nums, inter_d)
        self.emb_linear = nn.Linear(inter_d, inter_d)

        # ---------- norms (optional batch-norm path) ----------
        if batch_norm:
            self.norm_attn = nn.Sequential(
                _Transpose(1, 2), nn.BatchNorm1d(d_model), _Transpose(1, 2),
            )
            self.norm_ffn = nn.Sequential(
                _Transpose(1, 2), nn.BatchNorm1d(d_model), _Transpose(1, 2),
            )

        # ---------- FFN ----------
        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Args:
            x: (B, T, N, d_model)
        Returns:
            out: (B, T, N, d_model)
        """
        B, T, N, D = x.shape

        # Handle empty batch (expert receives 0 samples)
        if B == 0:
            return x, None

        ps = self.patch_size

        # --- weight generation ---
        w_dist, b_dist = self.wg_distinct()
        w_shar, b_shar = self.wg_shared()

        # ==================== Intra-patch attention ====================
        intra_outs: List[torch.Tensor] = []
        for i in range(self.patch_nums):
            t_patch = x[:, i * ps : (i + 1) * ps, :, :]    # (B, ps, N, D)
            emb = self.embeddings_generator[i](
                self.intra_embeddings[i]
            ).expand(B, -1, -1, -1)                          # (B, 1, N, D)

            kv = torch.cat([emb, t_patch], dim=1)            # (B, ps+1, N, D)
            out_i, _ = self.intra_attention(
                emb, kv, kv, w_dist, b_dist, w_shar, b_shar,
            )                                                  # (B, 1, N, D)
            intra_outs.append(out_i)

        # (B, patch_nums, N, D) → expand back to (B, T, N, D)
        intra_cat = torch.cat(intra_outs, dim=1)             # (B, pn, N, D)
        intra_cat = intra_cat.permute(0, 3, 2, 1)            # (B, D, N, pn)
        intra_cat = self.intra_linear(intra_cat)              # (B, D, N, T)
        intra_cat = intra_cat.permute(0, 3, 2, 1)            # (B, T, N, D)

        # ==================== Inter-patch attention ====================
        # unfold → (B, pn, N, D, ps) → (B*N, pn, D*ps)
        x_unfold = x.unfold(dimension=1, size=ps, step=ps)
        x_unfold = x_unfold.permute(0, 2, 1, 3, 4)          # (B, N, pn, D, ps)
        b, nvar, pn, dim, plen = x_unfold.shape
        x_inter = x_unfold.reshape(b * nvar, pn, dim * plen) # (B*N, pn, D*ps)

        x_inter = self.emb_linear(x_inter)
        x_inter = self.dropout(x_inter + self.W_pos.to(x_inter.device))

        inter_out, _ = self.inter_attention(x_inter)          # (B*N, pn, D*ps)

        # reshape back – follows original code faithfully
        inter_out = inter_out.reshape(b, nvar, pn, dim * plen)
        inter_out = inter_out.reshape(b, nvar, pn, plen, dim)
        inter_out = inter_out.reshape(b, plen * pn, nvar, dim)  # (B, T, N, D)

        # ==================== Combine + FFN ====================
        out = x + intra_cat + inter_out

        if self.batch_norm:
            out = self.norm_attn(out.reshape(b * nvar, T, D))

        out = self.dropout(out)
        out = self.ff(out) + out

        if self.batch_norm:
            out = self.norm_ffn(out).reshape(b, T, nvar, D)

        return out, None


# ===================================================================
#  AMS – Adaptive Multi-Scale layer
# ===================================================================

class AMS(nn.Module):
    """Adaptive Multi-Scale layer: multi-scale router + expert pool.

    Decomposes the input (Fourier + multi-kernel MA), selects top-K experts
    via noisy gating, dispatches samples, and combines outputs.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        d_model: int,
        d_ff: int,
        num_nodes: int,
        patch_sizes: Tuple[int, ...],
        k: int = 2,
        noisy_gating: bool = True,
        batch_norm: bool = False,
        dropout: float = 0.1,
        fourier_k: int = 3,
        decomp_kernels: Tuple[int, ...] = (4, 8, 12),
        balance_loss_coef: float = 1e-2,
        residual_connection: bool = False,
    ) -> None:
        """Build the router (decomposition and noisy top-k gating) and one expert per patch size.

        Args:
            seq_len: Input length.
            pred_len: Forecast horizon.
            d_model: Model width.
            d_ff: Feed-forward width of the experts.
            num_nodes: Number of channels.
            patch_sizes: Patch length of each expert.
            k: Experts selected per sample.
            noisy_gating: Add learned noise to the gate logits during training.
            batch_norm: Use batch normalisation in the experts.
            dropout: Dropout probability.
            fourier_k: Fourier components kept by the router's seasonal part.
            decomp_kernels: Moving-average windows of the router's trend part.
            balance_loss_coef: Weight of the load-balancing loss.
            residual_connection: Add the input to the combined expert output.
        """
        super().__init__()

        self.num_experts = len(patch_sizes)
        self.k = k
        self.noisy_gating = noisy_gating
        self.loss_coef = balance_loss_coef
        self.residual_connection = residual_connection

        # --- gating ---
        self.w_gate = nn.Linear(seq_len, self.num_experts)
        if noisy_gating:
            self.w_noise = nn.Linear(seq_len, self.num_experts)
        self.start_linear = nn.Linear(num_nodes, 1)

        self.softmax = nn.Softmax(dim=1)
        self._normal = Normal(torch.tensor(0.0), torch.tensor(1.0))

        # --- decomposition for routing ---
        self.fourier = FourierLayer(pred_len=0, k=fourier_k)
        self.decomp = SeriesDecompMulti(decomp_kernels)

        # --- experts ---
        self.experts = nn.ModuleList([
            TransformerLayer(
                seq_len=seq_len,
                d_model=d_model,
                d_ff=d_ff,
                num_nodes=num_nodes,
                patch_size=ps,
                batch_norm=batch_norm,
                dropout=dropout,
            )
            for ps in patch_sizes
        ])

    # ------------------------------------------------------------------
    #  Routing helpers
    # ------------------------------------------------------------------

    def _decompose_for_routing(self, x: torch.Tensor) -> torch.Tensor:
        """Use first feature dim + Fourier + MA to build routing input.

        Args:
            x: (B, T, N, D)
        Returns:
            route_input: (B, T, N)
        """
        x0 = x[:, :, :, 0]                                  # (B, T, N)
        _, trend = self.decomp(x0)
        seasonality, _ = self.fourier(x0)
        return x0 + seasonality + trend                       # (B, T, N)

    def _cv_squared(self, x: torch.Tensor) -> torch.Tensor:
        """Coefficient of variation squared (load-balance helper)."""
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor(0.0, device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    def _gates_to_load(self, gates: torch.Tensor) -> torch.Tensor:
        """Number of samples assigned to each expert."""
        return (gates > 0).float().sum(0)

    def _noisy_top_k_gating(
        self, x: torch.Tensor, training: bool, noise_epsilon: float = 1e-2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute sparse gate matrix.

        Args:
            x: (B, T, N)
        Returns:
            gates: (B, E) sparse
            load:  (E,) expected per-expert load (for balance loss)
        """
        x = self.start_linear(x).squeeze(-1)             # (B, T)
        clean_logits = self.w_gate(x)                     # (B, E)

        if self.noisy_gating and training:
            raw_noise = self.w_noise(x)                   # (B, E)
            noise = torch.randn_like(raw_noise) * F.softplus(raw_noise) * noise_epsilon
            logits = clean_logits + noise
        else:
            logits = clean_logits

        # top-K
        top_vals, top_idx = logits.topk(min(self.k + 1, self.num_experts), dim=1)
        top_k_logits = top_vals[:, :self.k]
        top_k_indices = top_idx[:, :self.k]

        # threshold
        threshold = top_vals[:, self.k:self.k+1] if top_vals.size(1) > self.k else top_vals[:, -1:]
        top_k_gates = self.softmax(top_k_logits)

        zeros = torch.zeros_like(logits)
        gates = zeros.scatter(1, top_k_indices, top_k_gates)

        # load
        if self.noisy_gating and self.k < self.num_experts and training:
            load = (
                self._normal.cdf((logits - threshold) / (F.softplus(raw_noise) + noise_epsilon))
            ).sum(0)
        else:
            load = self._gates_to_load(gates)

        return gates, load

    # ------------------------------------------------------------------

    def forward(
        self, x: torch.Tensor, training: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, N, D)
        Returns:
            output: (B, T, N, D)
            balance_loss: scalar
        """
        route_input = self._decompose_for_routing(x)

        gates, load = self._noisy_top_k_gating(route_input, training)

        # balance loss
        importance = gates.sum(0)
        balance_loss = self.loss_coef * (
            self._cv_squared(importance) + self._cv_squared(load)
        )

        dispatcher = SparseDispatcher(self.num_experts, gates)
        expert_inputs = dispatcher.dispatch(x)

        expert_outputs = [
            self.experts[i](expert_inputs[i])[0] for i in range(self.num_experts)
        ]

        output = dispatcher.combine(expert_outputs)

        if self.residual_connection:
            output = output + x

        return output, balance_loss
