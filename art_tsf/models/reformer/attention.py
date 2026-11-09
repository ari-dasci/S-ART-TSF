"""Attention mechanisms for the Reformer model.

Implements:
  - LSHAttention  – O(L·log L) Locality-Sensitive Hashing attention
  - FullAttention – O(L²) standard multi-head attention (fallback)
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ helpers


def _look_adjacent(
    x: torch.Tensor,
    n_before: int,
    n_after: int,
) -> torch.Tensor:
    """Extend each chunk with content from adjacent chunks (circular).

    Args:
        x: (..., n_chunks, chunk_len, d) – at least 3-D.
        n_before: number of previous chunks to include.
        n_after:  number of following chunks to include.

    Returns:
        (..., n_chunks, (1 + n_before + n_after) * chunk_len, d)
    """
    if n_before == 0 and n_after == 0:
        return x

    chunks = []
    for i in range(-n_before, n_after + 1):
        if i == 0:
            chunks.append(x)
        else:
            chunks.append(torch.roll(x, shifts=-i, dims=-3))
    return torch.cat(chunks, dim=-2)


def _hash_vectors(
    vecs: torch.Tensor,
    n_buckets: int,
    n_hashes: int,
) -> torch.Tensor:
    """Hash vectors into buckets using random rotations (LSH).

    Uses the scheme from *Practical and Optimal LSH for Angular Distance*
    (Andoni et al., 2015): project onto random hyperplanes and use
    ``argmax([r; -r])`` as the bucket ID.

    Args:
        vecs: (BH, L, d_k)
        n_buckets: even integer – number of hash buckets.
        n_hashes:  number of independent hashing rounds.

    Returns:
        (BH, n_hashes, L)  integer bucket IDs in ``[0, n_buckets)``.
    """
    BH, L, d_k = vecs.shape

    # Random rotation matrix shared across BH – (1, d_k, n_hashes * n_buckets//2)
    rot = torch.randn(
        1, d_k, n_hashes * (n_buckets // 2),
        device=vecs.device,
        dtype=vecs.dtype,
    )

    # (BH, L, n_hashes * n_buckets//2)
    rotated = torch.bmm(vecs, rot.expand(BH, -1, -1))

    # → (BH, L, n_hashes, n_buckets//2)
    rotated = rotated.view(BH, L, n_hashes, n_buckets // 2)

    # Concatenate with negation → (BH, L, n_hashes, n_buckets)
    rotated = torch.cat([rotated, -rotated], dim=-1)

    # argmax → bucket ID  (BH, L, n_hashes) → transpose → (BH, n_hashes, L)
    return rotated.argmax(dim=-1).transpose(1, 2)


# -------------------------------------------------------------- LSH Attention


class LSHAttention(nn.Module):
    """Locality-Sensitive Hashing Self-Attention.

    Core innovation of the Reformer paper.  Complexity: O(L · log L).

    Algorithm:
      1. Project input to Q (=K, shared) and V.
      2. Hash Q vectors into buckets using random rotations.
      3. Sort by bucket, attend within fixed-size chunks.
      4. Undo the sort; combine multiple hashing rounds via logsumexp
         weighting.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_hashes: int = 4,
        n_buckets: Optional[int] = None,
        chunk_len: int = 32,
        n_chunks_before: int = 1,
        n_chunks_after: int = 0,
        dropout: float = 0.0,
    ):
        """Create the shared query/key projection, the value and output projections.

        Args:
            d_model: Model width (divisible by ``n_heads``).
            n_heads: Number of heads.
            n_hashes: Rounds of locality-sensitive hashing.
            n_buckets: Hash buckets; ``None`` picks ``max(2, 2 * (L // chunk_len))``.
            chunk_len: Length of the chunks attention is computed in.
            n_chunks_before: Neighbouring chunks attended to on the left.
            n_chunks_after: Neighbouring chunks attended to on the right.
            dropout: Dropout on the attention weights.
        """
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.n_hashes = n_hashes
        self.n_buckets = n_buckets
        self.chunk_len = chunk_len
        self.n_chunks_before = n_chunks_before
        self.n_chunks_after = n_chunks_after

        # Shared Q/K projection (key innovation)
        self.W_qk = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    # ---- helpers --------------------------------------------------------

    def _auto_n_buckets(self, seq_len: int) -> int:
        """Determine bucket count from sequence length."""
        if self.n_buckets is not None:
            return self.n_buckets
        n = max(1, seq_len // self.chunk_len)
        # must be even and >= 2
        return max(2, 2 * n)

    # ---- forward --------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            (B, L, d_model)
        """
        B, L, D = x.shape
        H, d_k = self.n_heads, self.d_k

        # --- project & split heads ---
        qk = self.W_qk(x).view(B, L, H, d_k).permute(0, 2, 1, 3)  # (B,H,L,dk)
        v = self.W_v(x).view(B, L, H, d_k).permute(0, 2, 1, 3)

        # Length-normalise (Q=K → avoids trivially large self-dot-product)
        qk = F.normalize(qk, p=2, dim=-1)

        # --- pad to chunk_len multiple ---
        n_buckets = self._auto_n_buckets(L)
        chunk_len = min(self.chunk_len, L)
        pad_len = (chunk_len - L % chunk_len) % chunk_len
        L_pad = L + pad_len
        if pad_len > 0:
            qk = F.pad(qk, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))

        # Merge B*H for efficient batched ops
        BH = B * H
        qk_flat = qk.reshape(BH, L_pad, d_k)
        v_flat = v.reshape(BH, L_pad, d_k)

        # --- hash ---
        buckets = _hash_vectors(qk_flat, n_buckets, self.n_hashes)  # (BH, n_hashes, L_pad)

        # Offset bucket IDs per hash round so they don't collide
        offsets = (
            torch.arange(self.n_hashes, device=x.device) * n_buckets
        ).view(1, -1, 1)
        buckets = buckets + offsets

        # Flatten hash rounds → (BH, total_len)
        total_len = self.n_hashes * L_pad
        buckets_f = buckets.reshape(BH, total_len)

        # Position ticker
        ticker = torch.arange(total_len, device=x.device).unsqueeze(0).expand(BH, -1)

        # Sort key: bucket-major, position-minor
        sort_key = (L_pad * buckets_f + (ticker % L_pad)).detach()

        _, sort_idx = sort_key.sort(dim=-1)   # (BH, total_len)
        _, undo_idx = sort_idx.sort(dim=-1)   # (BH, total_len)

        # Original positions in sorted order
        st = sort_idx % L_pad  # (BH, total_len)

        # --- gather sorted Q, V ---
        st_d = st.unsqueeze(-1).expand(-1, -1, d_k)
        sq = torch.gather(qk_flat, 1, st_d)  # (BH, total_len, dk)
        sv = torch.gather(v_flat, 1, st_d)

        # --- chunk ---
        n_chunks = total_len // chunk_len
        sq = sq.reshape(BH, n_chunks, chunk_len, d_k)
        sv = sv.reshape(BH, n_chunks, chunk_len, d_k)
        st_c = st.reshape(BH, n_chunks, chunk_len)

        # Extend keys/values with adjacent chunks
        sk = _look_adjacent(sq, self.n_chunks_before, self.n_chunks_after)
        sv_adj = _look_adjacent(sv, self.n_chunks_before, self.n_chunks_after)
        st_adj = _look_adjacent(
            st_c.unsqueeze(-1), self.n_chunks_before, self.n_chunks_after,
        ).squeeze(-1)  # (BH, n_chunks, kv_len)

        # --- attention scores ---
        dots = torch.matmul(sq, sk.transpose(-1, -2)) / math.sqrt(d_k)
        # (BH, n_chunks, chunk_len, kv_len)

        # Mask self-attention (Q=K ⇒ trivially large self-match)
        q_pos = st_c.unsqueeze(-1)    # (BH, n_chunks, chunk_len, 1)
        kv_pos = st_adj.unsqueeze(-2)  # (BH, n_chunks, 1, kv_len)
        dots = dots.masked_fill(q_pos == kv_pos, -1e5)

        # Mask padding
        if pad_len > 0:
            dots = dots.masked_fill(kv_pos >= L, -1e9)

        # Softmax (keep logsumexp for multi-hash merging)
        dots_lse = torch.logsumexp(dots, dim=-1, keepdim=True)
        attn_w = torch.exp(dots - dots_lse)
        attn_w = self.dropout(attn_w)

        # Weighted sum
        so = torch.matmul(attn_w, sv_adj)  # (BH, n_chunks, chunk_len, dk)

        # --- flatten & undo sort ---
        so = so.reshape(BH, total_len, d_k)
        dots_lse = dots_lse.reshape(BH, total_len)

        undo_d = undo_idx.unsqueeze(-1).expand(-1, -1, d_k)
        o = torch.gather(so, 1, undo_d)
        logits = torch.gather(dots_lse, 1, undo_idx)

        # --- combine hash rounds ---
        if self.n_hashes > 1:
            o = o.reshape(BH, self.n_hashes, L_pad, d_k)
            logits = logits.reshape(BH, self.n_hashes, L_pad, 1)
            probs = torch.exp(logits - torch.logsumexp(logits, dim=1, keepdim=True))
            o = (o * probs).sum(dim=1)  # (BH, L_pad, dk)
        else:
            o = o.reshape(BH, L_pad, d_k)

        # --- remove padding & merge heads ---
        if pad_len > 0:
            o = o[:, :L, :]
        o = o.reshape(B, H, L, d_k).permute(0, 2, 1, 3).reshape(B, L, D)
        return self.W_o(o)


# ---------------------------------------------------------- Full Attention


class FullAttention(nn.Module):
    """Standard multi-head self-attention via ``scaled_dot_product_attention``."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        """Create the bias-free Q, K, V and output projections.

        Args:
            d_model: Model width (divisible by ``n_heads``).
            n_heads: Number of heads.
            dropout: Attention dropout, used only in training mode.
        """
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout_p = dropout

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Standard multi-head self-attention.

        Args:
            x: Input ``(B, L, d_model)``.
            attn_mask: Optional mask for ``scaled_dot_product_attention``.

        Returns:
            Tensor ``(B, L, d_model)``.
        """
        B, L, D = x.shape
        H, d_k = self.n_heads, self.d_k

        q = self.W_q(x).view(B, L, H, d_k).transpose(1, 2)
        k = self.W_k(x).view(B, L, H, d_k).transpose(1, 2)
        v = self.W_v(x).view(B, L, H, d_k).transpose(1, 2)

        dp = self.dropout_p if self.training else 0.0
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)

        o = o.transpose(1, 2).reshape(B, L, D)
        return self.W_o(o)
