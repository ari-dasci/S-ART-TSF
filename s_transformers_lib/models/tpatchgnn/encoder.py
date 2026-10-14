"""Encoder components for t-PatchGNN."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .embed import LearnableTimeEncoding, PositionalEncoding
from .attention import GraphConv, TimeAdaptiveGSLLayer


class TTCN(nn.Module):
    """
    Time-adaptive Temporal Convolution Network.

    Reduces irregular-length patch observations ``(BNM, L, F)`` to
    fixed-size patch representations ``(BNM, ttcn_dim)`` using learned,
    input-dependent filters with mask-aware normalisation.
    """

    def __init__(self, input_dim: int, ttcn_dim: int):
        """Create the network that generates the input-dependent filters.

        Args:
            input_dim: Features per observation.
            ttcn_dim: Width of each patch representation.
        """
        super().__init__()
        self.ttcn_dim = ttcn_dim
        self.filter_generator = nn.Sequential(
            nn.Linear(input_dim, ttcn_dim, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(ttcn_dim, ttcn_dim, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(ttcn_dim, input_dim * ttcn_dim, bias=True),
        )
        self.bias = nn.Parameter(torch.randn(1, ttcn_dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (BNM, L, F) input features (values + time encoding).
            mask: (BNM, L, 1) binary mask.
        Returns:
            (BNM, ttcn_dim) patch-level representations.
        """
        BNM, L, F_in = x.shape
        # Generate input-dependent filters
        filters = self.filter_generator(x)  # (BNM, L, F_in * ttcn_dim)
        # Mask: observed → keep, unobserved → −∞
        filters = filters * mask + (1 - mask) * (-1e8)
        # Normalize over sequence dimension
        filters = F.softmax(filters, dim=1)  # (BNM, L, F_in * ttcn_dim)
        filters = filters.view(BNM, L, self.ttcn_dim, F_in)
        # Weighted aggregation over sequence and features
        x_broad = x.unsqueeze(2).expand_as(filters)  # (BNM, L, ttcn_dim, F_in)
        out = (x_broad * filters).sum(dim=1).sum(dim=-1)  # (BNM, ttcn_dim)
        return torch.relu(out + self.bias)


class tPatchGNNEncoder(nn.Module):
    """
    t-PatchGNN encoder: TTCN + stacked (Transformer + GCN) layers.
    """

    def __init__(
        self,
        enc_in: int,
        n_patches: int,
        d_model: int,
        te_dim: int,
        node_dim: int,
        n_heads: int,
        tf_layers: int,
        n_layers: int,
        hop: int,
        outlayer: str,
        dropout: float,
        use_gradient_checkpointing: bool = False,
    ):
        """Build the time encoding, the TTCN patch encoder, the transformer and graph layers and the output layer.

        Args:
            enc_in: Number of variables (graph nodes).
            n_patches: Patches per series.
            d_model: Model width.
            te_dim: Width of the learnable time encoding.
            node_dim: Width of the node embeddings for graph learning.
            n_heads: Attention heads of the intra-series transformer.
            tf_layers: Transformer layers per block.
            n_layers: Number of (transformer + graph) blocks.
            hop: Graph diffusion order.
            outlayer: Temporal aggregation, ``"Linear"`` or ``"CNN"``.
            dropout: Dropout probability.
            use_gradient_checkpointing: Recompute the blocks in the backward pass.
        """
        super().__init__()
        self.enc_in = enc_in
        self.n_patches = n_patches
        self.d_model = d_model
        self.n_layers = n_layers
        self.outlayer = outlayer
        self.use_gradient_checkpointing = use_gradient_checkpointing

        ttcn_dim = d_model - 1  # +1 for mask indicator → d_model

        # --- Time encoding ---
        self.time_encoding = LearnableTimeEncoding(te_dim)

        # --- TTCN ---
        input_dim = 1 + te_dim  # value + time encoding
        self.ttcn = TTCN(input_dim, ttcn_dim)

        # --- Positional encoding ---
        self.pos_encoding = PositionalEncoding(d_model)

        # --- Transformer layers (temporal modelling per variable) ---
        self.transformer_layers = nn.ModuleList()
        for _ in range(n_layers):
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
            )
            self.transformer_layers.append(
                nn.TransformerEncoder(encoder_layer, num_layers=tf_layers)
            )

        # --- Graph components (spatial modelling across variables) ---
        self.nodevec1 = nn.Parameter(torch.randn(enc_in, node_dim))
        self.nodevec2 = nn.Parameter(torch.randn(node_dim, enc_in))

        self.gsl_layers = nn.ModuleList(
            [TimeAdaptiveGSLLayer(node_dim, d_model) for _ in range(n_layers)]
        )
        self.gconv_layers = nn.ModuleList(
            [
                GraphConv(d_model, d_model, dropout, support_len=1, order=hop)
                for _ in range(n_layers)
            ]
        )

        # --- Output aggregation ---
        enc_dim = d_model
        if outlayer == "Linear":
            self.temporal_agg = nn.Linear(d_model * n_patches, enc_dim)
        elif outlayer == "CNN":
            self.temporal_agg = nn.Conv1d(d_model, enc_dim, kernel_size=n_patches)

    def forward(
        self,
        x: torch.Tensor,
        x_time: torch.Tensor,
        x_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, M, L, N) patched observation values.
            x_time: (B, M, L, N) timestamps per observation.
            x_mask: (B, M, L, N) binary mask.
        Returns:
            (B, N, d_model) encoded representations.
        """
        B, M, L, N = x.shape

        # Reshape to per-variable-per-patch tokens: (B*N*M, L, 1)
        x_flat = x.permute(0, 3, 1, 2).reshape(B * N * M, L, 1)
        t_flat = x_time.permute(0, 3, 1, 2).reshape(B * N * M, L, 1)
        m_flat = x_mask.permute(0, 3, 1, 2).reshape(B * N * M, L, 1)

        # Time encoding
        te = self.time_encoding(t_flat)  # (BNM, L, te_dim)
        x_in = torch.cat([x_flat, te], dim=-1)  # (BNM, L, 1 + te_dim)

        # TTCN: reduce each patch to a vector
        patch_repr = self.ttcn(x_in, m_flat)  # (BNM, ttcn_dim)

        # Concat mask indicator (whether patch has any observations)
        mask_patch = (m_flat.sum(dim=1) > 0).float()  # (BNM, 1)
        patch_repr = torch.cat([patch_repr, mask_patch], dim=-1)  # (BNM, d_model)

        # Reshape to (B, N, M, d_model)
        x_seq = patch_repr.view(B, N, M, self.d_model)

        # Iterative Transformer + GCN layers
        for layer_idx in range(self.n_layers):
            if layer_idx > 0:
                x_last = x_seq.clone()

            # --- Transformer (temporal modelling per variable) ---
            x_tf = x_seq.reshape(B * N, M, self.d_model)
            x_tf = self.pos_encoding(x_tf)

            if self.use_gradient_checkpointing and self.training:
                x_tf = checkpoint(
                    self.transformer_layers[layer_idx],
                    x_tf,
                    use_reentrant=False,
                )
            else:
                x_tf = self.transformer_layers[layer_idx](x_tf)

            x_seq = x_tf.view(B, N, M, self.d_model)

            # --- GCN (spatial modelling across variables) ---
            adp = self.gsl_layers[layer_idx](
                x_seq, self.nodevec1, self.nodevec2
            )  # (B, M, N, N)

            x_gcn = x_seq.permute(0, 3, 1, 2)  # (B, D, N, M)
            x_gcn = self.gconv_layers[layer_idx](x_gcn, [adp])  # (B, D, N, M)
            x_seq = x_gcn.permute(0, 2, 3, 1)  # (B, N, M, D)

            # Residual connection (from layer > 0)
            if layer_idx > 0:
                x_seq = x_last + x_seq

        # --- Output aggregation ---
        if self.outlayer == "CNN":
            x_out = x_seq.reshape(B * N, M, self.d_model).permute(0, 2, 1)
            x_out = self.temporal_agg(x_out).squeeze(-1)  # (BN, D)
            x_out = x_out.view(B, N, self.d_model)
        else:  # Linear
            x_out = x_seq.reshape(B, N, M * self.d_model)
            x_out = self.temporal_agg(x_out)  # (B, N, D)

        return x_out
