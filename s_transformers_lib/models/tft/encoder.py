"""Variable Selection and Static Covariate Encoder for the TFT."""

import torch
import torch.nn as nn

from .embed import GatedResidualNetwork


class VariableSelectionNetwork(nn.Module):
    """
    Variable Selection Network (VSN) from the TFT paper.

    Selects relevant variables at each timestep using GRN-based
    importance weighting with optional static context.
    """

    def __init__(
        self,
        d_model: int,
        num_vars: int,
        dropout: float = 0.0,
        context_dim: int | None = None,
    ):
        """Create the GRN that weights the variables and one GRN per variable.

        Args:
            d_model: Model width of each variable embedding.
            num_vars: Number of variables.
            dropout: Dropout probability.
            context_dim: Width of the optional static context.
        """
        super().__init__()
        self.num_vars = num_vars
        self.d_model = d_model

        # GRN for computing variable selection weights
        self.weight_grn = GatedResidualNetwork(
            d_input=d_model * num_vars,
            d_hidden=d_model,
            d_output=num_vars,
            context_dim=context_dim,
            dropout=dropout,
        )

        # Per-variable GRN transforms
        self.var_grns = nn.ModuleList(
            [GatedResidualNetwork(d_model, d_model, dropout=dropout)
             for _ in range(num_vars)]
        )

    def forward(
        self,
        embedding: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            embedding: (..., d_model, num_vars) – stacked per-variable embeddings.
            context:   (..., context_dim) – optional static or global context.
        Returns:
            (..., d_model) – weighted combination of transformed embeddings.
        """
        # Flatten variable dimension
        *batch_dims, d, n = embedding.shape
        flat = embedding.reshape(*batch_dims, d * n)

        # Compute selection weights
        weights = self.weight_grn(flat, context)  # (..., num_vars)
        weights = torch.softmax(weights, dim=-1)  # (..., num_vars)

        # Transform each variable
        transformed = []
        for i in range(self.num_vars):
            transformed.append(self.var_grns[i](embedding[..., i]))
        transformed = torch.stack(transformed, dim=-1)  # (..., d_model, num_vars)

        # Weighted sum
        weights = weights.unsqueeze(-2)  # (..., 1, num_vars)
        combined = (weights * transformed).sum(dim=-1)  # (..., d_model)
        return combined


class StaticCovariateEncoder(nn.Module):
    """
    Encodes static covariates into 4 context vectors used throughout TFT:

    1. Variable selection context
    2. Static enrichment context
    3. LSTM initial hidden state
    4. LSTM initial cell state

    When ``n_static=0``, uses learnable parameters instead.
    """

    def __init__(self, d_model: int, n_static: int = 0, dropout: float = 0.0):
        """Create the static embeddings, their selection network and the context GRNs.

        Args:
            d_model: Model width.
            n_static: Number of static covariates (0 uses a learned constant context).
            dropout: Dropout probability.
        """
        super().__init__()
        self.n_static = n_static
        self.d_model = d_model

        if n_static > 0:
            self.static_embeddings = nn.ModuleList(
                [nn.Linear(1, d_model) for _ in range(n_static)]
            )
            self.static_vsn = VariableSelectionNetwork(
                d_model, n_static, dropout=dropout,
            )
        else:
            self.static_context = nn.Parameter(torch.zeros(1, d_model))
            nn.init.xavier_uniform_(self.static_context.unsqueeze(0))

        # 4 GRNs to produce the 4 context vectors
        self.context_grns = nn.ModuleList(
            [GatedResidualNetwork(d_model, d_model, dropout=dropout)
             for _ in range(4)]
        )

    def forward(
        self,
        static: torch.Tensor | None = None,
        batch_size: int = 1,
    ) -> tuple:
        """
        Args:
            static:     (B, n_static) or ``None``.
            batch_size: used when ``static is None`` to expand learnable params.
        Returns:
            (cs_vsn, cs_enrich, cs_h, cs_c) – each (B, d_model).
        """
        if self.n_static > 0 and static is not None:
            B = static.shape[0]
            embedded = []
            for i in range(self.n_static):
                embedded.append(self.static_embeddings[i](static[:, i : i + 1]))
            embedded = torch.stack(embedded, dim=-1)  # (B, d_model, n_static)
            static_vec = self.static_vsn(embedded)  # (B, d_model)
        else:
            B = batch_size
            static_vec = self.static_context.expand(B, -1)

        contexts = tuple(grn(static_vec) for grn in self.context_grns)
        return contexts  # (cs_vsn, cs_enrich, cs_h, cs_c)
