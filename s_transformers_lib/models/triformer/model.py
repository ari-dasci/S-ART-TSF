"""Triformer model for long-sequence multivariate time series forecasting.

Paper: "Triformer: Triangular, Variable-Specific Attentions for Long Sequence
Multivariate Time Series Forecasting" (Cirstea et al., IJCAI 2022)
Reference: https://arxiv.org/abs/2204.13767
"""

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ...interfaces.base_model import BaseTransformerModel
from .config import TriformerConfig
from .attention import CustomLinear, WeightGenerator
from .encoder import TriformerLayer


class Triformer(BaseTransformerModel):
    """
    Triformer — Triangular, Variable-Specific Attention.

    * **Linear complexity** via triangular multi-resolution patch attention:
      each layer halves/reduces the sequence length, maintaining overall O(L).
    * **Variable-specific parameters** via factorized weight generation:
      distinct K/V projection matrices per variable without full-rank storage.
    * Encoder-only model — no decoder input required.

    Batch format::

        {'x': (B, seq_len, enc_in), 'y': (B, pred_len, c_out)}
    """

    def __init__(self, config: Dict[str, Any] | TriformerConfig):
        """Build the triangular patch layers and the output projections.

        Args:
            config: A :class:`TriformerConfig` or a dict of its fields.
        """
        if isinstance(config, dict):
            config = TriformerConfig(**config)

        super().__init__(config.to_dict())
        self.config_obj = config

        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.enc_in = config.enc_in
        self.c_out = config.c_out
        self.channels = config.hidden_size

        self._build_model(config)

    # ------------------------------------------------------------------ #
    #  Construction
    # ------------------------------------------------------------------ #

    def _build_model(self, c: TriformerConfig) -> None:
        """Create the input projection, one Triformer layer per patch size (each shortens the sequence) and the skip/output layers.

        Args:
            c: The configuration.
        """
        # Initial projection: (B, T, N, 1) → (B, T, N, C)
        self.start_fc = nn.Linear(1, self.channels)

        self.layers = nn.ModuleList()
        self.skip_generators = nn.ModuleList()

        cuts = c.seq_len
        for ps in c.patch_sizes:
            cuts = cuts // ps
            self.layers.append(
                TriformerLayer(
                    channels=self.channels,
                    num_nodes=c.enc_in,
                    cuts=cuts,
                    cut_size=ps,
                    num_heads=c.num_attention_heads,
                    mem_dim=c.mem_dim,
                    factorized=c.factorized,
                    dropout=c.hidden_dropout_prob,
                )
            )
            self.skip_generators.append(
                WeightGenerator(
                    in_dim=cuts * self.channels,
                    out_dim=c.skip_dim,
                    mem_dim=None,
                    num_nodes=c.enc_in,
                    factorized=False,
                    number_of_weights=1,
                )
            )

        self.custom_linear = CustomLinear(factorized=False)
        self.projections = nn.Sequential(
            nn.Linear(c.skip_dim, c.skip_dim * 2),
            nn.ReLU(),
            nn.Linear(c.skip_dim * 2, c.pred_len),
        )

        # Optional output projection when c_out != enc_in
        if c.c_out != c.enc_in:
            self.out_proj = nn.Linear(c.enc_in, c.c_out)
        else:
            self.out_proj = None

        self.use_gradient_checkpointing = c.use_gradient_checkpointing

    # ------------------------------------------------------------------ #
    #  BaseTransformerModel interface
    # ------------------------------------------------------------------ #

    def _validate_config(self) -> None:
        """Check the required keys and the size constraints.

        Raises:
            ValueError: If a key is missing, a patch size does not divide the
                remaining length, or ``hidden_size`` is not divisible by
                ``num_attention_heads``.
        """
        required = [
            "seq_len", "pred_len", "enc_in", "c_out",
            "hidden_size", "num_attention_heads", "patch_sizes",
        ]
        for key in required:
            if key not in self.config:
                raise ValueError(f"Missing required config parameter: {key}")

        cfg = self.config
        sl = cfg["seq_len"]
        for i, ps in enumerate(cfg["patch_sizes"]):
            if sl % ps != 0:
                raise ValueError(
                    f"After {i} patch layers, remaining length {sl} "
                    f"is not divisible by patch_size {ps}"
                )
            sl //= ps

        hs = cfg["hidden_size"]
        nh = cfg["num_attention_heads"]
        if hs % nh != 0:
            raise ValueError(
                f"hidden_size ({hs}) must be divisible by "
                f"num_attention_heads ({nh})"
            )

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config_obj
        return [
            ("hidden_size", c.hidden_size),
            ("num_attention_heads", c.num_attention_heads),
            ("patch_sizes", c.patch_sizes),
            ("mem_dim", c.mem_dim),
            ("factorized", c.factorized),
            ("skip_dim", c.skip_dim),
            ("dropout", c.hidden_dropout_prob),
        ]

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(self, x_enc: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            x_enc: (B, seq_len, enc_in)

        Returns:
            (B, pred_len, c_out)
        """
        # (B, T, N) → (B, T, N, 1) → (B, T, N, C)
        x = self.start_fc(x_enc.unsqueeze(-1))
        batch_size = x.size(0)

        skip: torch.Tensor | int = 0

        for layer, skip_gen in zip(self.layers, self.skip_generators):
            if self.use_gradient_checkpointing and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)

            weights, biases = skip_gen()
            # x: (B, cuts, N, C) → transpose → (B, N, cuts, C) → reshape → (B, 1, N, cuts*C)
            skip_inp = x.transpose(2, 1).reshape(batch_size, 1, self.enc_in, -1)
            skip = skip + self.custom_linear(skip_inp, weights[-1], biases[-1])

        # (B, 1, N, skip_dim) → squeeze → (B, N, skip_dim)
        x = torch.relu(skip).squeeze(1)
        # (B, N, pred_len)
        x = self.projections(x)
        # (B, pred_len, N)
        x = x.transpose(2, 1)

        if self.out_proj is not None:
            x = self.out_proj(x)

        return x

    # ------------------------------------------------------------------ #
    #  Train / Eval steps
    # ------------------------------------------------------------------ #

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """Run one optimisation step on ``batch``.

        Args:
            batch: Dict with ``x`` ``(B, seq_len, C)`` and ``y`` ``(B, pred_len, C)``.
            optimizer: Optimizer to step.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            The loss value.
        """
        x = batch["x"].float().to(device)
        y = batch["y"].float().to(device)

        outputs = self.forward(x)
        loss = loss_fn(outputs, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        return loss.item()

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        """Evaluate the model on ``batch`` without gradients.

        Args:
            batch: Dict with ``x`` and ``y``.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            ``(loss, {"mse": loss, "mae": ...})``; the ``"mse"`` entry holds the value
            of ``loss_fn``.
        """
        with torch.no_grad():
            x = batch["x"].float().to(device)
            y = batch["y"].float().to(device)

            outputs = self.forward(x)
            loss = loss_fn(outputs, y)

            metrics = {
                "mse": loss.item(),
                "mae": torch.mean(torch.abs(outputs - y)).item(),
            }

        return loss.item(), metrics
