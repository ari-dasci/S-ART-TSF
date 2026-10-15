"""
Temporal Fusion Transformer – main model file.

Reference: https://github.com/google-research/google-research/tree/master/tft
Paper:     https://arxiv.org/abs/1912.09363

The Temporal Fusion Transformer (TFT) combines high-performance
multi-horizon forecasting with interpretable insights.  It uses
specialised components for variable selection, static covariate
processing, LSTM-based local processing, and interpretable
self-attention for long-range dependencies.
"""

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ...interfaces.base_model import BaseTransformerModel
from .config import TFTConfig
from .embed import GatedResidualNetwork, GateAddNorm
from .attention import InterpretableMultiHeadAttention
from .encoder import VariableSelectionNetwork, StaticCovariateEncoder


class TemporalFusionTransformer(BaseTransformerModel):
    """
    Temporal Fusion Transformer (Lim et al., 2021).

    Encoder-decoder architecture with:
    - Variable selection networks for input relevance.
    - Static covariate encoders for time-invariant features.
    - LSTM encoder-decoder for local temporal processing.
    - Interpretable multi-head attention for long-range dependencies.
    - Gated residual connections throughout.
    """

    def __init__(self, config: TFTConfig):
        """Validate the configuration and build the model.

        Args:
            config: A :class:`TFTConfig`.

        Raises:
            TypeError: If ``config`` is not a :class:`TFTConfig`.
            AssertionError: If ``TFTConfig.validate()`` rejects a value.
        """
        self.config = config
        self._validate_config()
        super().__init__(config)
        self._build_model()

    # ---------------------------------------------------------------- repr

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """Return the architecture parameters shown in ``repr(model)``."""
        c = self.config
        return [
            ("d_model", c.d_model),
            ("n_heads", c.n_heads),
            ("e_layers", c.e_layers),
            ("d_mark", c.d_mark),
            ("n_static", c.n_static),
            ("dropout", c.dropout),
        ]

    # -------------------------------------------------------------- config

    def _validate_config(self) -> None:
        """Check the config type and run its own validation.

        Raises:
            TypeError: If the config is not a :class:`TFTConfig`.
            AssertionError: If ``TFTConfig.validate()`` rejects a value.
        """
        if not isinstance(self.config, TFTConfig):
            raise TypeError(
                f"config must be TFTConfig, got {type(self.config)}"
            )
        self.config.validate()

    # --------------------------------------------------------- build model

    def _build_model(self) -> None:
        """Create the per-variable embeddings, the static encoder, the variable selection networks, the LSTM encoder-decoder, the attention block and the output layer."""
        c = self.config
        n_hist_vars = c.enc_in + c.d_mark  # observed + known for history
        n_future_vars = c.d_mark  # only known for future

        # --- Input embeddings (one Linear per variable) ---
        self.obs_embeddings = nn.ModuleList(
            [nn.Linear(1, c.d_model) for _ in range(c.enc_in)]
        )
        self.known_embeddings = nn.ModuleList(
            [nn.Linear(1, c.d_model) for _ in range(c.d_mark)]
        )

        # --- Static covariate encoder ---
        self.static_encoder = StaticCovariateEncoder(
            c.d_model, c.n_static, c.dropout,
        )

        # --- Variable selection networks ---
        self.hist_vsn = VariableSelectionNetwork(
            c.d_model, n_hist_vars, c.dropout, context_dim=c.d_model,
        )
        self.future_vsn = VariableSelectionNetwork(
            c.d_model, n_future_vars, c.dropout, context_dim=c.d_model,
        )

        # --- LSTM encoder-decoder ---
        self.lstm_encoder = nn.LSTM(
            c.d_model, c.d_model, batch_first=True,
        )
        self.lstm_decoder = nn.LSTM(
            c.d_model, c.d_model, batch_first=True,
        )

        # --- Post-LSTM gating ---
        self.post_lstm_gate = GateAddNorm(c.d_model, c.dropout)

        # --- Static enrichment ---
        self.static_enrichment = GatedResidualNetwork(
            c.d_model, c.d_model, context_dim=c.d_model, dropout=c.dropout,
        )

        # --- Self-attention stacks ---
        self.self_attn_layers = nn.ModuleList(
            [InterpretableMultiHeadAttention(c.d_model, c.n_heads, c.dropout)
             for _ in range(c.e_layers)]
        )
        self.post_attn_gates = nn.ModuleList(
            [GateAddNorm(c.d_model, c.dropout) for _ in range(c.e_layers)]
        )

        # --- Position-wise feed-forward ---
        self.ff_grn = GatedResidualNetwork(
            c.d_model, c.d_model, dropout=c.dropout,
        )
        self.ff_gate = GateAddNorm(c.d_model, c.dropout)

        # --- Output projection ---
        self.output_projection = nn.Linear(c.d_model, c.c_out)

    # ------------------------------------------------------------- helpers

    def _embed_and_stack_historical(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor,
    ) -> torch.Tensor:
        """Embed observed + known historical variables and stack.

        Returns:
            (B, seq_len, d_model, n_hist_vars)
        """
        embeds = []
        for i in range(self.config.enc_in):
            embeds.append(self.obs_embeddings[i](x_enc[:, :, i : i + 1]))
        for j in range(self.config.d_mark):
            embeds.append(self.known_embeddings[j](x_mark_enc[:, :, j : j + 1]))
        return torch.stack(embeds, dim=-1)  # (B, Th, D, N+Dm)

    def _embed_and_stack_future(
        self,
        future_marks: torch.Tensor,
    ) -> torch.Tensor:
        """Embed known future variables and stack.

        Returns:
            (B, pred_len, d_model, d_mark)
        """
        embeds = []
        for j in range(self.config.d_mark):
            embeds.append(self.known_embeddings[j](future_marks[:, :, j : j + 1]))
        return torch.stack(embeds, dim=-1)  # (B, Tf, D, Dm)

    # ------------------------------------------------------------- forward

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor,
        x_dec: torch.Tensor,
        x_mark_dec: torch.Tensor,
        static: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x_enc:      (B, seq_len, enc_in)            – historical observed values.
            x_mark_enc: (B, seq_len, d_mark)            – historical time features.
            x_dec:      (B, label_len+pred_len, dec_in)  – decoder values (unused by TFT).
            x_mark_dec: (B, label_len+pred_len, d_mark)  – decoder time features.
            static:     (B, n_static) optional           – static covariates.
        Returns:
            (B, pred_len, c_out)
        """
        c = self.config
        B = x_enc.shape[0]

        # --- 1. Static covariate encoding ---
        cs_vsn, cs_enrich, cs_h, cs_c = self.static_encoder(
            static, batch_size=B,
        )

        # --- 2. Input embeddings ---
        hist_embed = self._embed_and_stack_historical(x_enc, x_mark_enc)
        future_marks = x_mark_dec[:, c.label_len :, :]
        future_embed = self._embed_and_stack_future(future_marks)

        # --- 3. Variable selection ---
        cs_vsn_t = cs_vsn.unsqueeze(1)  # (B, 1, D) for temporal broadcast
        hist_features = self.hist_vsn(hist_embed, cs_vsn_t)  # (B, Th, D)
        future_features = self.future_vsn(future_embed, cs_vsn_t)  # (B, Tf, D)

        # --- 4. LSTM sequence processing ---
        h0 = cs_h.unsqueeze(0)  # (1, B, D)
        c0 = cs_c.unsqueeze(0)  # (1, B, D)
        enc_lstm, (h_state, c_state) = self.lstm_encoder(hist_features, (h0, c0))
        dec_lstm, _ = self.lstm_decoder(future_features, (h_state, c_state))
        lstm_out = torch.cat([enc_lstm, dec_lstm], dim=1)  # (B, Th+Tf, D)

        # --- 5. Post-LSTM gating (skip = VSN outputs) ---
        input_embeds = torch.cat([hist_features, future_features], dim=1)
        temporal_features = self.post_lstm_gate(lstm_out, input_embeds)

        # --- 6. Static enrichment ---
        cs_enrich_t = cs_enrich.unsqueeze(1)  # (B, 1, D)
        enriched = self.static_enrichment(temporal_features, cs_enrich_t)

        # --- 7. Self-attention stacks ---
        for attn_layer, gate_layer in zip(
            self.self_attn_layers, self.post_attn_gates
        ):
            if self.config.use_gradient_checkpointing and self.training:
                attn_out = checkpoint(
                    attn_layer, enriched, enriched, enriched,
                    use_reentrant=False,
                )
            else:
                attn_out = attn_layer(enriched, enriched, enriched)
            enriched = gate_layer(attn_out, enriched)

        # --- 8. Position-wise feed-forward ---
        decoder_out = self.ff_grn(enriched)
        transformer_out = self.ff_gate(decoder_out, temporal_features)

        # --- 9. Output (take only the future / pred_len portion) ---
        output = transformer_out[:, -c.pred_len :, :]
        output = self.output_projection(output)  # (B, pred_len, c_out)
        return output

    # -------------------------------------------------------- train / eval

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        """
        Single training step.

        Expected batch format::

            {
                'x':      (B, seq_len, enc_in),
                'x_mark': (B, seq_len, d_mark),
                'y':      (B, pred_len, c_out),
                'y_mark': (B, label_len+pred_len, d_mark),
            }
        """
        self.train()
        self.to(device)
        c = self.config

        x = batch["x"].float().to(device)
        _xm = batch.get("x_mark")
        x_mark = _xm.float().to(device) if _xm is not None else None
        y = batch["y"].float().to(device)
        _ym = batch.get("y_mark")
        y_mark = _ym.float().to(device) if _ym is not None else None

        # Build decoder input (not used by TFT internally, but needed for API)
        y_full = batch.get("y_full")
        if y_full is not None:
            y_full = y_full.float().to(device)
        else:
            y_full = torch.cat([x[:, -c.label_len :, :], y], dim=1)
        dec_inp = torch.zeros(
            y_full.size(0), c.pred_len, y_full.size(-1), device=device,
        )
        dec_inp = torch.cat([y_full[:, : c.label_len, :], dec_inp], dim=1)

        static = batch.get("static")
        if static is not None:
            static = static.float().to(device)

        outputs = self.forward(x, x_mark, dec_inp, y_mark, static=static)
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

        The decoder input is the first ``label_len`` steps of ``y_full`` (built from
        the end of ``x`` and ``y`` when absent) followed by ``pred_len`` zeros.

        Args:
            batch: Dict with ``x``, ``y`` and optionally ``x_mark``, ``y_mark``, ``y_full``, ``static``.
            loss_fn: Loss between the forecast and ``y``.
            device: Device to run on.

        Returns:
            ``(loss, {"mse": loss, "mae": ...})``; the ``"mse"`` entry holds the value
            of ``loss_fn``.
        """
        self.eval()
        self.to(device)
        c = self.config

        with torch.no_grad():
            x = batch["x"].float().to(device)
            _xm = batch.get("x_mark")
            x_mark = _xm.float().to(device) if _xm is not None else None
            y = batch["y"].float().to(device)
            _ym = batch.get("y_mark")
            y_mark = _ym.float().to(device) if _ym is not None else None

            y_full = batch.get("y_full")
            if y_full is not None:
                y_full = y_full.float().to(device)
            else:
                y_full = torch.cat([x[:, -c.label_len :, :], y], dim=1)
            dec_inp = torch.zeros(
                y_full.size(0), c.pred_len, y_full.size(-1), device=device,
            )
            dec_inp = torch.cat([y_full[:, : c.label_len, :], dec_inp], dim=1)

            static = batch.get("static")
            if static is not None:
                static = static.float().to(device)

            outputs = self.forward(x, x_mark, dec_inp, y_mark, static=static)
            loss = loss_fn(outputs, y)
            metrics = {
                "mse": loss.item(),
                "mae": torch.mean(torch.abs(outputs - y)).item(),
            }
        return loss.item(), metrics
