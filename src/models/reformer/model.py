"""
Reformer: The Efficient Transformer – main model file.

Reference: https://github.com/google/trax/tree/master/trax/models/reformer
Paper:     https://arxiv.org/abs/2001.04451  (ICLR 2020)
"""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.interfaces.base_model import BaseTransformerModel
from src.models.reformer.config import ReformerConfig
from src.models.reformer.embed import DataEmbedding
from src.models.reformer.attention import LSHAttention, FullAttention
from src.models.reformer.encoder import (
    ChunkedFeedForward,
    ReversibleBlock,
    StandardBlock,
    ReformerEncoder,
)


class Reformer(BaseTransformerModel):
    """Reformer for time-series forecasting.

    Two core innovations from the paper:
      1. **LSH attention** – replaces O(L²) dot-product attention with
         O(L·log L) locality-sensitive-hashing attention.
      2. **Reversible layers** – stores activations only once instead of
         N times, drastically reducing memory.
    """

    def __init__(self, config: ReformerConfig):
        self.config = config
        self._validate_config()
        super().__init__(config)
        self._build_model()

    # ------------------------------------------------------------------ repr

    def _repr_params(self) -> List[Tuple[str, Any]]:
        c = self.config
        return [
            ('d_model', c.d_model),
            ('n_heads', c.n_heads),
            ('n_layers', c.n_layers),
            ('d_ff', c.d_ff),
            ('attn', c.attention_type),
            ('n_hashes', c.n_hashes),
            ('reversible', c.use_reversible),
            ('dropout', c.dropout),
        ]

    # --------------------------------------------------------------- config

    def _validate_config(self) -> None:
        if not isinstance(self.config, ReformerConfig):
            raise TypeError(
                f"config must be ReformerConfig, got {type(self.config)}"
            )
        self.config.validate()

    # ---------------------------------------------------------- build model

    def _build_model(self) -> None:
        c = self.config

        self.embedding = DataEmbedding(c.enc_in, c.d_model, c.dropout)

        blocks: list = []
        for _ in range(c.n_layers):
            # Attention
            if c.attention_type == 'lsh':
                attn = LSHAttention(
                    d_model=c.d_model,
                    n_heads=c.n_heads,
                    n_hashes=c.n_hashes,
                    n_buckets=c.n_buckets,
                    chunk_len=c.chunk_len,
                    n_chunks_before=c.n_chunks_before,
                    n_chunks_after=c.n_chunks_after,
                    dropout=c.attn_dropout,
                )
            else:
                attn = FullAttention(c.d_model, c.n_heads, c.attn_dropout)

            # Feed-forward
            ff = ChunkedFeedForward(
                c.d_model, c.d_ff, c.dropout, c.activation, c.ff_chunk_size,
            )

            # Block
            if c.use_reversible:
                blocks.append(
                    ReversibleBlock(attn, ff, c.d_model, c.dropout)
                )
            else:
                blocks.append(
                    StandardBlock(attn, ff, c.d_model, c.dropout)
                )

        self.encoder = ReformerEncoder(
            blocks,
            c.d_model,
            c.use_reversible,
            c.use_gradient_checkpointing,
        )

        # Output head: project features → c_out, then seq_len → pred_len
        self.projection = nn.Linear(c.d_model, c.c_out)
        self.pred_linear = nn.Linear(c.seq_len, c.pred_len)

    # -------------------------------------------------------------- forward

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_enc: (B, seq_len, enc_in)
            x_mark_enc: ignored – kept for API compatibility.
        Returns:
            (B, pred_len, c_out)
        """
        x = self.embedding(x_enc)       # (B, seq_len, d_model)
        x = self.encoder(x)             # (B, seq_len, d_model)
        x = self.projection(x)          # (B, seq_len, c_out)
        x = x.transpose(1, 2)           # (B, c_out, seq_len)
        x = self.pred_linear(x)         # (B, c_out, pred_len)
        return x.transpose(1, 2)        # (B, pred_len, c_out)

    # --------------------------------------------------------- train / eval

    def train_step(self, batch, optimizer, loss_fn, device='cpu') -> float:
        self.train()
        self.to(device)
        if len(batch) == 2:
            x_enc, y = batch
        elif len(batch) >= 3:
            x_enc, _, y = batch[0], batch[1], batch[2]
        else:
            raise ValueError(f"Unexpected batch format: {len(batch)} elements")

        x_enc = x_enc.to(device).float()
        y = y.to(device).float()

        optimizer.zero_grad()
        preds = self.forward(x_enc)
        loss = loss_fn(preds, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        optimizer.step()
        return loss.item()

    def eval_step(self, batch, loss_fn, device='cpu') -> Tuple[float, Dict[str, Any]]:
        self.eval()
        self.to(device)
        if len(batch) == 2:
            x_enc, y = batch
        elif len(batch) >= 3:
            x_enc, _, y = batch[0], batch[1], batch[2]
        else:
            raise ValueError(f"Unexpected batch format: {len(batch)} elements")

        x_enc = x_enc.to(device).float()
        y = y.to(device).float()

        with torch.no_grad():
            preds = self.forward(x_enc)
            loss = loss_fn(preds, y)

        mse = nn.MSELoss()(preds, y).item()
        mae = nn.L1Loss()(preds, y).item()
        return loss.item(), {'mse': mse, 'mae': mae}

    def get_predictions(
        self,
        x_enc: torch.Tensor,
        device: str = 'cpu',
    ) -> torch.Tensor:
        self.eval()
        self.to(device)
        x_enc = x_enc.to(device).float()
        with torch.no_grad():
            return self.forward(x_enc)
