"""Tests for BaseTransformerModel.predict unified inference helper."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from src.interfaces.base_model import BaseTransformerModel
from src.models.cats import CATS, CATSConfig
from src.models.nonstationary_transformer import (
    NonstationaryTransformer,
    NonstationaryTransformerConfig,
)
from tests.test_utils import DataGenerator


class _DummyIrregularModel(BaseTransformerModel):
    """Minimal irregular-time model to validate predict() routing."""

    def __init__(self) -> None:
        super().__init__({"seq_len": 12, "pred_len": 5, "enc_in": 3})

    def _validate_config(self) -> None:
        return

    def forward(
        self,
        x: torch.Tensor,
        x_time: torch.Tensor,
        x_mask: torch.Tensor,
        pred_time: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        del x_time, x_mask, kwargs
        b = x.shape[0]
        pred_len = pred_time.shape[1]
        c = x.shape[-1]
        return torch.zeros(b, pred_len, c, device=x.device, dtype=x.dtype)

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        del batch, optimizer, loss_fn, device
        return 0.0

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        del batch, loss_fn, device
        return 0.0, {}


def test_predict_seq2seq_nonstationary() -> None:
    cfg = NonstationaryTransformerConfig(
        seq_len=96,
        label_len=48,
        pred_len=24,
        enc_in=7,
        dec_in=7,
        c_out=7,
        d_model=64,
        n_heads=4,
        e_layers=1,
        d_layers=1,
        d_ff=128,
        dropout=0.0,
        p_hidden_dims=(32, 32),
        p_hidden_layers=2,
    )
    model = NonstationaryTransformer(cfg)
    batch = DataGenerator.generate_dummy_data(
        batch_size=2,
        seq_len=96,
        label_len=48,
        pred_len=24,
        n_features=7,
        n_time_features=4,
    )

    out = model.predict(batch)
    assert out.shape == (2, 24, 7)


def test_predict_encoder_only_cats() -> None:
    cfg = CATSConfig(
        seq_len=96,
        pred_len=24,
        enc_in=7,
        c_out=7,
        patch_len=24,
        stride=24,
        d_model=64,
        n_heads=8,
        n_layers=1,
        d_ff=128,
        dropout=0.0,
        attn_dropout=0.0,
    )
    model = CATS(cfg)

    batch = {"x": torch.randn(2, 96, 7)}
    out = model.predict(batch)
    assert out.shape == (2, 24, 7)


def test_predict_irregular_format() -> None:
    model = _DummyIrregularModel()
    batch = {
        "x": torch.randn(2, 3, 12, 4),
        "x_time": torch.randn(2, 3, 12, 4),
        "x_mask": torch.ones(2, 3, 12, 4),
        "pred_time": torch.randn(2, 5),
    }
    out = model.predict(batch)
    assert out.shape == (2, 5, 4)
