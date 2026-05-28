"""Tests for BaseTransformerModel.fit high-level training API."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from src import ForecastInput, TrainingConfig
from src.interfaces.base_model import BaseTransformerModel
from src.models.nonstationary_transformer import (
    NonstationaryTransformer,
    NonstationaryTransformerConfig,
)
from tests.test_utils import DataGenerator


class _DummyFitModel(BaseTransformerModel):
    """Minimal model to validate the generic fit() loop."""

    def __init__(self) -> None:
        super().__init__({"seq_len": 12, "pred_len": 3, "enc_in": 2, "learning_rate": 1e-2})
        self.proj = nn.Linear(2, 2)

    def _validate_config(self) -> None:
        return

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        x = args[0] if args else kwargs["x"]
        return self.proj(x[:, -3:, :])

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> float:
        self.train()
        x = batch["x"].float().to(device)
        y = batch["y"].float().to(device)
        optimizer.zero_grad()
        output = self.forward(x)
        loss = loss_fn(output, y)
        loss.backward()
        optimizer.step()
        return float(loss.item())

    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu",
    ) -> Tuple[float, Dict[str, Any]]:
        self.eval()
        with torch.no_grad():
            x = batch["x"].float().to(device)
            y = batch["y"].float().to(device)
            output = self.forward(x)
            loss = loss_fn(output, y)
        return float(loss.item()), {"mse": float(loss.item())}


def test_fit_returns_self_and_tracks_history() -> None:
    model = _DummyFitModel()
    train_batch = ForecastInput(
        x=torch.randn(8, 12, 2),
        y=torch.randn(8, 3, 2),
    )

    returned = model.fit(
        train_batch,
        training=TrainingConfig(epochs=2, batch_size=4, device="cpu"),
    )

    assert returned is model
    assert "train_loss" in model.history_
    assert len(model.history_["train_loss"]) == 2


def test_fit_supports_validation_data() -> None:
    model = _DummyFitModel()
    train_batch = {"x": torch.randn(6, 12, 2), "y": torch.randn(6, 3, 2)}
    val_batch = {"x": torch.randn(4, 12, 2), "y": torch.randn(4, 3, 2)}

    model.fit(
        train_batch,
        val_data=val_batch,
        training=TrainingConfig(epochs=1, batch_size=3, device="cpu"),
    )

    assert len(model.history_["train_loss"]) == 1
    assert len(model.history_["val_loss"]) == 1


def test_fit_real_seq2seq_model_smoke() -> None:
    model = NonstationaryTransformer(
        NonstationaryTransformerConfig(
            seq_len=24,
            label_len=12,
            pred_len=6,
            enc_in=3,
            dec_in=3,
            c_out=3,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_layers=1,
            d_ff=64,
            dropout=0.0,
            p_hidden_dims=(16, 16),
            p_hidden_layers=2,
        )
    )
    batch = DataGenerator.generate_dummy_data(
        batch_size=2,
        seq_len=24,
        label_len=12,
        pred_len=6,
        n_features=3,
        n_time_features=4,
    )

    model.fit(
        batch,
        val_data=batch,
        training=TrainingConfig(epochs=1, batch_size=1, device="cpu"),
        loss_fn=nn.MSELoss(),
    )

    assert len(model.history_["train_loss"]) == 1
    assert len(model.history_["val_loss"]) == 1