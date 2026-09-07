"""Tests for BaseTransformerModel.fit high-level training API."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from s_transformers_lib import ForecastInput, TrainingConfig
from s_transformers_lib.interfaces.base_model import BaseTransformerModel
from s_transformers_lib.models.nonstationary_transformer import (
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


# ---------------------------------------------------------------------------
# Regression tests: canonical dict {x, y} accepted by previously-broken models
# ---------------------------------------------------------------------------

import pytest

_B, _T, _C, _P = 2, 48, 7, 12  # batch, seq_len, channels, pred_len
_SIMPLE_BATCH = {
    "x": torch.randn(_B, _T, _C),
    "y": torch.randn(_B, _P, _C),
}
_TRAINING = TrainingConfig(epochs=1, batch_size=None, device="cpu")


def test_fit_patchtst_canonical_dict() -> None:
    from s_transformers_lib.models.patchtst import PatchTST, PatchTSTConfig
    m = PatchTST(PatchTSTConfig(seq_len=_T, pred_len=_P, enc_in=_C, c_out=_C))
    m.fit(_SIMPLE_BATCH, training=_TRAINING)
    assert len(m.history_["train_loss"]) == 1


def test_fit_reformer_canonical_dict() -> None:
    from s_transformers_lib.models.reformer import Reformer, ReformerConfig
    m = Reformer(ReformerConfig(seq_len=_T, pred_len=_P, enc_in=_C, c_out=_C))
    m.fit(_SIMPLE_BATCH, training=_TRAINING)
    assert len(m.history_["train_loss"]) == 1


def test_fit_crossformer_canonical_dict() -> None:
    from s_transformers_lib.models.crossformer import Crossformer, CrossformerConfig
    m = Crossformer(CrossformerConfig(seq_len=_T, pred_len=_P, enc_in=_C))
    m.fit(_SIMPLE_BATCH, training=_TRAINING)
    assert len(m.history_["train_loss"]) == 1


def test_fit_fedformer_canonical_dict() -> None:
    from s_transformers_lib.models.fedformer import FEDformer, FEDformerConfig
    m = FEDformer(FEDformerConfig(seq_len=_T, pred_len=_P, enc_in=_C, c_out=_C, label_len=8))
    m.fit(_SIMPLE_BATCH, training=_TRAINING)
    assert len(m.history_["train_loss"]) == 1


def test_fit_fedformer_with_x_mark() -> None:
    from s_transformers_lib.models.fedformer import FEDformer, FEDformerConfig
    batch = {**_SIMPLE_BATCH, "x_mark": torch.randn(_B, _T, 4)}
    m = FEDformer(FEDformerConfig(seq_len=_T, pred_len=_P, enc_in=_C, c_out=_C, label_len=8))
    m.fit(batch, training=_TRAINING)
    assert len(m.history_["train_loss"]) == 1


def test_fit_pyraformer_canonical_dict() -> None:
    from s_transformers_lib.models.pyraformer import Pyraformer, PyraformerConfig
    m = Pyraformer(PyraformerConfig(seq_len=_T, pred_len=_P, enc_in=_C, c_out=_C, decoder_type="FC"))
    m.fit(_SIMPLE_BATCH, training=_TRAINING)
    assert len(m.history_["train_loss"]) == 1


def test_fit_tpatchgnn_canonical_dict() -> None:
    """tpatchgnn with n_patches=1 should accept standard (B, T, N) input."""
    from s_transformers_lib.models.tpatchgnn import tPatchGNN, tPatchGNNConfig
    m = tPatchGNN(tPatchGNNConfig(seq_len=_T, pred_len=_P, enc_in=_C, c_out=_C, n_patches=1))
    m.fit(_SIMPLE_BATCH, training=_TRAINING)
    assert len(m.history_["train_loss"]) == 1