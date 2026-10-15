"""Tests for the canonical predict() API across all registered models."""

from __future__ import annotations

import inspect
from typing import Any, Dict, Tuple

import pytest
import torch
import torch.nn as nn

from s_transformers_lib import ForecastInput, ForecastOutput, create_model
from s_transformers_lib.interfaces.base_model import BaseTransformerModel
from s_transformers_lib.models.registry import get_config_class, list_models


class _DummyQuantileModel(BaseTransformerModel):
    """Minimal flexible model to validate quantile output normalization."""

    def __init__(self) -> None:
        super().__init__({"seq_len": 8, "pred_len": 3, "enc_in": 2})

    def _validate_config(self) -> None:
        return

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x_enc = kwargs["x_enc"]
        point = torch.zeros(x_enc.size(0), 3, x_enc.size(-1), device=x_enc.device)
        quantiles = torch.zeros(x_enc.size(0), 3, 3, x_enc.size(-1), device=x_enc.device)
        if kwargs.get("return_quantiles", False):
            return point, quantiles
        return point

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


def test_predict_normalizes_quantile_outputs() -> None:
    model = _DummyQuantileModel()
    out = model.predict(ForecastInput(x=torch.randn(2, 8, 2), return_quantiles=True))

    assert out.prediction.shape == (2, 3, 2)
    assert out.quantiles is not None
    assert out.quantiles.shape == (2, 3, 3, 2)


def _small_config_kwargs() -> dict[str, Any]:
    """Return compact config values shared across model families."""
    return {
        "seq_len": 24,
        "label_len": 12,
        "pred_len": 6,
        "enc_in": 3,
        "dec_in": 3,
        "c_out": 3,
        "d_model": 32,
        "d_inner": 64,
        "d_ff": 64,
        "n_heads": 4,
        "n_head": 2,
        "e_layers": 1,
        "d_layers": 1,
        "n_layers": 1,
        "n_layer": 1,
        "n_embd_per_head": 8,
        "d_ff_multiple_of": 16,
        "dropout": 0.0,
        "n_time_features": 4,
        "d_mark": 4,
        "n_static": 0,
        "patch_len": 4,
        "stride": 2,
        "input_patch_size": 4,
        "input_patch_stride": 2,
        "output_patch_size": 2,
        "max_output_patches": 8,
        "n_patches": 2,
        "te_dim": 6,
        "node_dim": 4,
        "tf_layers": 1,
        "hop": 1,
        "scales": [2, 1],
        "scale_factor": 2,
        "lags_seq": (1, 2),
        "quantiles": (0.1, 0.5, 0.9),
    }


def _build_model(model_name: str) -> BaseTransformerModel:
    cfg_cls = get_config_class(model_name)

    # Some models have strict internal constraints where compact generic
    # overrides are not always valid. Fall back to defaults or custom-safe
    # overrides for those cases.
    if model_name == "deformable_tst":
        return create_model(model_name, cfg_cls())
    if model_name == "multipatchformer":
        return create_model(model_name, cfg_cls(pred_len=8))
    if model_name == "pathformer":
        return create_model(model_name, cfg_cls(seq_len=96, pred_len=24))
    if model_name in {"lag_llama", "chronos2"}:
        # Pretrained wrappers: the architecture must match the checkpoint, so
        # the compact generic overrides cannot be applied.
        return create_model(model_name, cfg_cls(pred_len=6))

    sig = inspect.signature(cfg_cls)
    kwargs_pool = _small_config_kwargs()

    accepted: dict[str, Any] = {}
    for key, value in kwargs_pool.items():
        if key in sig.parameters:
            accepted[key] = value

    config = cfg_cls(**accepted)
    return create_model(model_name, config)


def _build_predict_input(model_name: str, model: BaseTransformerModel) -> ForecastInput:
    cfg = getattr(model, "config_obj", model.config)
    bsz = 2
    seq_len = int(getattr(cfg, "seq_len", 24))
    pred_len = int(getattr(cfg, "pred_len", 6))
    label_len = int(getattr(cfg, "label_len", 12))
    enc_in = int(getattr(cfg, "enc_in", getattr(cfg, "c_out", 3)))
    n_time = int(getattr(cfg, "n_time_features", getattr(cfg, "d_mark", 4)))

    if model_name == "tpatchgnn":
        n_patches = int(getattr(cfg, "n_patches", 2))
        return ForecastInput(
            x=torch.randn(bsz, n_patches, seq_len, enc_in),
            x_time=torch.rand(bsz, n_patches, seq_len, enc_in),
            x_mask=torch.ones(bsz, n_patches, seq_len, enc_in),
            pred_time=torch.rand(bsz, pred_len),
        )

    x = torch.randn(bsz, seq_len, enc_in)


    if model_name in {"contiformer", "contiformer_fast"}:
        t = torch.linspace(0, 1, seq_len).unsqueeze(0).expand(bsz, -1)
        return ForecastInput(x=x, t=t)

    if model_name == "timexer":
        return ForecastInput(x=x, x_mark=torch.randn(bsz, seq_len, n_time))

    y_mark_len = label_len + pred_len
    static = None
    if model_name == "tft" and getattr(cfg, "n_static", 0) > 0:
        static = torch.randn(bsz, int(getattr(cfg, "n_static", 0)))

    return ForecastInput(
        x=x,
        x_mark=torch.randn(bsz, seq_len, n_time),
        y_mark=torch.randn(bsz, y_mark_len, n_time),
        static=static,
    )


def _model_params() -> list:
    """All models; the pretrained ones carry the ``pretrained_weights`` marker."""
    from s_transformers_lib import capabilities  # noqa: PLC0415

    return [
        pytest.param(name, marks=pytest.mark.pretrained_weights)
        if capabilities(name).is_pretrained_zeroshot else name
        for name in list_models()
    ]


@pytest.mark.parametrize("model_name", _model_params())
def test_predict_all_canonical_models(model_name: str) -> None:
    from s_transformers_lib import capabilities, check_availability  # noqa: PLC0415

    if capabilities(model_name).is_pretrained_zeroshot:
        # A pretrained wrapper can only run where its package, Python version
        # and weights are present; say exactly what is missing instead of failing.
        # (A documented known issue is about forecast quality, not about the
        # predict() contract tested here, so it does not skip the test.)
        availability = check_availability(model_name)
        blocking = [r for r in availability.reasons if not r.startswith("known issue")]
        if blocking:
            pytest.skip(f"{model_name} cannot run here: {'; '.join(blocking)}")
    model = _build_model(model_name)
    model.eval()

    inputs = _build_predict_input(model_name, model)
    out = model.predict(inputs)

    assert isinstance(out, ForecastOutput), f"{model_name}: predict() must return ForecastOutput"
    assert torch.is_tensor(out.prediction), f"{model_name}: prediction must be a tensor"
    assert out.prediction.shape[0] == inputs.batch_size, f"{model_name}: wrong batch dimension"

    pred_len = int(getattr(getattr(model, "config_obj", model.config), "pred_len", 0))
    if pred_len > 0 and out.prediction.ndim >= 2:
        assert out.prediction.shape[1] == pred_len, (
            f"{model_name}: expected pred_len={pred_len}, got {out.prediction.shape[1]}"
        )
