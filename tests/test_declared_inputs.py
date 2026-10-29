"""Every model runs with exactly the inputs its capability record declares.

The capability records (``ModelCapabilities`` in each model's ``config.py``) are
written by hand. ``test_capabilities_consistency`` checks that the cache matches
them, but not that they describe the model correctly. This module closes that
gap: the inputs of each model are built **only** from its declared record
(time marks if ``requires_time_marks``, the patched irregular layout if
``requires_irregular_times``, one channel if ``supports_univariate``, several if
``supports_regular_mts``), with no per-model input code, and the model must then
train for one epoch (if it is trained from scratch) and forecast with them.

A record that understates what a model needs (for example a missing
``requires_time_marks``) makes the model fail here, and a record that claims a
layout the model cannot run (univariate or multivariate) fails too. That is what
an agent relies on when it builds a call from the record alone.

The model *sizes* still come from small per-model configs (the same ones as
``test_predict_api``), since some architectures have strict size constraints;
only the inputs are derived from the declaration.
"""

from __future__ import annotations

import dataclasses
import inspect
from typing import Any

import pytest
import torch

from s_transformers_lib import ForecastInput, TrainingConfig, capabilities, create_model
from s_transformers_lib.interfaces.base_model import BaseTransformerModel
from s_transformers_lib.interfaces.capabilities import ModelCapabilities
from s_transformers_lib.models.registry import get_config_class, list_models
from tests.test_predict_api import _small_config_kwargs

# Batch size and the channel count used for the multivariate layout.
_BATCH = 4
_MULTI_CHANNELS = 3


def _build_model(name: str, n_channels: int) -> BaseTransformerModel:
    """Build a small instance of ``name`` sized for ``n_channels`` series.

    Args:
        name: Canonical model key.
        n_channels: Number of input and output channels.

    Returns:
        The model, on CPU.
    """
    cfg_cls = get_config_class(name)
    channels = {"enc_in": n_channels, "dec_in": n_channels, "c_out": n_channels}
    accepted = set(inspect.signature(cfg_cls).parameters)
    # Size constraints of a few architectures (as in test_predict_api); the
    # pretrained wrappers must keep the architecture of their checkpoint.
    if name == "deformable_tst":
        overrides: dict[str, Any] = {}
    elif name == "multipatchformer":
        overrides = {"pred_len": 8}
    elif name == "pathformer":
        overrides = {"seq_len": 96, "pred_len": 24}
    elif capabilities(name).is_pretrained_zeroshot:
        overrides = {"pred_len": 6}
    else:
        overrides = _small_config_kwargs()
    overrides.update(channels)
    config = cfg_cls(**{k: v for k, v in overrides.items() if k in accepted})
    return create_model(name, config)


def _config_value(model: BaseTransformerModel, *names: str, default: int) -> int:
    """Return the first of ``names`` set on the model's config, else ``default``."""
    cfg = getattr(model, "config_obj", model.config)
    for name in names:
        value = getattr(cfg, name, None)
        if value is not None:
            return int(value)
    return default


def _declared_inputs(caps: ModelCapabilities, model: BaseTransformerModel, n_channels: int) -> ForecastInput:
    """Build a training batch from the declared capability record only.

    Args:
        caps: The model's declared capabilities.
        model: The model (read for its configured lengths).
        n_channels: Number of channels.

    Returns:
        A :class:`ForecastInput` with ``x`` and ``y``, plus time marks when the
        record requires them, or the irregular patched layout when it requires
        irregular times.
    """
    seq_len = _config_value(model, "seq_len", "context_length", default=24)
    pred_len = _config_value(model, "pred_len", "prediction_length", default=6)
    label_len = _config_value(model, "label_len", default=0)
    n_time = _config_value(model, "n_time_features", "d_mark", default=4)
    y = torch.randn(_BATCH, pred_len, n_channels)

    if caps.requires_irregular_times:
        # The irregular family's layout: (batch, patches, points per patch, channels).
        n_patches = _config_value(model, "n_patches", default=2)
        shape = (_BATCH, n_patches, seq_len, n_channels)
        return ForecastInput(
            x=torch.randn(*shape),
            y=y,
            x_time=torch.rand(*shape),
            x_mask=torch.ones(*shape),
            pred_time=torch.rand(_BATCH, pred_len),
        )

    fields: dict[str, Any] = {"x": torch.randn(_BATCH, seq_len, n_channels), "y": y}
    if caps.requires_time_marks:
        fields["x_mark"] = torch.randn(_BATCH, seq_len, n_time)
        fields["y_mark"] = torch.randn(_BATCH, label_len + pred_len, n_time)
    return ForecastInput(**fields)


def _cases() -> list:
    """One case per model and declared layout; pretrained ones carry their marker."""
    cases = []
    for name in list_models():
        caps = capabilities(name)
        layouts = []
        if caps.supports_univariate:
            layouts.append(1)
        if caps.supports_regular_mts or caps.requires_irregular_times:
            layouts.append(_MULTI_CHANNELS)
        marks = [pytest.mark.pretrained_weights] if caps.is_pretrained_zeroshot else []
        cases += [pytest.param(name, c, marks=marks, id=f"{name}-{c}ch") for c in layouts]
    return cases


def test_every_model_declares_at_least_one_layout() -> None:
    """A record that supports neither layout would leave the model untested."""
    for name in list_models():
        caps = capabilities(name)
        assert caps.supports_univariate or caps.supports_regular_mts or caps.requires_irregular_times, name


@pytest.mark.parametrize(("name", "n_channels"), _cases())
def test_model_runs_with_its_declared_inputs(name: str, n_channels: int) -> None:
    """Train one epoch (trainable models) and forecast with the declared inputs."""
    caps = capabilities(name)
    if caps.is_pretrained_zeroshot:
        from s_transformers_lib import check_availability  # noqa: PLC0415

        blocking = [r for r in check_availability(name).reasons if not r.startswith("known issue")]
        if blocking:
            pytest.skip(f"{name} cannot run here: {'; '.join(blocking)}")

    torch.manual_seed(0)
    model = _build_model(name, n_channels)
    batch = _declared_inputs(caps, model, n_channels)

    if not caps.is_pretrained_zeroshot:
        model.fit(batch, training=TrainingConfig(epochs=1, batch_size=_BATCH, device="cpu"))
        assert len(model.history_["train_loss"]) == 1, f"{name}: fit() did not run an epoch"
        assert all(torch.isfinite(torch.tensor(model.history_["train_loss"]))), f"{name}: non-finite loss"

    model.eval()
    predict_fields = {
        f.name: getattr(batch, f.name) for f in dataclasses.fields(batch)
        if f.name != "y" and torch.is_tensor(getattr(batch, f.name))
    }
    out = model.predict(ForecastInput(**predict_fields))

    expected = (_BATCH, batch.y.shape[1], n_channels)
    assert tuple(out.prediction.shape) == expected, (
        f"{name}: declared inputs gave a forecast of shape {tuple(out.prediction.shape)}, expected {expected}"
    )
    assert torch.isfinite(out.prediction).all(), f"{name}: non-finite forecast"


def _seq2seq_trainable() -> list[str]:
    """Trainable models of the seq2seq family (they build a decoder input)."""
    return [
        name for name in list_models()
        if capabilities(name).family == "seq2seq" and not capabilities(name).is_pretrained_zeroshot
    ]


@pytest.mark.parametrize("name", _seq2seq_trainable())
def test_missing_y_full_means_history_tail_not_target(name: str) -> None:
    """Without ``y_full``, the decoder context must come from the history, never from ``y``.

    Omitting ``y_full`` must give the same loss as passing the canonical one,
    the last ``label_len`` steps of ``x`` followed by ``y``. A model that slices
    the context from ``y`` instead shows the decoder the values it must
    forecast, so its training and validation losses are optimistic.
    """
    torch.manual_seed(0)
    model = _build_model(name, _MULTI_CHANNELS)
    caps = capabilities(name)
    batch = _declared_inputs(caps, model, _MULTI_CHANNELS)
    label_len = _config_value(model, "label_len", default=0)
    fields = {
        f.name: getattr(batch, f.name) for f in dataclasses.fields(batch)
        if torch.is_tensor(getattr(batch, f.name))
    }
    canonical = dict(fields, y_full=torch.cat([batch.x[:, -label_len:, :], batch.y], dim=1))

    # Same random state for both calls (Informer samples keys at random) and
    # no dropout, so only the decoder context can differ.
    model.eval()
    loss_fn = torch.nn.MSELoss()
    torch.manual_seed(1)
    without, _ = model.eval_step(fields, loss_fn, device="cpu")
    torch.manual_seed(1)
    with_canonical, _ = model.eval_step(canonical, loss_fn, device="cpu")
    assert without == pytest.approx(with_canonical, rel=1e-5), (
        f"{name}: without y_full the decoder context is not the end of the history"
    )
