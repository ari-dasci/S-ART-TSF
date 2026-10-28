"""``repr`` of the pretrained wrappers reports the checkpoint, not the placeholder parameter.

Before the first ``predict()`` the wrappers hold only a one-element placeholder, so
counting module parameters printed "Parameters: 1 total". These tests need no
weights: the checkpoint size is simulated.
"""

import pytest

from s_transformers_lib import capabilities, list_models
from s_transformers_lib.models import create_model

PRETRAINED = [m for m in list_models() if capabilities(m).is_pretrained_zeroshot]


def test_there_are_pretrained_models():
    """The parametrisation below is not empty."""
    assert len(PRETRAINED) == 5


@pytest.mark.parametrize("name", PRETRAINED)
def test_repr_before_loading_says_when_the_checkpoint_loads(name):
    """No placeholder count before the weights are loaded."""
    model = create_model(name, {})
    text = repr(model)
    assert "loaded on the first predict()" in text
    assert "Parameters:   1 " not in text
    assert model.pretrained_param_count() == 0


@pytest.mark.parametrize("name", PRETRAINED)
def test_repr_after_loading_gives_the_checkpoint_size(name, monkeypatch):
    """Once loaded, the line gives the checkpoint's parameter count."""
    model = create_model(name, {})
    monkeypatch.setattr(type(model), "pretrained_param_count", lambda self: 47_718_016)
    assert "47.72M pretrained (frozen, zero-shot)" in repr(model)
