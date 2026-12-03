"""save_pretrained / load_pretrained: round trip, and no code runs from a tampered file.

load_pretrained reads with ``torch.load(weights_only=True)`` and allows only the
model's config class, so a pickle that would execute code is refused.
"""

from __future__ import annotations

import io
import pickle

import pytest
import torch

from art_tsf import create_model, get_config_class, list_models

MARKER_NAME = "code_ran.txt"


def _small_model():
    config = get_config_class("patchtst")(seq_len=16, pred_len=4, enc_in=2, c_out=2, d_model=8, n_heads=2, d_ff=16)
    return create_model("patchtst", config)


def test_round_trip_restores_the_weights(tmp_path):
    model = _small_model()
    path = tmp_path / "model.pt"
    model.save_pretrained(str(path))

    other = _small_model()
    with torch.no_grad():
        for param in other.parameters():
            param.add_(1.0)
    other.load_pretrained(str(path))

    for (name, a), (_, b) in zip(model.state_dict().items(), other.state_dict().items()):
        assert torch.equal(a, b), name


class _WritesMarker:
    """Unpickling this object writes a file: stands for arbitrary code execution."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (exec, (f"open({self.marker!r}, 'w').write('code ran')",))


def test_tampered_file_is_refused_and_runs_no_code(tmp_path):
    model = _small_model()
    marker = tmp_path / MARKER_NAME
    path = tmp_path / "tampered.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": _WritesMarker(marker)}, path)

    with pytest.raises(pickle.UnpicklingError, match="not saved by save_pretrained"):
        model.load_pretrained(str(path))
    assert not marker.exists()


@pytest.mark.parametrize("name", list_models())
def test_every_config_loads_with_weights_only(name):
    """The checkpoint of any model holds only tensors and its config class."""
    config_cls = get_config_class(name)
    buffer = io.BytesIO()
    torch.save({"model_state_dict": {}, "config": config_cls()}, buffer)
    buffer.seek(0)
    with torch.serialization.safe_globals([config_cls]):
        loaded = torch.load(buffer, weights_only=True)
    assert type(loaded["config"]) is config_cls
