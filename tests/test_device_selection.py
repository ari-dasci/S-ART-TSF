"""A GPU that is visible but cannot run CUDA must not break the CPU path.

Seen with PyPI's torch (CUDA 13) on a driver-535 node: Lightning, imported by
toto2, sets PYTORCH_NVML_BASED_CUDA_CHECK=1, so torch.cuda.is_available() turned
True although CUDA could not start; CPU training and the MCP tools then failed.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

from art_tsf import create_model, get_config_class
from art_tsf.agent import tools

NVML_VAR = "PYTORCH_NVML_BASED_CUDA_CHECK"


def test_forced_device_wins(monkeypatch):
    monkeypatch.setenv("ART_TSF_MCP_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert tools._device() == "cpu"


def test_visible_gpu_that_cannot_run_cuda_falls_back_to_cpu(monkeypatch):
    monkeypatch.delenv("ART_TSF_MCP_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    real_zeros = torch.zeros

    def zeros(*args, **kwargs):
        if str(kwargs.get("device", "")).startswith("cuda"):
            raise RuntimeError("The NVIDIA driver on your system is too old (found version 12020).")
        return real_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", zeros)
    assert tools._device() == "cpu"


def test_no_gpu_means_cpu(monkeypatch):
    monkeypatch.delenv("ART_TSF_MCP_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert tools._device() == "cpu"


_FAKE_TOTO2 = f'''
import os
os.environ["{NVML_VAR}"] = "1"  # what Lightning does on import


class _Loaded:
    def to(self, device):
        return self

    def eval(self):
        return self


class Toto2Model:
    @classmethod
    def from_pretrained(cls, model_id):
        return _Loaded()
'''


@pytest.mark.parametrize("before", [None, "0", "1"])
def test_loading_toto2_leaves_the_nvml_check_as_it_was(tmp_path, monkeypatch, before):
    package = tmp_path / "toto2"
    package.mkdir()
    (package / "__init__.py").write_text(_FAKE_TOTO2)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "toto2", raising=False)
    if before is None:
        monkeypatch.delenv(NVML_VAR, raising=False)
    else:
        monkeypatch.setenv(NVML_VAR, before)

    model = create_model("toto2", get_config_class("toto2")(pred_len=4))
    model._ensure_model("cpu")

    assert os.environ.get(NVML_VAR) == before
