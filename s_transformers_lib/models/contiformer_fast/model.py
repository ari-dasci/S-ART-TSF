"""
ContiFormer-fast model.

ContiFormer computes its keys and values by integrating a Neural ODE between
every pair of observation times — ``T²`` independent solves — which makes it
impractical for regular forecasting windows (``seq_len`` ≈ 96).  All the
pairs that start from the same observation lie on one ODE trajectory, so
ContiFormer-fast integrates one trajectory per start point (forwards and
backwards across the observation grid) and reads every pair off it.  The
architecture, parameters and continuous-time semantics are those of
ContiFormer; only the numerical schedule of the ODE solve changes.

This is an S-TransformerTS variant, not a published model.

Based on: ContiFormer (Chen et al., NeurIPS 2023), https://arxiv.org/abs/2402.10635
"""

from __future__ import annotations

from ..contiformer.model import ContiFormer
from .config import ContiFormerFastConfig


class ContiFormerFast(ContiFormer):
    """ContiFormer with shared ODE trajectories (S-TransformerTS variant).

    Same interface as :class:`ContiFormer`; the configuration defaults to
    ``trajectory_mode='shared'``.  With identical parameters it produces the
    same keys/values as ContiFormer up to the ODE discretisation error.

    Args:
        config: A :class:`ContiFormerFastConfig` instance or a plain dict
            with the model hyper-parameters.

    Example::

        from s_transformers_lib.models import create_model

        model = create_model("contiformer_fast", {"seq_len": 96, "pred_len": 24, "enc_in": 7})
        y = model(torch.randn(2, 96, 7))  # [2, 24, 7]
    """

    config_class = ContiFormerFastConfig
