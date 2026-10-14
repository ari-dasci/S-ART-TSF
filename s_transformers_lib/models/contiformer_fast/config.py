"""
Configuration for ContiFormer-fast.

ContiFormer-fast is ContiFormer with ``trajectory_mode='shared'``: the same
continuous-time architecture and parameters, but the ODE key/value
projections integrate one trajectory per start point instead of one
initial-value problem per pair of time steps (see
:class:`~s_transformers_lib.models.contiformer.attention.SharedTrajectoryODELinear`).
This makes regular long-horizon forecasting windows (``seq_len`` ≈ 96)
tractable, at about 1/50 of the original cost.
"""

from __future__ import annotations

from ..contiformer.config import ContiFormerConfig


class ContiFormerFastConfig(ContiFormerConfig):
    """Configuration for :class:`ContiFormerFast`.

    Identical to :class:`ContiFormerConfig` except that
    ``trajectory_mode`` defaults to ``'shared'``.  Every ContiFormer
    parameter is accepted; see :class:`ContiFormerConfig` for their meaning.

    Args:
        seq_len: Length of the input sequence. Default: 96
        pred_len: Number of future steps to predict. Default: 96
        enc_in: Number of input channels. Default: 7
        c_out: Number of output channels. Defaults to ``enc_in``.
        d_model: Hidden dimension. Default: 64
        d_inner: Feed-forward dimension. Default: 256
        n_layers: Number of encoder layers. Default: 4
        n_head: Number of attention heads. Default: 4
        dropout: Dropout probability. Default: 0.1
        method_ode: ODE solver (``'rk4'``, ``'midpoint'``, ``'euler'``).
            Default: ``'rk4'``
        use_gradient_checkpointing: Recompute solver steps in the backward
            pass to bound training memory. Default: ``True``
        trajectory_mode: ``'shared'`` (this model) or ``'pairwise'``
            (original ContiFormer schedule). Default: ``'shared'``
        steps_per_interval: Solver steps per observation interval.
            Default: 1
        use_cuda_graphs: Capture the ODE sweeps in CUDA graphs when running
            on a GPU (ignored on CPU). Default: ``True``
        **kwargs: Any other :class:`ContiFormerConfig` parameter.
    """

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        enc_in: int = 7,
        c_out: int | None = None,
        d_model: int = 64,
        d_inner: int = 256,
        n_layers: int = 4,
        n_head: int = 4,
        dropout: float = 0.1,
        method_ode: str = "rk4",
        use_gradient_checkpointing: bool = True,
        trajectory_mode: str = "shared",
        steps_per_interval: int = 1,
        use_cuda_graphs: bool = True,
        **kwargs,
    ):
        """Initialize the ContiFormer-fast configuration.

        Args:
            seq_len: Length of the input sequence.
            pred_len: Number of future steps to predict.
            enc_in: Number of input channels.
            c_out: Number of output channels. Defaults to ``enc_in``.
            d_model: Hidden dimension.
            d_inner: Feed-forward dimension.
            n_layers: Number of encoder layers.
            n_head: Number of attention heads.
            dropout: Dropout probability.
            method_ode: ODE solver method.
            use_gradient_checkpointing: Recompute solver steps in backward.
            trajectory_mode: ``'shared'`` or ``'pairwise'``.
            steps_per_interval: Solver steps per observation interval.
            use_cuda_graphs: Capture the ODE sweeps in CUDA graphs on GPU.
            **kwargs: Other :class:`ContiFormerConfig` parameters.
        """
        super().__init__(
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=enc_in,
            c_out=c_out,
            d_model=d_model,
            d_inner=d_inner,
            n_layers=n_layers,
            n_head=n_head,
            dropout=dropout,
            method_ode=method_ode,
            use_gradient_checkpointing=use_gradient_checkpointing,
            trajectory_mode=trajectory_mode,
            steps_per_interval=steps_per_interval,
            use_cuda_graphs=use_cuda_graphs,
            **kwargs,
        )


# --- Agentic capability declaration (Component 1). Authoritative per-model
# characterization, read by s_transformers_lib.capabilities via the generated
# capabilities.yaml cache. Same characterization as ContiFormer. ---
from ...interfaces.capabilities import ModelCapabilities  # noqa: E402

CAPABILITIES = ModelCapabilities(
    supports_regular_mts=True,
    supports_univariate=True,
    requires_time_marks=False,
    requires_exogenous=False,
    requires_irregular_times=False,
    requires_spatial_structure=False,
    is_pretrained_zeroshot=False,
    family="encoder_only",
)
