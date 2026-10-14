"""
ContiFormer configuration.

This module defines the configuration class for the ContiFormer model
(Continuous-Time Transformer for Irregular Time Series Modeling), which
extends the Transformer architecture to the continuous-time domain by
incorporating Neural ODE dynamics into the attention mechanism.

Based on: https://github.com/microsoft/SeqML/tree/main/ContiFormer
          https://github.com/microsoft/physiopro
Paper: "ContiFormer: Continuous-Time Transformer for Irregular Time Series Modeling"
       https://arxiv.org/abs/2402.10635  (NeurIPS 2023)
"""

from typing import Dict, Any

from ...config.forecast_base_config import ForecastBaseConfig


class ContiFormerConfig(ForecastBaseConfig):
    """
    Configuration class for ContiFormer.

    ContiFormer extends vanilla Transformers to the continuous-time domain,
    combining Neural ODE dynamics with the attention mechanism.  Its key
    innovations include:

    - **ODE-based projections**: Keys and Values are projected through
      learned Neural ODEs (``ODELinear``), enabling continuous-time
      parameterisation of the attention weights.
    - **Interpolation-based queries**: Queries use a continuous
      interpolation path (``InterpLinear``) evaluated at each time step.
    - **Temporal encoding**: Sinusoidal positional encoding based on
      actual observation timestamps, not ordinal positions.
    - **Flexible ODE solver**: Supports ``rk4``, ``euler`` and ``midpoint``
      fixed-step solvers natively (no external dependency).

    Args:
        seq_len: Length of the input (encoder) sequence. Default: 96
        pred_len: Number of future steps to predict. Default: 96
        enc_in: Number of input channels / variates. Default: 7
        c_out: Number of output channels. If ``None``, defaults to ``enc_in``.
        d_model: Hidden dimension inside the Transformer. Default: 64
        d_inner: Feed-forward intermediate dimension. Default: 256
        n_layers: Number of encoder layers. Default: 4
        n_head: Number of attention heads. Default: 4
        d_k: Dimension of each key head. Defaults to ``d_model // n_head``.
        d_v: Dimension of each value head. Defaults to ``d_model // n_head``.
        dropout: Dropout probability. Default: 0.1
        actfn_ode: Activation function for the ODE network.
            One of ``'softplus'``, ``'tanh'``, ``'relu'``, ``'leakyrelu'``.
            Default: ``'softplus'``
        layer_type_ode: Layer type for the ODE network.
            One of ``'concat'``, ``'concatsquash'``. Default: ``'concat'``
        zero_init_ode: Whether to zero-initialise the last ODE layer.
            Default: ``True``
        atol_ode: Absolute tolerance for the ODE solver. Default: 1e-2
        rtol_ode: Relative tolerance for the ODE solver. Default: 1e-2
        method_ode: ODE solver method (``'rk4'``, ``'euler'``,
            ``'midpoint'``). Default: ``'rk4'``
        linear_type_ode: Where to place the linear projection relative
            to the ODE: ``'inside'``, ``'before'`` or ``'after'``.
            Default: ``'inside'``
        regularize: Whether to add energy regularisation to ODE
            trajectories. Default: ``False``
        approximate_method: Quadrature approximation method for the
            ODE integral: ``'last'``, ``'bilinear'`` or ``'gauss'``.
            Default: ``'last'``
        nlinspace: Number of quadrature points for the ODE solver.
            Default: 1
        add_pe: Whether to add standard positional encoding on top
            of the temporal encoding. Default: ``False``
        normalize_before: Whether to use pre-layer-normalisation.
            Default: ``True``
        use_gradient_checkpointing: Recompute each ODE solver step during
            the backward pass instead of storing its intermediate
            activations.  Without it, training memory grows with the number
            of solver steps (``2 / atol_ode`` RK4 steps per pairwise
            integral), which makes even ``batch_size=1`` run out of memory
            at ``seq_len=96``.  The gradients are mathematically identical;
            the cost is one extra forward evaluation per step.
            Default: ``True``
        trajectory_mode: How the pairwise ODE key/value projections are
            computed.  ``'pairwise'`` (original ContiFormer) solves one
            initial-value problem per pair of time steps.  ``'shared'``
            integrates one trajectory per start point forwards and backwards
            across the observation grid — the same continuous-time model at
            about 1/50 of the cost for ``seq_len=96`` (see
            ``SharedTrajectoryODELinear``).  ``'shared'`` requires
            ``approximate_method='last'`` and ``regularize=False``.
            Default: ``'pairwise'``
        steps_per_interval: Solver steps per observation interval in
            ``'shared'`` mode. Default: 1
        use_cuda_graphs: In ``'shared'`` mode on CUDA, capture the forward
            and backward ODE sweeps into CUDA graphs (one launch per sweep
            instead of thousands of tiny kernel launches).  One capture per
            input shape. Default: ``False``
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
        d_k: int | None = None,
        d_v: int | None = None,
        dropout: float = 0.1,
        actfn_ode: str = "softplus",
        layer_type_ode: str = "concat",
        zero_init_ode: bool = True,
        atol_ode: float = 1e-2,
        rtol_ode: float = 1e-2,
        method_ode: str = "rk4",
        linear_type_ode: str = "inside",
        regularize: bool = False,
        approximate_method: str = "last",
        nlinspace: int = 1,
        add_pe: bool = False,
        normalize_before: bool = True,
        use_gradient_checkpointing: bool = True,
        trajectory_mode: str = "pairwise",
        steps_per_interval: int = 1,
        use_cuda_graphs: bool = False,
        **kwargs,
    ):
        """Initialize ContiFormer configuration.

        Args:
            seq_len: Length of the input (encoder) sequence.
            pred_len: Number of future steps to predict.
            enc_in: Number of input channels / variates.
            c_out: Number of output channels. Defaults to ``enc_in``.
            d_model: Hidden dimension of the Transformer.
            d_inner: Feed-forward hidden dimension.
            n_layers: Number of encoder layers.
            n_head: Number of attention heads.
            d_k: Key dimension per head. Defaults to ``d_model // n_head``.
            d_v: Value dimension per head. Defaults to ``d_model // n_head``.
            dropout: Dropout probability.
            actfn_ode: Activation function for ODE layers.
            layer_type_ode: Layer type for ODE layers.
            zero_init_ode: Whether to zero-init the last ODE layer.
            atol_ode: Absolute tolerance for the ODE solver.
            rtol_ode: Relative tolerance for the ODE solver.
            method_ode: ODE solver method.
            linear_type_ode: Position of linear projection relative to ODE.
            regularize: Whether to add energy regularisation.
            approximate_method: Quadrature approximation for ODE integral.
            nlinspace: Number of quadrature points.
            add_pe: Whether to add standard positional encoding.
            normalize_before: Whether to use pre-layer-normalisation.
            use_gradient_checkpointing: Recompute ODE solver steps in the
                backward pass to keep training memory bounded.
            trajectory_mode: ``'pairwise'`` (original) or ``'shared'``.
            steps_per_interval: Solver steps per observation interval in
                ``'shared'`` mode.
            use_cuda_graphs: Capture the ``'shared'`` ODE sweeps in CUDA graphs.
            **kwargs: Extra keyword arguments forwarded to :class:`BaseConfig`.
        """
        super().__init__(**kwargs)

        # Sequence lengths
        self.seq_len = seq_len
        self.pred_len = pred_len

        # Input / output dimensions
        self.enc_in = enc_in
        self.c_out = c_out if c_out is not None else enc_in

        # Transformer dimensions
        self.d_model = d_model
        self.d_inner = d_inner
        self.n_layers = n_layers
        self.n_head = n_head
        self.d_k = d_k if d_k is not None else d_model // n_head
        self.d_v = d_v if d_v is not None else d_model // n_head
        self.dropout = dropout

        # ODE-specific parameters
        self.actfn_ode = actfn_ode
        self.layer_type_ode = layer_type_ode
        self.zero_init_ode = zero_init_ode
        self.atol_ode = atol_ode
        self.rtol_ode = rtol_ode
        self.method_ode = method_ode
        self.linear_type_ode = linear_type_ode
        self.regularize = regularize
        self.approximate_method = approximate_method
        self.nlinspace = nlinspace

        # Encoder settings
        self.add_pe = add_pe
        self.normalize_before = normalize_before

        # Memory: recompute ODE solver steps during backward
        self.use_gradient_checkpointing = use_gradient_checkpointing

        # ODE schedule for the key/value projections
        self.trajectory_mode = trajectory_mode
        self.steps_per_interval = steps_per_interval
        self.use_cuda_graphs = use_cuda_graphs

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary, including ContiFormer-specific fields.

        Returns:
            Dictionary with all configuration parameters.
        """
        d = super().to_dict()
        d.update({
            'seq_len': self.seq_len,
            'pred_len': self.pred_len,
            'enc_in': self.enc_in,
            'c_out': self.c_out,
            'd_model': self.d_model,
            'd_inner': self.d_inner,
            'n_layers': self.n_layers,
            'n_head': self.n_head,
            'd_k': self.d_k,
            'd_v': self.d_v,
            'dropout': self.dropout,
            'actfn_ode': self.actfn_ode,
            'layer_type_ode': self.layer_type_ode,
            'zero_init_ode': self.zero_init_ode,
            'atol_ode': self.atol_ode,
            'rtol_ode': self.rtol_ode,
            'method_ode': self.method_ode,
            'linear_type_ode': self.linear_type_ode,
            'regularize': self.regularize,
            'approximate_method': self.approximate_method,
            'nlinspace': self.nlinspace,
            'add_pe': self.add_pe,
            'normalize_before': self.normalize_before,
            'use_gradient_checkpointing': self.use_gradient_checkpointing,
            'trajectory_mode': self.trajectory_mode,
            'steps_per_interval': self.steps_per_interval,
            'use_cuda_graphs': self.use_cuda_graphs,
        })
        return d


# --- Agentic capability declaration (Component 1). Authoritative per-model
# characterization, read by s_transformers_lib.capabilities via the generated
# capabilities.yaml cache. Derived from model evidence (config label_len,
# forward signature, Group-A time-mark access), NOT from the ranking project. ---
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
