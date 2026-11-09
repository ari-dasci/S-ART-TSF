"""
Continuous-time attention components for ContiFormer.

This module implements the attention mechanism that operates in
continuous time, including:

- **ODELinear**: Projects K/V through a learned Neural ODE, computing
  pairwise integrals between all time-step pairs.
- **InterpLinear**: Projects Q through linear interpolation of the
  input path evaluated at specified time stamps.
- **ScaledDotProductAttention**: ODE-aware scaled dot-product attention
  over the 5-D projected tensors.
- **MultiHeadAttention**: Multi-head wrapper combining the above.
- **PositionwiseFeedForward**: Standard two-layer FFN with pre- or
  post-layer normalisation.

All interpolation is implemented natively (no ``torchcde`` dependency).

Based on: https://github.com/microsoft/physiopro
          (physiopro/module/linear.py, physiopro/network/contiformer.py)
"""

from __future__ import annotations

import weakref
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .ode import (
    TimeVariableODE,
    build_fc_odefunc,
)


# ======================================================================
# Native linear interpolation (replaces torchcde)
# ======================================================================

def _linear_interpolation_coeffs(
    x: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """Compute linear interpolation coefficients (fill NaN gaps).

    For each batch element, NaN values are linearly interpolated
    between the nearest non-NaN neighbours.  Leading/trailing NaNs
    are forward/backward-filled.

    Args:
        x: Data tensor ``[B, T, D]`` (may contain NaN).
        t: Time stamps ``[T]`` (1-D, shared across batch).

    Returns:
        Interpolated coefficients ``[B, T, D]`` (no NaN).
    """
    coeffs = x.clone()
    B, T_len, D = coeffs.shape

    # Fast path: with no missing values the gap filling below is the
    # identity.  Skipping it avoids a Python loop that forced a GPU->CPU
    # synchronisation (``.item()``) for every time step of every sample.
    if not torch.isnan(coeffs[:, :, 0]).any():
        return coeffs

    for i in range(B):
        # Find non-NaN indices (check first feature channel)
        valid = ~torch.isnan(coeffs[i, :, 0])
        idx = torch.where(valid)[0]

        if len(idx) == 0:
            coeffs[i].fill_(0.0)
            continue
        if len(idx) == 1:
            coeffs[i] = coeffs[i, idx[0]].unsqueeze(0).expand_as(coeffs[i])
            continue

        # Forward-fill leading NaN
        if idx[0] > 0:
            coeffs[i, : idx[0]] = coeffs[i, idx[0]]
        # Backward-fill trailing NaN
        if idx[-1] < T_len - 1:
            coeffs[i, idx[-1] + 1 :] = coeffs[i, idx[-1]]
        # Linear interpolation between consecutive valid points
        for j in range(len(idx) - 1):
            pre, post = idx[j].item(), idx[j + 1].item()
            if post - pre <= 1:
                continue
            for k in range(pre + 1, post):
                ratio = (t[k] - t[pre]) / (t[post] - t[pre] + 1e-10)
                coeffs[i, k] = (
                    coeffs[i, pre] + ratio * (coeffs[i, post] - coeffs[i, pre])
                )
    return coeffs


class _LinearInterpolation:
    """Simple piecewise-linear interpolation evaluator.

    Args:
        coeffs: Interpolated data ``[B, T, D]``.
        t: Sorted time stamps ``[T]``.
    """

    def __init__(self, coeffs: torch.Tensor, t: torch.Tensor):
        """Store the interpolation coefficients and their time stamps; see the class docstring."""
        self.coeffs = coeffs
        self.t = t

    def evaluate(self, query_t: torch.Tensor) -> torch.Tensor:
        """Evaluate the interpolation at ``query_t``.

        Args:
            query_t: 1-D tensor of query times.

        Returns:
            Tensor ``[B, len(query_t), D]``.
        """
        B, T_len, D = self.coeffs.shape
        Q = query_t.shape[0]

        # Clamp query times to valid range
        t_min = self.t[0]
        t_max = self.t[-1]
        qt = query_t.clamp(t_min, t_max)

        # Find interval indices: for each qt, the index i such that
        # t[i] <= qt < t[i+1]
        idx = torch.searchsorted(self.t, qt, right=True) - 1
        idx = idx.clamp(0, T_len - 2)

        t_lo = self.t[idx]            # [Q]
        t_hi = self.t[idx + 1]        # [Q]
        frac = ((qt - t_lo) / (t_hi - t_lo + 1e-10)).unsqueeze(0).unsqueeze(-1)  # [1, Q, 1]

        c_lo = self.coeffs[:, idx, :]    # [B, Q, D]
        c_hi = self.coeffs[:, idx + 1, :]  # [B, Q, D]

        return c_lo + frac * (c_hi - c_lo)  # [B, Q, D]


# ======================================================================
# ODELinear — K/V projection through Neural ODE
# ======================================================================

class ODELinear(nn.Module):
    """Project input through a Neural ODE for continuous-time K/V.

    For each pair of time steps ``(t_i, t_j)``, the ODE is integrated
    from ``t_i`` to ``t_j`` starting at the hidden state, yielding a
    pairwise integral representation.

    Args:
        d_model: Model dimension.
        d_out: Output dimension. Defaults to ``d_model``.
        args_ode: ODE configuration (``AttrDict`` or plain ``dict``).
        norm: Whether to normalise by interval length. Default: ``True``
    """

    def __init__(
        self,
        d_model: int,
        d_out: int | None = None,
        args_ode: object | None = None,
        norm: bool = True,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        d_out = d_out or d_model
        self.norm = norm
        self.d_model = d_model

        linear_type = getattr(args_ode, "linear_type", "inside")
        actfn = getattr(args_ode, "actfn", "softplus")
        layer_type = getattr(args_ode, "layer_type", "concat")
        zero_init = getattr(args_ode, "zero_init", True)
        atol = getattr(args_ode, "atol", 1e-2)
        rtol = getattr(args_ode, "rtol", 1e-2)
        method = getattr(args_ode, "method", "rk4")
        regularize = getattr(args_ode, "regularize", False)
        approximate_method = getattr(args_ode, "approximate_method", "last")
        nlinspace = getattr(args_ode, "nlinspace", 1)
        gradient_checkpointing = getattr(args_ode, "gradient_checkpointing", False)

        if linear_type == "inside":
            self.ode_func = build_fc_odefunc(
                d_model, out_dim=d_model, actfn=actfn,
                layer_type=layer_type, zero_init=zero_init,
                hidden_dims=[d_model],
            )
        else:
            if linear_type == "before":
                self.ode_func = build_fc_odefunc(
                    d_out, out_dim=d_out, actfn=actfn,
                    layer_type=layer_type, zero_init=zero_init,
                    hidden_dims=None,
                )
            else:
                self.ode_func = build_fc_odefunc(
                    d_model, out_dim=d_model, actfn=actfn,
                    layer_type=layer_type, zero_init=zero_init,
                    hidden_dims=None,
                )
            self.lin_outside = nn.Linear(d_model, d_out)
            nn.init.xavier_uniform_(self.lin_outside.weight)

        self.linear_type = linear_type
        self.ode = TimeVariableODE(
            self.ode_func, atol=atol, rtol=rtol,
            method=method, regularize=regularize,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.approximate_method = approximate_method

        # Gauss-Legendre weights
        self.gauss_weight: Dict[int, torch.Tensor] = {
            1: torch.tensor([2.0]),
            2: torch.tensor([1.0, 1.0]),
            3: torch.tensor([0.55555, 0.88888, 0.55555]),
            4: torch.tensor([0.34785, 0.65214, 0.65214, 0.34785]),
            5: torch.tensor([0.23692, 0.47863, 0.56888, 0.47863, 0.23692]),
        }

        self.nlinspace = nlinspace
        if self.approximate_method in ("bilinear", "last"):
            self.nlinspace = 1

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Forward: compute pairwise ODE integrals.

        Args:
            x: Hidden state ``[B, T, D]``.
            t: Event/observation times ``[B, T]``.

        Returns:
            Tensor ``[B, T, T, K, D]`` of ODE-integrated projections.
        """
        T_len, Q = t.shape[1], t.shape[1]
        BS = t.shape[0]

        x0 = x.unsqueeze(-3).repeat(1, Q, 1, 1)          # [B, Q, T, D]
        t0 = t.unsqueeze(-2).repeat(1, Q, 1)              # [B, Q, T]
        t1 = t.unsqueeze(-1).repeat(1, 1, T_len)          # [B, Q, T]

        x0 = x0.reshape(-1, self.d_model)
        t0 = t0.reshape(-1)
        t1 = t1.reshape(-1)

        if self.linear_type == "before":
            x0 = self.lin_outside(x0)

        y = self.ode.integrate(
            t0, t1, x0,
            nlinspace=self.nlinspace,
            gauss=(self.approximate_method == "gauss"),
        )

        if self.linear_type == "after":
            y = self.lin_outside(y)

        y = y.reshape(y.size(0), BS, Q, T_len, -1)  # [K, B, Q, T, D]
        y = y.permute(1, 2, 3, 0, 4)                 # [B, Q, T, K, D]

        if self.approximate_method == "bilinear":
            y = y * 0.5
        elif self.approximate_method == "gauss":
            w = self.gauss_weight[self.nlinspace].to(x.device).reshape(1, 1, 1, -1, 1)
            y = y * w * 0.5
        else:
            y = y[..., -1:, :]

        if not self.norm:
            scale = (t1 - t0).reshape(BS, Q, T_len).unsqueeze(-1).unsqueeze(-1)
            y = y * scale
        return y


# ======================================================================
# SharedTrajectoryODELinear — same ODE, one trajectory per start point
# ======================================================================

def _shared_step(
    method: str,
    func: nn.Module,
    tau: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    """One fixed-step solver step with a per-row time and step size.

    Same update formulas as the pairwise solvers in ``ode.py``, but every
    row carries its own current time ``tau`` and step ``dt``.  A row with
    ``dt == 0`` is left exactly unchanged (``x + 0 * k == x``), which is how
    trajectories that have not started yet are frozen.

    Args:
        method: ``'rk4'``, ``'midpoint'`` or ``'euler'``.
        func: ODE function ``func(t, x)`` (a ``SequentialDiffEq``).
        tau: Current real time per row ``[N]``.
        x: State ``[N, D]``.
        dt: Step size per row ``[N]`` (negative integrates backwards).

    Returns:
        New state ``[N, D]``.
    """
    h = dt.unsqueeze(-1)
    if method == "euler":
        return x + h * func(tau, x)
    half_dt = 0.5 * dt
    half_h = 0.5 * h
    if method == "midpoint":
        k1 = func(tau, x)
        return x + h * func(tau + half_dt, x + half_h * k1)
    if method == "rk4":
        k1 = func(tau, x)
        k2 = func(tau + half_dt, x + half_h * k1)
        k3 = func(tau + half_dt, x + half_h * k2)
        k4 = func(tau + dt, x + h * k3)
        return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    raise ValueError(
        f"Unknown ODE method '{method}'. Choose from ['euler', 'midpoint', 'rk4']."
    )


def _run_sweep(
    method: str,
    func: nn.Module,
    state0: torch.Tensor,
    tau_all: torch.Tensor,
    dt_all: torch.Tensor,
) -> torch.Tensor:
    """Run every solver step of a sweep without recording an autograd graph.

    Args:
        method: Solver method.
        func: ODE function ``func(t, x)``.
        state0: Initial state ``[R, D]``.
        tau_all: Start time of every step ``[S, R]``.
        dt_all: Step size of every step ``[S, R]``.

    Returns:
        All states ``[S + 1, R, D]`` (``[0]`` is ``state0``).
    """
    n_steps = tau_all.shape[0]
    states = torch.empty((n_steps + 1,) + tuple(state0.shape),
                         dtype=state0.dtype, device=state0.device)
    states[0].copy_(state0)
    state = state0
    for i in range(n_steps):
        state = _shared_step(method, func, tau_all[i], state, dt_all[i])
        states[i + 1].copy_(state)
    return states


def _run_sweep_backward(
    method: str,
    func: nn.Module,
    params: List[torch.Tensor],
    states: torch.Tensor,
    tau_all: torch.Tensor,
    dt_all: torch.Tensor,
    grad_states: torch.Tensor,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Backpropagate through a sweep by recomputing one step at a time.

    Only the states between steps are kept from the forward pass; each step
    is recomputed with autograd enabled and differentiated immediately, so
    memory holds the graph of a single step (manual per-step checkpointing,
    exact discrete gradients).

    Args:
        method: Solver method.
        func: ODE function ``func(t, x)``.
        params: Parameters of ``func`` to differentiate.
        states: All forward states ``[S + 1, R, D]``.
        tau_all: Start time of every step ``[S, R]``.
        dt_all: Step size of every step ``[S, R]``.
        grad_states: Gradient of the loss w.r.t. every state ``[S + 1, R, D]``.

    Returns:
        ``(grad_state0, grad_params)``.
    """
    n_steps = tau_all.shape[0]
    grad = grad_states[n_steps]
    grad_params = [torch.zeros_like(p) for p in params]
    for i in range(n_steps - 1, -1, -1):
        with torch.enable_grad():
            inp = states[i].detach().requires_grad_(True)
            out = _shared_step(method, func, tau_all[i], inp, dt_all[i])
            grads = torch.autograd.grad(out, [inp] + params, grad, allow_unused=True)
        grad = grads[0] + grad_states[i]
        for acc, g in zip(grad_params, grads[1:]):
            if g is not None:
                acc.add_(g)
    return grad, grad_params


class _EagerSweepRunner:
    """Runs sweeps eagerly (CPU, or CUDA without graph capture)."""

    def __init__(self, method: str, func: nn.Module, params: List[torch.Tensor]):
        """Store what a sweep needs.

        Args:
            method: Fixed-step solver (``"rk4"``, ``"euler"`` or ``"midpoint"``).
            func: The ODE function.
            params: The ODE function's parameters (gradients are returned for them).
        """
        self.method, self.func, self.params = method, func, params

    def forward(self, state0, tau_all, dt_all) -> torch.Tensor:
        """Run the sweep eagerly, without an autograd graph.

        Args:
            state0: Initial states ``[R, D]``.
            tau_all: Times of every solver step ``[S, R]``.
            dt_all: Step sizes ``[S, R]``.

        Returns:
            All states of the sweep ``[S + 1, R, D]``.
        """
        with torch.no_grad():
            return _run_sweep(self.method, self.func, state0, tau_all, dt_all)

    def backward(self, states, tau_all, dt_all, grad_states):
        """``(grad_state0, grad_params)`` by per-step recomputation."""
        return _run_sweep_backward(self.method, self.func, self.params,
                                   states, tau_all, dt_all, grad_states)


class _GraphedSweepRunner:
    """Runs sweeps by replaying CUDA graphs captured once per capacity.

    A sweep is ``S`` sequential solver steps of a few small kernels each;
    launching them one by one leaves the GPU mostly idle (the cost is CPU-side
    launch overhead).  The whole forward sweep and the whole backward sweep
    are each captured into one CUDA graph and replayed, so a sweep costs one
    launch.  The backward graph is captured on the first training forward
    pass (``ensure_backward``), so inference-only use never pays for it.

    A runner has a fixed row capacity; smaller inputs (e.g. the last, partial
    batch of an epoch) are padded with frozen rows (zero step size), which
    leave outputs and gradients of the real rows unchanged.  Inputs are copied
    into static buffers before every replay and outputs are cloned out of
    them, so callers never alias graph memory.  The graphs read the ODE
    parameters in place, so in-place optimizer updates are seen by later
    replays.
    """

    def __init__(self, method: str, func: nn.Module, params: List[torch.Tensor],
                 n_rows: int, dim: int, n_steps: int,
                 dtype: torch.dtype, device: torch.device):
        """Allocate the static buffers and capture the forward sweep in a CUDA graph.

        Args:
            method: Fixed-step solver (``"rk4"``, ``"euler"`` or ``"midpoint"``).
            func: The ODE function.
            params: The ODE function's parameters.
            n_rows: Row capacity (smaller inputs are padded with frozen rows).
            dim: State width.
            n_steps: Solver steps per sweep.
            dtype: Floating-point type of the state.
            device: CUDA device.
        """
        self.method, self.func, self.params = method, func, params
        self.n_rows, self.device = n_rows, device
        mk = dict(dtype=dtype, device=device)
        self.state0 = torch.zeros(n_rows, dim, **mk)
        self.tau = torch.zeros(n_steps, n_rows, **mk)
        self.dt = torch.zeros(n_steps, n_rows, **mk)
        self.bwd_graph = None
        self._warmup(lambda: self._fwd_eager())
        self.fwd_graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.fwd_graph, capture_error_mode="thread_local"):
            self.states_out = self._fwd_eager()

    def _fwd_eager(self) -> torch.Tensor:
        """Forward sweep on the static buffers."""
        with torch.no_grad():
            return _run_sweep(self.method, self.func, self.state0, self.tau, self.dt)

    def _bwd_eager(self):
        """Backward sweep on the static buffers."""
        return _run_sweep_backward(self.method, self.func, self.params, self.states_in,
                                   self.tau, self.dt, self.grad_states)

    def _warmup(self, fn) -> None:
        """Run ``fn`` twice on a side stream before capture (cuBLAS/autograd init)."""
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                fn()
        torch.cuda.current_stream(self.device).wait_stream(side)

    def _load(self, tau_all: torch.Tensor, dt_all: torch.Tensor) -> int:
        """Copy times/steps into the static buffers; padded rows get dt = 0."""
        n = tau_all.shape[1]
        self.tau[:, :n].copy_(tau_all)
        self.dt[:, :n].copy_(dt_all)
        if n < self.n_rows:
            self.dt[:, n:].zero_()
        return n

    def forward(self, state0, tau_all, dt_all) -> torch.Tensor:
        """Run the sweep by replaying the captured CUDA graph.

        Args:
            state0: Initial states ``[R, D]`` (``R`` up to the runner's capacity).
            tau_all: Times of every solver step ``[S, R]``.
            dt_all: Step sizes ``[S, R]``.

        Returns:
            All states of the sweep ``[S + 1, R, D]`` (a copy, not graph memory).
        """
        n = self._load(tau_all, dt_all)
        self.state0[:n].copy_(state0)
        self.fwd_graph.replay()
        return self.states_out[:, :n].clone()

    def ensure_backward(self) -> None:
        """Capture the backward-sweep graph if it does not exist yet.

        Must be called from the forward pass (main thread): the autograd
        engine runs backward on its own worker thread, where CUDA-graph
        capture is not allowed.
        """
        if self.bwd_graph is not None:
            return
        self.states_in = torch.zeros_like(self.states_out)
        self.grad_states = torch.zeros_like(self.states_out)
        self._warmup(self._bwd_eager)
        graph = torch.cuda.CUDAGraph()
        # thread_local: other threads (e.g. DataLoader pin-memory workers) may
        # keep using CUDA while this thread captures.
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            self.grad_state0, self.grad_params = self._bwd_eager()
        self.bwd_graph = graph

    def backward(self, states, tau_all, dt_all, grad_states):
        """``(grad_state0, grad_params)`` (graph replay)."""
        if self.bwd_graph is None:
            raise RuntimeError("ensure_backward() must be called during the forward pass.")
        n = self._load(tau_all, dt_all)
        self.states_in[:, :n].copy_(states)
        self.grad_states[:, :n].copy_(grad_states)
        if n < self.n_rows:
            # Padded rows must not contribute: zero their incoming gradient.
            self.grad_states[:, n:].zero_()
        self.bwd_graph.replay()
        return self.grad_state0[:n].clone(), [g.clone() for g in self.grad_params]


class _SharedSweepFunction(torch.autograd.Function):
    """Autograd wrapper: sweep forward without a graph, recompute in backward."""

    @staticmethod
    def forward(ctx, runner, state0, tau_all, dt_all, *params):  # type: ignore[override]
        """Run the sweep and keep what the backward pass recomputes from.

        Args:
            ctx: Autograd context.
            runner: Eager or graphed sweep runner.
            state0: Initial states ``[R, D]``.
            tau_all: Times of every solver step ``[S, R]``.
            dt_all: Step sizes ``[S, R]``.
            *params: The ODE function's parameters, listed so autograd routes their gradients.

        Returns:
            All states of the sweep ``[S + 1, R, D]``.
        """
        states = runner.forward(state0, tau_all, dt_all)
        ctx.runner = runner
        ctx.save_for_backward(states, tau_all, dt_all)
        return states

    @staticmethod
    def backward(ctx, grad_states):  # type: ignore[override]
        """Per-step recomputation through the runner."""
        states, tau_all, dt_all = ctx.saved_tensors
        grad_state0, grad_params = ctx.runner.backward(
            states, tau_all, dt_all, grad_states.contiguous()
        )
        return (None, grad_state0, None, None, *grad_params)


# Captured CUDA-graph runners per SharedTrajectoryODELinear instance.  Kept
# outside the modules so deepcopy/pickling of a model never touches them.
_RUNNER_CACHE: "weakref.WeakKeyDictionary[nn.Module, dict]" = weakref.WeakKeyDictionary()


class SharedTrajectoryODELinear(ODELinear):
    """K/V projection with one ODE trajectory per start point (ContiFormer-fast).

    :class:`ODELinear` solves an independent initial-value problem for every
    pair of time steps: the key/value of start ``j`` seen from query ``q`` is
    ``Φ(t_j → t_q)(x_j)``, the ODE flow from ``x_j`` at time ``t_j`` to time
    ``t_q``.  That is ``T²`` solves of ``2 / atol`` steps each.

    All the pairs that share a start ``j`` lie on the **same trajectory**: the
    one leaving ``x_j`` at ``t_j``.  This module integrates that trajectory
    once forwards in time (all ``q > j``) and once backwards (all ``q < j``)
    across the observation grid, recording the state at every observation
    time.  The continuous-time model — the ODE function, its parameters and
    the attention built on top — is unchanged; only the numerical schedule
    differs.  The cost drops from ``T² · 2/atol`` to about ``2 · T · (T-1) ·
    steps_per_interval`` row-evaluations (≈100× fewer for ``T=96`` with the
    default of one step per interval), and the number of sequential solver
    steps from ``2/atol`` per pair to ``(T-1) · steps_per_interval``.

    The step size is ``(t_{g+1} - t_g) / steps_per_interval``.  With one step
    per interval on a uniform grid over ``[0, 1]`` and ``T=96`` the step is
    ≈0.0105, twice the step the pairwise solver uses for its longest pairs
    (interval 1 split into 200 steps); for RK4 on this smooth ODE function the
    resulting difference is at the level of fp32 round-off (validated against
    the pairwise schedule with identical weights).

    The sweep is a long chain of tiny kernels, so its cost is dominated by
    kernel-launch overhead.  ``use_cuda_graphs`` captures the forward and the
    backward sweep into CUDA graphs (one launch each); training memory is
    bounded by recomputing each step in backward (``gradient_checkpointing``).

    Only ``approximate_method='last'`` and ``regularize=False`` are supported.

    Args:
        d_model: Model dimension.
        d_out: Output dimension. Defaults to ``d_model``.
        args_ode: ODE configuration; additionally reads
            ``steps_per_interval`` (default 1) and ``use_cuda_graphs``
            (default ``False``).
        norm: Whether to normalise by interval length. Default: ``True``
    """

    def __init__(
        self,
        d_model: int,
        d_out: int | None = None,
        args_ode: object | None = None,
        norm: bool = True,
    ):
        """Build the module; see the class docstring for the arguments.

        Raises:
            ValueError: If ``approximate_method`` is not ``"last"``, energy
                regularisation is requested, or ``steps_per_interval < 1``.
        """
        super().__init__(d_model, d_out, args_ode, norm)
        if self.approximate_method != "last":
            raise ValueError(
                "trajectory_mode='shared' supports approximate_method='last' "
                f"only, got '{self.approximate_method}'."
            )
        if getattr(args_ode, "regularize", False):
            raise ValueError(
                "trajectory_mode='shared' does not support energy regularisation."
            )
        self.steps_per_interval = int(getattr(args_ode, "steps_per_interval", 1))
        if self.steps_per_interval < 1:
            raise ValueError("steps_per_interval must be >= 1.")
        self.method = getattr(args_ode, "method", "rk4")
        self.gradient_checkpointing = getattr(args_ode, "gradient_checkpointing", False)
        self.use_cuda_graphs = bool(getattr(args_ode, "use_cuda_graphs", False))

    def _runner(self, n_rows: int, dim: int, n_steps: int, ref: torch.Tensor):
        """Sweep runner for this module and input shape (cached).

        CUDA-graph runners are captured on first use and kept in a
        module-level cache keyed by this module, so they are not copied by
        ``copy.deepcopy``/``state_dict`` and a deep copy captures its own.  A
        runner serves any batch up to the largest one it was captured for
        (smaller batches are padded); a larger batch triggers a new capture.
        The key includes the parameters' storage addresses: moving the module
        to another device (new storages) triggers a fresh capture.
        """
        params = [p for p in self.ode_func.parameters() if p.requires_grad]
        if not (self.use_cuda_graphs and ref.is_cuda):
            return _EagerSweepRunner(self.method, self.ode_func, params)
        cache = _RUNNER_CACHE.setdefault(self, {})
        key = (dim, n_steps, ref.dtype, ref.device, tuple(p.data_ptr() for p in params))
        runner = cache.get(key)
        if runner is None or runner.n_rows < n_rows:
            # Capture for the largest batch seen so far; smaller batches reuse
            # it with padding, so only one capture is kept per module.
            runner = _GraphedSweepRunner(self.method, self.ode_func, params,
                                         n_rows, dim, n_steps, ref.dtype, ref.device)
            cache[key] = runner
        return runner

    def _sweeps(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Integrate every start point forwards and backwards across the grid.

        All ``T`` trajectories advance together, one grid interval at a time,
        and the forward and backward sweeps run side by side in the same
        batched step (the ODE acts on each row independently, so stacking them
        changes nothing but halves the number of sequential steps).  A
        trajectory stays frozen (zero step) until its sweep reaches its own
        start time, so every recorded state is ``Φ(t_j → t_q)(x_j)`` for the
        pairs on the swept side (``j <= q`` forwards, ``j >= q`` backwards).
        Entries on the other side hold ``x_j`` and are discarded by the caller.

        Training with ``gradient_checkpointing`` keeps only the states between
        steps and recomputes each step in backward (``_SharedSweepFunction``);
        with ``use_cuda_graphs`` both sweeps are replayed from CUDA graphs.

        Args:
            x: Start states ``[B, T, D]``.
            t: Observation times ``[B, T]``, increasing along ``T``.

        Returns:
            ``(forward, backward)`` states, each ``[B, Q, T, D]`` indexed by
            (record time ``q``, start ``j``).
        """
        B, T, D = x.shape
        m = self.steps_per_interval
        n_rows = B * T

        # Per-step times and step sizes for both sweeps, computed once.
        # Interval i of the forward sweep goes t_i -> t_{i+1}; interval i of
        # the backward sweep goes t_{T-1-i} -> t_{T-2-i} (negative step).
        idx = torch.arange(T, device=x.device)
        intervals = torch.arange(T - 1, device=x.device)
        t_rev = t.flip(1)
        start = torch.stack([t[:, :-1], t_rev[:, :-1]])                    # [2, B, T-1]
        step_len = torch.stack([t[:, 1:] - t[:, :-1],
                                t_rev[:, 1:] - t_rev[:, :-1]]) / m          # [2, B, T-1]
        # Start j has started by interval i if j <= i (forward) or
        # j >= T-1-i (backward); the others keep a zero step.
        active = torch.stack([
            idx[None, :] <= intervals[:, None],
            idx[None, :] >= (T - 1 - intervals)[:, None],
        ]).to(x.dtype)                                                     # [2, T-1, T]
        # Rows are laid out like the state: (direction, b, j).
        dt_int = (step_len.permute(2, 0, 1)[..., None]
                  * active.permute(1, 0, 2)[:, :, None, :])                 # [T-1, 2, B, T]
        k_off = torch.arange(m, device=x.device, dtype=x.dtype)
        tau_all = (start.permute(2, 0, 1)[:, None, :, :, None]
                   + k_off[None, :, None, None, None]
                   * step_len.permute(2, 0, 1)[:, None, :, :, None]
                   ).expand(T - 1, m, 2, B, T)                             # [T-1, m, 2, B, T]
        n_steps = (T - 1) * m
        tau_all = tau_all.reshape(n_steps, 2 * n_rows).contiguous()
        dt_all = (dt_int.reshape(T - 1, 1, 2 * n_rows)
                  .expand(T - 1, m, 2 * n_rows).reshape(n_steps, 2 * n_rows).contiguous())

        x_flat = x.reshape(n_rows, D)
        state0 = torch.cat([x_flat, x_flat], dim=0)                         # [2*B*T, D]

        if not (self.training and torch.is_grad_enabled()):
            # Inference: no autograd graph through the ODE.
            with torch.no_grad():
                states = self._runner(2 * n_rows, D, n_steps, x).forward(
                    state0, tau_all, dt_all)
        elif self.gradient_checkpointing:
            params = [p for p in self.ode_func.parameters() if p.requires_grad]
            runner = self._runner(2 * n_rows, D, n_steps, x)
            if isinstance(runner, _GraphedSweepRunner):
                runner.ensure_backward()
            states = _SharedSweepFunction.apply(runner, state0, tau_all, dt_all, *params)
        else:
            # Plain autograd through every step (memory grows with T * m).
            out = [state0]
            for i in range(n_steps):
                out.append(_shared_step(self.method, self.ode_func,
                                        tau_all[i], out[-1], dt_all[i]))
            states = torch.stack(out, dim=0)

        # Keep the states at grid points: [T, 2*B*T, D].  Forward record q is
        # reached after q intervals; backward record q after T-1-q intervals.
        records = states[::m]
        fwd = records[:, :n_rows]
        bwd = records.flip(0)[:, n_rows:]

        def _to_bqtd(rec: torch.Tensor) -> torch.Tensor:
            """[Q, B*T, D] -> [B, Q, T, D]."""
            return rec.reshape(T, B, T, D).permute(1, 0, 2, 3)

        return _to_bqtd(fwd), _to_bqtd(bwd)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Forward: pairwise ODE projections from shared trajectories.

        Args:
            x: Hidden state ``[B, T, D]``.
            t: Event/observation times ``[B, T]``, increasing along ``T``.

        Returns:
            Tensor ``[B, T, T, 1, D]``: entry ``[b, q, j]`` is the state at
            time ``t_q`` of the trajectory leaving ``x_j`` at ``t_j`` — the
            same quantity as :meth:`ODELinear.forward` with ``'last'``.
        """
        T_len = t.shape[1]
        if self.linear_type == "before":
            x = self.lin_outside(x)

        if self.training:
            fwd, bwd = self._sweeps(x, t)
        else:
            with torch.no_grad():
                fwd, bwd = self._sweeps(x, t)

        idx = torch.arange(T_len, device=x.device)
        lower = (idx[None, :] <= idx[:, None])[None, :, :, None]  # [1, Q, T, 1]: j <= q
        y = torch.where(lower, fwd, bwd)                           # [B, Q, T, D]

        if self.linear_type == "after":
            y = self.lin_outside(y)
        y = y.unsqueeze(-2)                                        # [B, Q, T, 1, D]

        if not self.norm:
            scale = (t.unsqueeze(-1) - t.unsqueeze(-2)).unsqueeze(-1).unsqueeze(-1)
            y = y * scale
        return y


# ======================================================================
# InterpLinear — Q projection through interpolation path
# ======================================================================

class InterpLinear(nn.Module):
    """Project queries through piecewise-linear interpolation.

    Instead of ODE integration, the query projection evaluates a
    continuous interpolation of the linearly-projected input at the
    desired time stamps.

    Args:
        d_model: Model dimension.
        d_out: Output dimension. Defaults to ``d_model``.
        args_interp: Interpolation configuration dict/object.
        norm: Whether to normalise by interval length.
    """

    def __init__(
        self,
        d_model: int,
        d_out: int | None = None,
        args_interp: object | None = None,
        norm: bool = True,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        d_out = d_out or d_model
        self.d_model = d_model
        self.norm = norm

        linear_type = getattr(args_interp, "linear_type", "inside")
        approximate_method = getattr(args_interp, "approximate_method", "last")
        nlinspace = getattr(args_interp, "nlinspace", 1)
        atol = getattr(args_interp, "itol", 1e-2)

        if linear_type != "inside":
            self.lin_outside = nn.Linear(d_model, d_out)
            nn.init.xavier_uniform_(self.lin_outside.weight)

        self.gauss_weight: Dict[int, torch.Tensor] = {
            1: torch.tensor([2.0]),
            2: torch.tensor([1.0, 1.0]),
            3: torch.tensor([0.55555, 0.88888, 0.55555]),
            4: torch.tensor([0.34785, 0.65214, 0.65214, 0.34785]),
            5: torch.tensor([0.23692, 0.47863, 0.56888, 0.47863, 0.23692]),
        }
        self.gauss_legendre: Dict[int, torch.Tensor] = {
            1: torch.tensor([0.0]),
            2: torch.tensor([-0.57735, 0.57735]),
            3: torch.tensor([-0.77459, 0.0, 0.77459]),
            4: torch.tensor([-0.86113, -0.33998, 0.33998, 0.86113]),
            5: torch.tensor([-0.90618, -0.53846, 0.0, 0.53846, 0.90618]),
        }

        self.nlinspace = nlinspace
        self.approximate_method = approximate_method
        self.linear_type = linear_type
        if self.approximate_method == "bilinear":
            self.nlinspace = 1
        self.atol = atol

    def _pre_integrals(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute interpolation coefficients.

        Args:
            x: Hidden state ``[B, T, D]``.
            t: Times ``[B, T]``.

        Returns:
            Tuple of ``(coeffs, time_stamps)``.
        """
        # Use the first sample's times as the common grid
        # (assuming regular time stamps across batch for simplicity)
        tt = t[0]  # [T]

        coeffs = _linear_interpolation_coeffs(x, tt)
        return coeffs, tt

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Forward: compute interpolation-based Q projection.

        Args:
            x: Hidden state ``[B, T, D]``.
            t: Times ``[B, T]``.

        Returns:
            Tensor ``[B, T, T, K, D]``.
        """
        T_len, Q = t.shape[1], t.shape[1]

        if self.linear_type == "before":
            x = self.lin_outside(x)

        coeffs, intervals = self._pre_integrals(x, t)
        X = _LinearInterpolation(coeffs, intervals)

        t0 = t.unsqueeze(-2).repeat(1, Q, 1)       # [B, Q, T]
        t1 = t.unsqueeze(-1).repeat(1, 1, T_len)   # [B, Q, T]

        if self.approximate_method == "bilinear":
            interp_t = torch.cat((t0.unsqueeze(-1), t1.unsqueeze(-1)), dim=-1)
        elif self.approximate_method == "gauss":
            rates = self.gauss_legendre[self.nlinspace].to(t0.device)
            interp_t = t0.unsqueeze(-1) + (
                (t1.unsqueeze(-1) - t0.unsqueeze(-1)) * (rates + 1) / 2
            )
        else:
            interp_t = t1.unsqueeze(-1)  # [B, Q, T, 1]

        # Discretise to grid indices
        discret_t = (interp_t / (self.atol + 1e-10)).long()

        # Build fine evaluation grid
        t_max = t.max().item()
        n_grid = int(t_max / self.atol + 6)
        linspace_t = torch.linspace(0, t_max + 5 * self.atol, n_grid, device=x.device)
        interp_f = X.evaluate(linspace_t)  # [B, n_grid, D]

        # Clamp indices
        discret_t = discret_t.clamp(0, n_grid - 1)

        # Gather interpolated values
        B = x.shape[0]
        flat_idx = discret_t.reshape(B, -1)  # [B, Q*T*K]
        batch_idx = torch.arange(B, device=x.device).unsqueeze(-1).expand_as(flat_idx)

        result = interp_f[batch_idx.reshape(-1), flat_idx.reshape(-1), :]
        K = interp_t.shape[-1]
        result = result.reshape(B, Q, T_len, K, self.d_model)

        if self.linear_type == "after":
            result = self.lin_outside(result)

        if self.approximate_method == "bilinear":
            result = result * 0.5
        elif self.approximate_method == "gauss":
            w = self.gauss_weight[self.nlinspace].to(x.device).reshape(1, 1, 1, -1, 1)
            result = result * w * 0.5
        # else: "last" — already only 1 point

        if not self.norm:
            scale = (t1 - t0).unsqueeze(-1).unsqueeze(-1)
            result = result * scale

        return result


# ======================================================================
# Scaled Dot-Product Attention (continuous-time)
# ======================================================================

class ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention for ODE-projected tensors.

    Operates on 6-D tensors (with ODE quadrature dimension) by
    reducing the inner product along the quadrature and feature
    dimensions.

    Args:
        temperature: Scaling temperature (typically ``sqrt(d_k)``).
        attn_dropout: Dropout probability for attention weights.
    """

    def __init__(self, temperature: float, attn_dropout: float = 0.2):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute continuous-time attention.

        Args:
            q: Query tensor ``[B, n_head, T, T, K, d_k]``.
            k: Key tensor ``[B, n_head, T, T, K, d_k]``.
            v: Value tensor ``[B, n_head, T, T, K, d_k]``.
            mask: Optional mask ``[B, 1, T, T]``.

        Returns:
            Tuple of ``(output, attn_weights)`` where output has shape
            ``[B, n_head, T, d_k]``.
        """
        # Sum over quadrature (K) and feature (d_k) dims for attention logits
        attn = (q / self.temperature * k).sum(dim=-1).sum(dim=-1)
        # attn: [B, n_head, T, T]

        if mask is not None:
            attn = attn.masked_fill(mask, -1e9)

        attn = self.dropout(F.softmax(attn, dim=-1))

        # Weighted sum: reduce over keys and quadrature dims
        # v.sum(dim=-2): [B, n_head, T, T, d_k] → sum over K
        output = (attn.unsqueeze(-1) * v.sum(dim=-2)).sum(dim=-2)
        # output: [B, n_head, T, d_k]
        return output, attn


# ======================================================================
# Multi-Head Attention
# ======================================================================

class MultiHeadAttention(nn.Module):
    """Multi-head attention with ODE-based K/V and interpolation-based Q.

    This is the core attention layer of ContiFormer. Queries are
    projected through ``InterpLinear`` (interpolation path), while
    Keys and Values go through ``ODELinear`` (ODE integration).

    Args:
        n_head: Number of attention heads.
        d_model: Total model dimension.
        d_k: Key dimension per head.
        d_v: Value dimension per head.
        dropout: Dropout rate.
        normalize_before: Use pre-layer-norm if ``True``.
        args_ode: ODE/interpolation configuration object.
    """

    def __init__(
        self,
        n_head: int,
        d_model: int,
        d_k: int,
        d_v: int,
        dropout: float = 0.1,
        normalize_before: bool = True,
        args_ode: object | None = None,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.normalize_before = normalize_before
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        assert d_model == n_head * d_k, (
            f"d_model ({d_model}) must equal n_head * d_k ({n_head} * {d_k})"
        )
        assert d_model == n_head * d_v, (
            f"d_model ({d_model}) must equal n_head * d_v ({n_head} * {d_v})"
        )

        # Q uses interpolation, K and V use ODE.  ``trajectory_mode`` selects
        # how the pairwise ODE projections are computed: one solve per pair
        # (original) or one trajectory per start point (ContiFormer-fast).
        trajectory_mode = getattr(args_ode, "trajectory_mode", "pairwise")
        if trajectory_mode == "pairwise":
            kv_cls = ODELinear
        elif trajectory_mode == "shared":
            kv_cls = SharedTrajectoryODELinear
        else:
            raise ValueError(
                "trajectory_mode must be 'pairwise' or 'shared', "
                f"got '{trajectory_mode}'."
            )
        self.w_qs = InterpLinear(d_model, n_head * d_k, args_ode)
        self.w_ks = kv_cls(d_model, n_head * d_k, args_ode)
        self.w_vs = kv_cls(d_model, n_head * d_v, args_ode)

        self.fc = nn.Linear(d_v * n_head, d_model)
        nn.init.xavier_uniform_(self.fc.weight)

        self.attention = ScaledDotProductAttention(
            temperature=d_k ** 0.5,
            attn_dropout=dropout,
        )

        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        t: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            q: Query tensor ``[B, T, D]``.
            k: Key tensor ``[B, T, D]``.
            v: Value tensor ``[B, T, D]``.
            t: Time stamps ``[B, T]``.
            mask: Optional attention mask.

        Returns:
            Tuple of ``(output, attn_weights)``.
        """
        d_k, n_head = self.d_k, self.n_head
        sz_b, len_q = q.size(0), q.size(1)
        len_k, len_v = k.size(1), v.size(1)

        residual = q
        if self.normalize_before:
            q = self.layer_norm(q)

        # Project through ODE / interpolation: [B, T, T, K, D]
        q = self.w_qs(q, t).view(sz_b, len_q, len_q, -1, n_head, d_k)
        k = self.w_ks(k, t).view(sz_b, len_k, len_k, -1, n_head, d_k)
        v = self.w_vs(v, t).view(sz_b, len_v, len_v, -1, n_head, d_k)

        # Rearrange for attention: [B, n_head, T, T, K, d_k]
        q = q.permute(0, 4, 1, 2, 3, 5)
        k = k.permute(0, 4, 1, 2, 3, 5)
        v = v.permute(0, 4, 1, 2, 3, 5)

        if mask is not None:
            mask = mask.unsqueeze(1)  # for head axis broadcasting

        output, attn = self.attention(q, k, v, mask=mask)

        # Merge heads: [B, n_head, T, d_k] → [B, T, d_model]
        output = output.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        output = self.dropout(self.fc(output))
        output += residual

        if not self.normalize_before:
            output = self.layer_norm(output)

        return output, attn


# ======================================================================
# Position-wise Feed-Forward Network
# ======================================================================

class PositionwiseFeedForward(nn.Module):
    """Two-layer position-wise feed-forward network.

    Applies ``GELU → Dropout → Linear → Dropout`` with a residual
    connection and layer normalisation (pre- or post-).

    Args:
        d_in: Input (and output) dimension.
        d_hid: Hidden dimension.
        dropout: Dropout probability.
        normalize_before: Whether to apply LayerNorm before the FFN.
    """

    def __init__(
        self,
        d_in: int,
        d_hid: int,
        dropout: float = 0.1,
        normalize_before: bool = True,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.normalize_before = normalize_before
        self.w_1 = nn.Linear(d_in, d_hid)
        self.w_2 = nn.Linear(d_hid, d_in)
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor ``[B, T, D]``.

        Returns:
            Output tensor ``[B, T, D]``.
        """
        residual = x
        if self.normalize_before:
            x = self.layer_norm(x)

        x = F.gelu(self.w_1(x))
        x = self.dropout(x)
        x = self.w_2(x)
        x = self.dropout(x)
        x = x + residual

        if not self.normalize_before:
            x = self.layer_norm(x)
        return x
