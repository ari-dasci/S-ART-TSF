"""
Neural ODE components for ContiFormer.

This module implements the continuous-time dynamics required by
ContiFormer's attention mechanism, including time-dependent linear
layers, a fixed-step ODE solver (RK4 / Euler / Midpoint), and the
``TimeVariableODE`` wrapper that maps arbitrary time intervals to
a canonical ``[-1, 1]`` domain before integration.

All ODE-related functionality is implemented natively using PyTorch,
avoiding external dependencies such as ``torchdiffeq``.

Based on: https://github.com/microsoft/physiopro
          (physiopro/module/ode.py)
"""

from __future__ import annotations

from inspect import signature
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


# ======================================================================
# Time-dependent linear layers
# ======================================================================

class ConcatLinear(nn.Module):
    """Linear layer with additive time-dependent bias.

    Computes ``W·x + b_time(t)`` where ``b_time`` is a learned
    function of the scalar time ``t``.

    Args:
        dim_in: Input dimension.
        dim_out: Output dimension.
    """

    def __init__(self, dim_in: int, dim_out: int):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self._layer = nn.Linear(dim_in, dim_out)
        self._hyper_bias = nn.Linear(1, dim_out, bias=False)
        self._hyper_bias.weight.data.fill_(0.0)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            t: Time tensor (scalar or broadcastable).
            x: Input tensor ``[..., dim_in]``.

        Returns:
            Output tensor ``[..., dim_out]``.
        """
        return self._layer(x) + self._hyper_bias(t.view(-1, 1))


class ConcatSquashLinear(nn.Module):
    """Linear layer with multiplicative gating and additive bias from time.

    Computes ``W·x * σ(gate(t)) + b_time(t)``.

    Args:
        dim_in: Input dimension.
        dim_out: Output dimension.
    """

    def __init__(self, dim_in: int, dim_out: int):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self._layer = nn.Linear(dim_in, dim_out)
        self._hyper_bias = nn.Linear(1, dim_out, bias=False)
        self._hyper_gate = nn.Linear(1, dim_out)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            t: Time tensor.
            x: Input tensor ``[..., dim_in]``.

        Returns:
            Output tensor ``[..., dim_out]``.
        """
        return (
            self._layer(x) * torch.sigmoid(self._hyper_gate(t.view(-1, 1)))
            + self._hyper_bias(t.view(-1, 1))
        )


# ======================================================================
# Differential equation wrappers
# ======================================================================

class DiffEqWrapper(nn.Module):
    """Wrap a module so it always accepts ``(t, x)`` as input.

    If the wrapped module's ``forward`` takes one argument it receives
    only ``x``; if it takes two it receives ``(t, x)``.

    Args:
        module: The module to wrap.
    """

    def __init__(self, module: nn.Module):
        """Build the module; see the class docstring for the arguments.

        Raises:
            ValueError: If ``module.forward`` takes neither ``(t, y)`` nor ``(y,)``.
        """
        super().__init__()
        self.module = module
        # Inspect the wrapped signature once.  This wrapper is called on every
        # ODE function evaluation (thousands per forward pass), and
        # ``inspect.signature`` is far too slow to run on each call.
        n_params = len(signature(module.forward).parameters)
        if n_params not in (1, 2):
            raise ValueError(
                "Differential equation needs to either take (t, y) or (y,) "
                "as input."
            )
        self._takes_time = n_params == 2

    def forward(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            t: Time tensor.
            y: State tensor.

        Returns:
            Derivative tensor.
        """
        if self._takes_time:
            return self.module(t, y)
        return self.module(y)


class SequentialDiffEq(nn.Module):
    """Sequential chain of differential-equation layers.

    Each layer is automatically wrapped with :class:`DiffEqWrapper`.

    Args:
        *layers: Variable number of ``nn.Module`` layers.
    """

    def __init__(self, *layers: nn.Module):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.layers = nn.ModuleList([DiffEqWrapper(layer) for layer in layers])

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through all layers.

        Args:
            t: Time tensor.
            x: State tensor.

        Returns:
            Output tensor.
        """
        for layer in self.layers:
            x = layer(t, x)
        return x


# ======================================================================
# Activation functions (time-dependent and standard)
# ======================================================================

class TimeDependentSwish(nn.Module):
    """Time-dependent Swish activation: ``x * σ(x * β(t))``.

    Args:
        dim: Dimensionality of the input.
    """

    def __init__(self, dim: int):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.dim = dim
        self.beta = nn.Sequential(
            nn.Linear(1, min(64, dim * 4)),
            nn.Softplus(),
            nn.Linear(min(64, dim * 4), dim),
            nn.Softplus(),
        )

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            t: Time tensor.
            x: Input tensor.

        Returns:
            Activated tensor.
        """
        beta = self.beta(t.reshape(-1, 1))
        return x * torch.sigmoid_(x * beta)


ACTFNS: Dict[str, object] = {
    "softplus": (lambda dim: nn.Softplus()),
    "tanh": (lambda dim: nn.Tanh()),
    "swish": TimeDependentSwish,
    "relu": (lambda dim: nn.ReLU()),
    "leakyrelu": (lambda dim: nn.LeakyReLU()),
    "sigmoid": (lambda dim: nn.Sigmoid()),
}
"""Registry of activation functions (keyed by name)."""

LAYERTYPES: Dict[str, type] = {
    "concatsquash": ConcatSquashLinear,
    "concat": ConcatLinear,
    "concatlinear": ConcatLinear,
}
"""Registry of time-dependent layer types."""


# ======================================================================
# Energy regularisation (autograd wrapper)
# ======================================================================

class WrapRegularization(torch.autograd.Function):
    """Attach an energy regularisation scalar to the forward graph.

    During backward the gradient of the energy term flows through
    while the state gradients pass through unmodified.
    """

    @staticmethod
    def forward(ctx, reg: torch.Tensor, *x):  # type: ignore[override]
        """Pass ``x`` through unchanged and keep ``reg`` for the backward pass.

        Args:
            ctx: Autograd context.
            reg: Regularisation term.
            *x: Tensors returned unchanged.

        Returns:
            ``x``.
        """
        ctx.save_for_backward(reg)
        return x

    @staticmethod
    def backward(ctx, *grad_x):  # type: ignore[override]
        """Return a gradient of one for ``reg`` and pass the other gradients through.

        Args:
            ctx: Autograd context.
            *grad_x: Gradients of the outputs.

        Returns:
            ``(ones_like(reg), *grad_x)``.
        """
        (reg,) = ctx.saved_tensors
        return (torch.ones_like(reg), *grad_x)


# ======================================================================
# Native fixed-step ODE solvers
# ======================================================================

def _euler_step(
    func, t: torch.Tensor, y: tuple, dt: torch.Tensor
) -> tuple:
    """Single Euler step for a tuple state.

    Args:
        func: ODE right-hand side ``dy/dt = func(t, y)``.
        t: Current time.
        y: Current state (tuple of tensors).
        dt: Step size.

    Returns:
        New state tuple after one Euler step.
    """
    dy = func(t, y)
    return tuple(yi + dt_i * dyi for yi, dyi, dt_i in _broadcast_dt(y, dy, dt))


def _midpoint_step(
    func, t: torch.Tensor, y: tuple, dt: torch.Tensor
) -> tuple:
    """Single midpoint (RK2) step.

    Args:
        func: ODE right-hand side.
        t: Current time.
        y: Current state (tuple).
        dt: Step size.

    Returns:
        New state tuple.
    """
    half_dt = 0.5 * dt
    k1 = func(t, y)
    y_mid = tuple(yi + half_dt_i * k1i for yi, k1i, half_dt_i in _broadcast_dt(y, k1, half_dt))
    k2 = func(t + half_dt, y_mid)
    return tuple(yi + dt_i * k2i for yi, k2i, dt_i in _broadcast_dt(y, k2, dt))


def _rk4_step(
    func, t: torch.Tensor, y: tuple, dt: torch.Tensor
) -> tuple:
    """Single classical RK4 step.

    Args:
        func: ODE right-hand side.
        t: Current time.
        y: Current state (tuple).
        dt: Step size.

    Returns:
        New state tuple.
    """
    half_dt = 0.5 * dt
    k1 = func(t, y)
    y2 = tuple(yi + h * k1i for yi, k1i, h in _broadcast_dt(y, k1, half_dt))
    k2 = func(t + half_dt, y2)
    y3 = tuple(yi + h * k2i for yi, k2i, h in _broadcast_dt(y, k2, half_dt))
    k3 = func(t + half_dt, y3)
    y4 = tuple(yi + h * k3i for yi, k3i, h in _broadcast_dt(y, k3, dt))
    k4 = func(t + dt, y4)
    return tuple(
        yi + (dt_i / 6.0) * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
        for yi, k1i, k2i, k3i, k4i, dt_i in zip(y, k1, k2, k3, k4, _expand_dt(y, dt))
    )


def _broadcast_dt(y: tuple, dy: tuple, dt) -> list:
    """Broadcast dt to match each tensor in y/dy."""
    results = []
    for yi, dyi in zip(y, dy):
        if isinstance(dt, torch.Tensor) and dt.ndim == 0:
            results.append((yi, dyi, dt))
        else:
            # dt may be a scalar
            results.append((yi, dyi, dt))
    return results


def _expand_dt(y: tuple, dt) -> list:
    """Expand dt for each element in the state tuple."""
    return [dt] * len(y)


_SOLVERS = {
    "euler": _euler_step,
    "midpoint": _midpoint_step,
    "rk4": _rk4_step,
}


def odeint_fixed(
    func,
    y0: tuple,
    t_span: torch.Tensor,
    method: str = "rk4",
    step_size: float = 0.1,
    checkpoint_steps: bool = False,
) -> tuple:
    """Fixed-step ODE integrator that saves state at specified timestamps.

    This is a lightweight replacement for ``torchdiffeq.odeint_adjoint``
    that only supports fixed-step methods (Euler, Midpoint, RK4).

    Plain backpropagation through a fixed-step solver stores the
    activations of every function evaluation, so memory grows linearly
    with the number of steps.  ``checkpoint_steps=True`` wraps each solver
    step in :func:`torch.utils.checkpoint.checkpoint`: only the state
    between steps is kept and each step is recomputed during the backward
    pass.  This plays the role of the adjoint method used by the original
    implementation (bounded activation memory) while keeping exact
    discrete gradients.

    Args:
        func: ODE right-hand side ``func(t, state)`` returning a
            tuple of derivatives matching the structure of ``y0``.
        y0: Initial state as a tuple of tensors.
        t_span: 1-D tensor of strictly increasing time stamps at which
            to save the solution.
        method: Solver method (``'rk4'``, ``'euler'``, ``'midpoint'``).
        step_size: Step size for the fixed-step solver.
        checkpoint_steps: Recompute each step in the backward pass instead
            of storing its activations.  Only has an effect when autograd
            is recording.

    Returns:
        Tuple of tensors, each with leading dimension ``len(t_span)``
        containing the saved states.
    """
    solver = _SOLVERS.get(method)
    if solver is None:
        raise ValueError(
            f"Unknown ODE method '{method}'. Choose from {list(_SOLVERS.keys())}."
        )

    use_ckpt = checkpoint_steps and torch.is_grad_enabled()

    def _step(t_now: float, dt: float, *state: torch.Tensor) -> tuple:
        """Advance ``state`` by one solver step of size ``dt`` from ``t_now``."""
        return solver(func, t_now, state, dt)

    # The canonical time grid is a handful of known values, so the stepping
    # loop runs on Python floats.  Comparing device tensors here forced a
    # GPU->CPU synchronisation on every step.
    times = [float(v) for v in t_span.tolist()]

    # Collect solutions at each save point
    saves = [[] for _ in y0]
    y = y0
    t_current = times[0]

    # Save initial state
    for i, yi in enumerate(y):
        saves[i].append(yi.clone())

    for t_target in times[1:]:
        # Integrate from t_current to t_target with fixed steps
        while t_current < t_target - 1e-8:
            dt = min(step_size, t_target - t_current)
            if use_ckpt:
                y = checkpoint(_step, t_current, dt, *y, use_reentrant=False)
            else:
                y = _step(t_current, dt, *y)
            t_current = t_current + dt

        t_current = t_target
        for i, yi in enumerate(y):
            saves[i].append(yi.clone())

    # Stack along time dimension
    return tuple(torch.stack(s, dim=0) for s in saves)


# ======================================================================
# TimeVariableODE
# ======================================================================

class TimeVariableODE(nn.Module):
    """ODE integration with variable start/end times.

    Maps the integration interval ``[t0, t1]`` (per-sample) to a
    canonical domain ``[-1, 1]`` and solves the transformed ODE using
    a fixed-step solver.

    This is a self-contained replacement for the ``torchdiffeq``-based
    implementation in the original PhysioPro codebase.

    Args:
        func: The ODE function (a :class:`SequentialDiffEq`).
        atol: Absolute tolerance / step size. Default: 1e-6
        rtol: Relative tolerance (stored, not used by the fixed-step
            solver). Default: 1e-6
        method: Solver method. Default: ``'rk4'``
        energy_regularization: Weight for the energy term. Default: 0.01
        regularize: Whether to apply energy regularisation.
            Default: ``False``
        gradient_checkpointing: Recompute each solver step during the
            backward pass (bounded training memory).  Default: ``False``
    """

    START_TIME: float = -1.0
    END_TIME: float = 1.0

    def __init__(
        self,
        func: nn.Module,
        atol: float = 1e-6,
        rtol: float = 1e-6,
        method: str = "rk4",
        energy_regularization: float = 0.01,
        regularize: bool = False,
        gradient_checkpointing: bool = False,
    ):
        """Build the module; see the class docstring for the arguments."""
        super().__init__()
        self.func = func
        self.gradient_checkpointing = gradient_checkpointing
        self.atol = atol
        self.rtol = rtol
        self.method = method
        self.energy_regularization = energy_regularization
        self.regularize = regularize

        # Gauss-Legendre quadrature nodes for integration
        self.gauss_legendre: Dict[int, torch.Tensor] = {
            1: torch.tensor([-1.0, 0.0, 1.0]),
            2: torch.tensor([-1.0, -0.57735, 0.57735, 1.0]),
            3: torch.tensor([-1.0, -0.77459, 0.0, 0.77459, 1.0]),
            4: torch.tensor([-1.0, -0.86113, -0.33998, 0.33998, 0.86113, 1.0]),
            5: torch.tensor([-1.0, -0.90618, -0.53846, 0.0, 0.53846, 0.90618, 1.0]),
        }

    def _make_rhs(self, t0: torch.Tensor, t1: torch.Tensor, ndim: int):
        """Build the ODE right-hand side in the canonical time domain.

        Maps ``s ∈ [-1, 1]`` back to ``t ∈ [t0, t1]`` and evaluates the ODE
        function, scaling the derivative by the time ratio.

        ``t0`` and ``t1`` are constants of the integration, so they are
        captured here instead of being carried (with zero derivative) in the
        solver state; the per-row ratio is computed once rather than on every
        evaluation.  The integrated state is ``(x,)``, or ``(energy, x)``
        when energy regularisation is on — the energy term is only computed
        when it is used.  The arithmetic applied to ``x`` is unchanged.

        Args:
            t0: Start times ``[n]``.
            t1: End times ``[n]``.
            ndim: Number of dimensions of the state ``x``.

        Returns:
            Callable ``rhs(s, state) -> derivatives`` for :func:`odeint_fixed`.
        """
        ratio = (t1 - t0) / (self.END_TIME - self.START_TIME)
        ratio_col = ratio.reshape(-1, *([1] * (ndim - 1)))

        def rhs(s: float, state: tuple) -> tuple:
            """Derivative of the solver state at canonical time ``s``."""
            x = state[-1]
            t = (s - self.START_TIME) * ratio + t0
            dx = self.func(t, x) * ratio_col
            if self.regularize:
                d_energy = torch.sum(dx * dx) / max(x.numel(), 1)
                return (d_energy, dx)
            return (dx,)

        return rhs

    def integrate(
        self,
        t0: torch.Tensor,
        t1: torch.Tensor,
        x0: torch.Tensor,
        nlinspace: int = 1,
        gauss: bool = False,
    ) -> torch.Tensor:
        """Integrate the ODE from ``t0`` to ``t1`` starting at ``x0``.

        Args:
            t0: Start times of shape ``[n]``.
            t1: End times of shape ``[n]``.
            x0: Initial state of shape ``[n, d]``.
            nlinspace: Number of save points. Default: 1
            gauss: Whether to use Gauss-Legendre quadrature nodes.

        Returns:
            Solution tensor of shape ``[K, n, d]`` where ``K`` is the
            number of quadrature points.
        """
        if gauss:
            save_t = self.gauss_legendre[nlinspace].to(t0.device, dtype=t0.dtype)
        else:
            save_t = torch.linspace(
                self.START_TIME, self.END_TIME, nlinspace + 1,
                device=t0.device, dtype=t0.dtype,
            )

        # Checkpointing only matters while training (eval detaches dx).
        use_ckpt = (
            self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        )

        def _solve(t0_: torch.Tensor, t1_: torch.Tensor, x0_: torch.Tensor) -> tuple:
            """Run the fixed-step solver from ``x0_`` over ``save_t``."""
            if self.regularize:
                y0 = (torch.zeros(1, device=x0_.device, dtype=x0_.dtype), x0_)
            else:
                y0 = (x0_,)
            return odeint_fixed(
                self._make_rhs(t0_, t1_, x0_.ndim),
                y0,
                save_t,
                method=self.method,
                step_size=self.atol,
                checkpoint_steps=use_ckpt,
            )

        if not self.training:
            # Inference: gradients never flow through the ODE in eval mode
            # (the original implementation detached the derivative), so the
            # solve runs without recording an autograd graph.
            with torch.no_grad():
                solution = _solve(t0, t1, x0)
        elif use_ckpt:
            # Two-level checkpointing.  The inner level (per solver step,
            # inside odeint_fixed) keeps only the state between steps.  This
            # outer level keeps only the inputs of the whole integration and
            # re-runs it during backward, so the per-step states of one
            # integration are alive at a time instead of those of every
            # ODELinear in every encoder layer simultaneously.
            solution = checkpoint(_solve, t0, t1, x0, use_reentrant=False)
        else:
            solution = _solve(t0, t1, x0)
        xs = solution[-1]
        energy = solution[0] if self.regularize else None

        if gauss:
            xs = xs[1:-1, ...]

        if self.regularize:
            reg = energy[-1] * self.energy_regularization
            result = WrapRegularization.apply(reg, xs)
            return result[0]
        return xs


# ======================================================================
# Factory: build_fc_odefunc
# ======================================================================

def build_fc_odefunc(
    dim: int = 2,
    hidden_dims: Optional[List[int]] = None,
    out_dim: Optional[int] = None,
    actfn: str = "softplus",
    layer_type: str = "concat",
    zero_init: bool = True,
) -> SequentialDiffEq:
    """Build a fully-connected ODE function network.

    Creates a ``SequentialDiffEq`` of time-dependent linear layers
    interleaved with activation functions.

    Args:
        dim: Input dimension.
        hidden_dims: List of hidden dimensions. If ``None``, a single
            ``dim → out_dim`` layer is created.
        out_dim: Output dimension. Defaults to the last hidden dim.
        actfn: Activation function name.
        layer_type: Time-dependent layer type name.
        zero_init: Whether to zero-initialise the last layer's weights.

    Returns:
        A :class:`SequentialDiffEq` instance.
    """
    assert layer_type in LAYERTYPES, (
        f"layer_type must be one of {list(LAYERTYPES.keys())} "
        f"but was given '{layer_type}'"
    )
    layer_fn = LAYERTYPES[layer_type]

    if layer_type == "concatlinear":
        hidden_dims = None

    if hidden_dims is not None:
        out_dim = out_dim or hidden_dims[-1]
        dims = [dim] + list(hidden_dims)
        layers: list = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers.append(layer_fn(d_in, d_out))
            layers.append(ACTFNS[actfn](d_out))
        layers.append(layer_fn(hidden_dims[-1], out_dim))
        layers.append(ACTFNS[actfn](out_dim))
    else:
        out_dim = out_dim or dim
        layers = [layer_fn(dim, out_dim), ACTFNS[actfn](out_dim)]

    if zero_init:
        for m in layers[-2].modules():
            if isinstance(m, nn.Linear):
                m.weight.data.fill_(0)
                if m.bias is not None:
                    m.bias.data.fill_(0)

    return SequentialDiffEq(*layers)
