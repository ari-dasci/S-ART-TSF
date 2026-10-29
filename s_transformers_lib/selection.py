"""Model selection: which models fit a forecasting task, and why.

Answers the question an agent asks first, *which model?*, from a description
of the task, in two separate stages. Feasibility comes from the declared
capabilities. The order comes from measured evidence: by default the ranking of
the benchmark shipped with the library (``runtime_evidence.json``), in the
scenario that matches the task's horizon, or the ranks the caller provides.
Every candidate's ``why`` says which ordering was used, and the benchmark was
measured on public datasets, so a backtest on the user's own series remains the
way to confirm the choice. With ``scenario=None`` and no ranks the order is a
documented convention (pretrained models first, then alphabetical) that the
``why`` field admits is not an accuracy ranking.

No model is imported, so this is cheap enough to call from an agent tool.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .interfaces.capabilities import ModelCapabilities, load_capabilities
from .model_cards import benchmark_ranks, load_benchmark_evidence, load_model_docs


@dataclass(frozen=True)
class TaskDescriptor:
    """A forecasting task, as a person or an agent would describe it.

    Attributes:
        horizon: Number of future steps to forecast.
        n_channels: Number of series (columns) forecast together. ``None``
            means "not stated"; ``1`` makes the task univariate.
        multivariate: The series are forecast together as one multivariate
            input. Ignored when ``univariate`` is set or ``n_channels == 1``.
        exogenous: The task provides exogenous covariates that the model must use.
        irregular: The observations are irregularly spaced in time.
        univariate: A single series is forecast.
        zero_shot_only: Keep only pretrained models that forecast without training.
    """

    horizon: int
    n_channels: int | None = None
    multivariate: bool = True
    exogenous: bool = False
    irregular: bool = False
    univariate: bool = False
    zero_shot_only: bool = False

    def __post_init__(self) -> None:
        """Validate the descriptor."""
        if self.horizon < 1:
            raise ValueError("horizon must be a positive number of steps.")
        if self.n_channels is not None and self.n_channels < 1:
            raise ValueError("n_channels must be positive when given.")

    @property
    def is_univariate(self) -> bool:
        """``True`` if the task forecasts a single series."""
        return self.univariate or self.n_channels == 1

    @property
    def is_multivariate(self) -> bool:
        """``True`` if several series are forecast together."""
        return not self.is_univariate and self.multivariate


def infeasibility_reason(caps: ModelCapabilities, task: TaskDescriptor) -> str | None:
    """Return why a model cannot run ``task``, or ``None`` if it can.

    Args:
        caps: The model's declared capabilities.
        task: The task.

    Returns:
        A short reason, or ``None`` when the model is feasible.
    """
    if task.irregular and not caps.requires_irregular_times:
        return "needs regularly sampled inputs"
    if not task.irregular and caps.requires_irregular_times:
        return "only handles irregularly sampled series"
    if task.exogenous and not (caps.requires_exogenous or caps.family == "exogenous_aware"):
        return "does not use exogenous covariates"
    if not task.exogenous and caps.requires_exogenous:
        return "requires exogenous covariates"
    if task.is_univariate and not caps.supports_univariate:
        return "does not support univariate series"
    # Regular multivariate support only matters for regularly sampled tasks.
    if not task.irregular and task.is_multivariate and not caps.supports_regular_mts:
        return "does not support regular multivariate series"
    if task.zero_shot_only and not caps.is_pretrained_zeroshot:
        return "needs training (zero_shot_only was requested)"
    return None


def _horizon_note(name: str, horizon: int) -> str | None:
    """Return a warning if ``horizon`` exceeds the model's native prediction length."""
    native = load_model_docs().get(name, {}).get("requirements", {}).get("native_prediction_length")
    if native and horizon > native:
        return f"horizon {horizon} exceeds its native {native} steps; longer forecasts are extrapolated autoregressively"
    return None


# Longest horizon of the short-horizon scenario (M4 hourly forecasts 48 steps).
SHORT_HORIZON_MAX = 48


def benchmark_scenario(task: TaskDescriptor) -> str:
    """Return the benchmark scenario whose ranking fits ``task``.

    Horizons up to :data:`SHORT_HORIZON_MAX` steps use the short-horizon
    ranking (M4), longer ones the long-horizon ranking.

    Args:
        task: The task.

    Returns:
        ``"short_horizon"`` or ``"long_horizon"``.
    """
    return "short_horizon" if task.horizon <= SHORT_HORIZON_MAX else "long_horizon"


def _benchmark_note(entry: dict[str, Any], scenario: str) -> str:
    """Describe one model's result in ``scenario`` in a short phrase."""
    result = entry[scenario]
    text = (f"{scenario.replace('_', '-')} benchmark: position {result['position']} of {result['of']}, "
            f"mean rank {result['mean_rank']:.2f}")
    if result.get("tied_with_best"):
        text += ", statistically tied with the best"
    return text


def recommend_models(
    task: TaskDescriptor,
    *,
    ranks: dict[str, float] | None = None,
    scenario: str | None = "auto",
    top_k: int = 5,
    check_availability: bool = False,
) -> list[dict[str, Any]]:
    """Return the models that can run ``task``, best first, each with the reason.

    Args:
        task: The task to match.
        ranks: ``{model_name: mean_rank}`` from your own leaderboard (lower is
            better). When given, it overrides the shipped benchmark; models
            without a rank go last.
        scenario: Which shipped benchmark ranking orders the candidates:
            ``"auto"`` (from the horizon, see :func:`benchmark_scenario`),
            ``"long_horizon"``, ``"short_horizon"``, or ``None`` for the
            convention (pretrained first, then alphabetical).
        top_k: Maximum number of candidates.
        check_availability: Also check that each pretrained model can run in
            this environment (packages, Python, weights) and drop the ones that
            cannot. See :func:`s_transformers_lib.availability.check_availability`.

    Returns:
        A list of dicts with ``name``, ``family``, ``is_pretrained_zeroshot``,
        ``needs_training``, ``summary``, ``why``, ``notes`` and ``benchmark``
        (the model's ranks in both scenarios and its measured cost; empty for a
        model the benchmark did not rank), and ``availability`` when
        ``check_availability`` is set.

    Raises:
        ValueError: If ``scenario`` is not one of the accepted values.
    """
    if scenario == "auto":
        scenario = benchmark_scenario(task)
    if scenario is not None and scenario not in ("long_horizon", "short_horizon"):
        raise ValueError(f"scenario must be 'auto', 'long_horizon', 'short_horizon' or None, got {scenario!r}")
    docs = load_model_docs()
    feasible = [
        (name, caps)
        for name, caps in sorted(load_capabilities().items())
        if infeasibility_reason(caps, task) is None
    ]

    if check_availability:
        from .availability import check_availability as _check  # noqa: PLC0415

        checked = {name: _check(name) for name, caps in feasible if caps.is_pretrained_zeroshot}
        feasible = [
            (name, caps) for name, caps in feasible
            if not caps.is_pretrained_zeroshot or checked[name].can_forecast_zero_shot
        ]

    evidence = load_benchmark_evidence().get("models", {})
    own_ranks = bool(ranks)
    if own_ranks:
        order = "ordered by the mean rank you provided (lower is better)"
    elif scenario is not None and evidence:
        ranks = benchmark_ranks(scenario)
        order = (f"ordered by the library's {scenario.replace('_', '-')} benchmark ranking "
                 "(public datasets; backtest on your data to confirm)")
    if ranks:
        feasible.sort(key=lambda item: (ranks.get(item[0], float("inf")), item[0]))
    else:
        feasible.sort(key=lambda item: (not item[1].is_pretrained_zeroshot, item[0]))
        order = "no benchmark ranking used: pretrained models first, then alphabetical (not an accuracy ranking)"

    out: list[dict[str, Any]] = []
    for name, caps in feasible[:top_k]:
        why = [f"family={caps.family}"]
        if caps.is_pretrained_zeroshot:
            why.append("pretrained: forecasts without training")
        else:
            why.append("must be trained on your data with fit() first")
        entry = evidence.get(name, {})
        if not own_ranks and scenario is not None and scenario in entry:
            why.append(_benchmark_note(entry, scenario))
        elif ranks and name in ranks:
            why.append(f"mean rank {ranks[name]:.2f}")
        elif ranks:
            why.append("not ranked, so listed last")
        why.append(order)
        notes = [n for n in [_horizon_note(name, task.horizon)] if n]
        weights_license = docs.get(name, {}).get("requirements", {}).get("weights_license")
        if weights_license:
            notes.append(f"weights licence: {weights_license}")
        if caps.requires_time_marks:
            notes.append("needs x_mark / y_mark calendar features")
        if entry.get("benchmark_settings"):
            notes.append(f"benchmark settings: {entry['benchmark_settings']}")
        candidate: dict[str, Any] = {
            "name": name,
            "family": caps.family,
            "is_pretrained_zeroshot": caps.is_pretrained_zeroshot,
            "needs_training": not caps.is_pretrained_zeroshot,
            "summary": docs.get(name, {}).get("summary", ""),
            "why": "; ".join(why),
            "notes": notes,
            "benchmark": entry,
        }
        if check_availability and caps.is_pretrained_zeroshot:
            candidate["availability"] = checked[name].to_dict()
        out.append(candidate)
    return out
