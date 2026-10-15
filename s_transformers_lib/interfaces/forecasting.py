"""Canonical forecasting API types shared by all models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch


@dataclass(slots=True)
class ForecastInput:
    """Canonical input container for fit() and predict()."""

    x: torch.Tensor
    y: torch.Tensor | None = None
    x_mark: torch.Tensor | None = None
    y_mark: torch.Tensor | None = None
    y_full: torch.Tensor | None = None
    static: torch.Tensor | None = None
    t: torch.Tensor | None = None
    x_time: torch.Tensor | None = None
    x_mask: torch.Tensor | None = None
    pred_time: torch.Tensor | None = None
    x_future_covariates: torch.Tensor | None = None
    group_ids: torch.Tensor | None = None
    return_quantiles: bool = False
    return_all_scales: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_value(cls, value: "ForecastInput | Mapping[str, Any]") -> "ForecastInput":
        """Create a canonical input from either itself or a mapping."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError(
                "ForecastInput expects either a ForecastInput instance or a mapping "
                f"of forecast fields, got {type(value).__name__}."
            )

        known_keys = {
            "x",
            "y",
            "x_mark",
            "y_mark",
            "y_full",
            "static",
            "t",
            "x_time",
            "x_mask",
            "pred_time",
            "x_future_covariates",
            "group_ids",
            "return_quantiles",
            "return_all_scales",
            "metadata",
            "extras",
        }
        payload = dict(value)
        metadata = dict(payload.pop("metadata", {}))
        extras = dict(payload.pop("extras", {}))
        for key in list(payload.keys()):
            if key not in known_keys:
                extras[key] = payload.pop(key)

        if "x" not in payload:
            raise ValueError("ForecastInput requires an 'x' tensor.")

        return cls(metadata=metadata, extras=extras, **payload)

    @property
    def batch_size(self) -> int:
        """Return the leading batch dimension."""
        return int(self.x.shape[0])

    def slice(self, start: int, stop: int) -> "ForecastInput":
        """Slice the batch dimension while preserving non-batched fields."""

        def _slice_value(value: Any) -> Any:
            """Slice ``value`` along the batch axis if it is a batched tensor; return it unchanged otherwise."""
            if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == self.batch_size:
                return value[start:stop]
            return value

        return ForecastInput(
            x=_slice_value(self.x),
            y=_slice_value(self.y),
            x_mark=_slice_value(self.x_mark),
            y_mark=_slice_value(self.y_mark),
            y_full=_slice_value(self.y_full),
            static=_slice_value(self.static),
            t=_slice_value(self.t),
            x_time=_slice_value(self.x_time),
            x_mask=_slice_value(self.x_mask),
            pred_time=_slice_value(self.pred_time),
            x_future_covariates=_slice_value(self.x_future_covariates),
            group_ids=_slice_value(self.group_ids),
            return_quantiles=self.return_quantiles,
            return_all_scales=self.return_all_scales,
            metadata=dict(self.metadata),
            extras={key: _slice_value(value) for key, value in self.extras.items()},
        )

    def to_batch(self, include_requests: bool = False) -> dict[str, Any]:
        """Convert to a plain batch dictionary, omitting empty fields."""
        batch: dict[str, Any] = {"x": self.x}
        optional_fields = {
            "y": self.y,
            "x_mark": self.x_mark,
            "y_mark": self.y_mark,
            "y_full": self.y_full,
            "static": self.static,
            "t": self.t,
            "x_time": self.x_time,
            "x_mask": self.x_mask,
            "pred_time": self.pred_time,
            "x_future_covariates": self.x_future_covariates,
            "group_ids": self.group_ids,
        }
        for key, value in optional_fields.items():
            if value is not None:
                batch[key] = value

        if include_requests:
            if self.return_quantiles:
                batch["return_quantiles"] = True
            if self.return_all_scales:
                batch["return_all_scales"] = True

        batch.update(self.extras)
        return batch


@dataclass(slots=True)
class ForecastOutput:
    """Canonical output container returned by predict().

    Attributes:
        prediction: Point forecast ``(B, pred_len, C)``.
        quantiles: Quantile forecasts when requested with
            ``ForecastInput(return_quantiles=True)`` and the model provides them.
            Pretrained wrappers that support it (``supports_quantiles``) return
            ``(B, Q, pred_len, C)`` with the levels in
            ``metadata["quantile_levels"]``.
        auxiliary_losses: Extra loss terms some models return.
        multi_scale_outputs: Per-scale predictions of multi-scale models.
        metadata: Extra information about the forecast.
    """

    prediction: torch.Tensor
    quantiles: torch.Tensor | None = None
    auxiliary_losses: dict[str, torch.Tensor] = field(default_factory=dict)
    multi_scale_outputs: list[torch.Tensor] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> torch.Size:
        """Expose the prediction shape for lightweight ergonomics."""
        return self.prediction.shape


@dataclass(slots=True)
class TrainingConfig:
    """High-level training options used by BaseTransformerModel.fit()."""

    epochs: int = 1
    batch_size: int | None = None
    lr: float | None = None
    weight_decay: float | None = None
    device: str | torch.device = "cpu"
    verbose: bool = False

    def __post_init__(self) -> None:
        """Validate ``epochs`` and ``batch_size``.

        Raises:
            ValueError: If ``epochs < 1`` or ``batch_size < 1``.
        """
        if self.epochs < 1:
            raise ValueError("TrainingConfig.epochs must be >= 1.")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("TrainingConfig.batch_size must be >= 1 when provided.")

    @classmethod
    def from_value(cls, value: "TrainingConfig | Mapping[str, Any] | None") -> "TrainingConfig":
        """Normalize training config inputs."""
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError(
                "TrainingConfig expects either a TrainingConfig instance or a mapping, "
                f"got {type(value).__name__}."
            )
        return cls(**dict(value))