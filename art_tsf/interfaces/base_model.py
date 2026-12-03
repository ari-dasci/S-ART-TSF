"""Base class for all transformer models"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
import inspect
import pickle
from typing import Any, Dict, List, Tuple
import torch
import torch.nn as nn

from .forecasting import ForecastInput, ForecastOutput, TrainingConfig


class BaseTransformerModel(nn.Module, ABC):
    """
    Abstract base class for all transformer models.
    
    All transformer implementations must inherit from this class and implement
    the required abstract methods. This ensures a unified interface across
    different model architectures.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the transformer model.
        
        Args:
            config: Dictionary containing model configuration parameters.
        """
        super().__init__()
        self.config = config
        self.history_: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        self._validate_config()

    @abstractmethod
    def _validate_config(self) -> None:
        """Validate the provided configuration parameters."""
        raise NotImplementedError

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor | Tuple[torch.Tensor, Any]:
        """
        Forward pass of the model.
        
        Args:
            *args: Model-specific inputs; typically the input window
                ``(batch, seq_len, channels)`` first.
            **kwargs: Additional arguments specific to the model
            
        Returns:
            Output tensor
        """
        raise NotImplementedError

    @abstractmethod
    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu"
    ) -> float:
        """
        Perform a single training step.
        
        Args:
            batch: Dictionary containing input data
            optimizer: Optimizer instance
            loss_fn: Loss function
            device: Device to run computation on
            
        Returns:
            Loss value for the batch
        """
        raise NotImplementedError

    @abstractmethod
    def eval_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: nn.Module,
        device: str = "cpu"
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Perform a single evaluation step.
        
        Args:
            batch: Dictionary containing input data
            loss_fn: Loss function
            device: Device to run computation on
            
        Returns:
            Tuple of (loss_value, metrics_dict)
        """
        raise NotImplementedError

    def get_config(self) -> Dict[str, Any]:
        """Get the model configuration."""
        return self.config

    def fit(
        self,
        train_data: Any,
        val_data: Any = None,
        *,
        training: TrainingConfig | Mapping[str, Any] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        loss_fn: nn.Module | None = None,
    ) -> "BaseTransformerModel":
        """Train the model through a stable high-level API."""
        training_cfg = TrainingConfig.from_value(training)
        optimizer = optimizer or self._build_default_optimizer(training_cfg)
        loss_fn = loss_fn or nn.MSELoss()

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

        for _ in range(training_cfg.epochs):
            train_losses = [
                float(
                    self.train_step(
                        batch,
                        optimizer,
                        loss_fn,
                        device=training_cfg.device,
                    )
                )
                for batch in self._iterate_batches(train_data, training_cfg.batch_size)
            ]
            if not train_losses:
                raise ValueError("fit() received no training batches.")
            history["train_loss"].append(sum(train_losses) / len(train_losses))

            if val_data is not None:
                val_losses = [
                    float(self.eval_step(batch, loss_fn, device=training_cfg.device)[0])
                    for batch in self._iterate_batches(val_data, training_cfg.batch_size)
                ]
                if not val_losses:
                    raise ValueError("fit() received no validation batches.")
                history["val_loss"].append(sum(val_losses) / len(val_losses))

        self.history_ = history
        return self

    def predict(
        self,
        batch: ForecastInput | Mapping[str, Any],
        device: str | torch.device = "cpu",
    ) -> ForecastOutput:
        """Run inference through the canonical forecasting API."""
        inputs = ForecastInput.from_value(batch)
        was_training = self.training
        self.eval()
        self.to(device)

        with torch.no_grad():
            forward_kwargs = self._build_predict_kwargs(inputs, device)
            output = self.forward(**forward_kwargs)
            normalized_output = self._normalize_predict_output(output, inputs)

        if was_training:
            self.train()
        return normalized_output

    def _build_default_optimizer(
        self,
        training: TrainingConfig,
    ) -> torch.optim.Optimizer:
        """Create a reasonable default optimizer for fit()."""
        lr = training.lr
        if lr is None:
            lr = self._get_config_value("learning_rate", 1e-3)
        weight_decay = training.weight_decay
        if weight_decay is None:
            weight_decay = self._get_config_value("weight_decay", 0.0)
        return torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)

    def _iterate_batches(
        self,
        data: Any,
        batch_size: int | None,
    ) -> Iterator[Any]:
        """Yield batches for fit(), optionally slicing in-memory tensors."""
        if self._is_single_batch_like(data):
            yield from self._slice_single_batch(data, batch_size)
            return

        if not isinstance(data, Iterable):
            raise TypeError(
                "fit() expects a batch, ForecastInput, mapping, tuple/list, or an iterable of batches."
            )

        for batch in data:
            yield self._prepare_step_batch(batch)

    @staticmethod
    def _is_single_batch_like(value: Any) -> bool:
        """Return whether a value should be treated as one batch."""
        return isinstance(value, (ForecastInput, Mapping, tuple, list))

    def _slice_single_batch(
        self,
        batch: Any,
        batch_size: int | None,
    ) -> Iterator[Any]:
        """Split a single in-memory batch when requested."""
        if batch_size is None:
            yield self._prepare_step_batch(batch)
            return

        total = self._infer_batch_size(batch)
        if total is None or total <= batch_size:
            yield self._prepare_step_batch(batch)
            return

        for start in range(0, total, batch_size):
            stop = min(start + batch_size, total)
            yield self._prepare_step_batch(self._slice_batch(batch, start, stop))

    def _prepare_step_batch(self, batch: Any) -> Any:
        """Normalize a fit/eval batch without changing model-specific semantics."""
        if isinstance(batch, ForecastInput):
            return batch.to_batch()
        if isinstance(batch, Mapping):
            return dict(batch)
        if isinstance(batch, list):
            return tuple(batch)
        return batch

    def _infer_batch_size(self, batch: Any) -> int | None:
        """Infer the leading batch dimension when possible."""
        if isinstance(batch, ForecastInput):
            return batch.batch_size
        if isinstance(batch, Mapping):
            for value in batch.values():
                if torch.is_tensor(value) and value.ndim > 0:
                    return int(value.shape[0])
            return None
        if isinstance(batch, (tuple, list)):
            for value in batch:
                if torch.is_tensor(value) and value.ndim > 0:
                    return int(value.shape[0])
        return None

    def _slice_batch(self, batch: Any, start: int, stop: int) -> Any:
        """Slice batch tensors along the leading dimension."""
        if isinstance(batch, ForecastInput):
            return batch.slice(start, stop)
        if isinstance(batch, Mapping):
            total = self._infer_batch_size(batch)
            sliced: dict[str, Any] = {}
            for key, value in batch.items():
                if torch.is_tensor(value) and value.ndim > 0 and total is not None and value.shape[0] == total:
                    sliced[key] = value[start:stop]
                else:
                    sliced[key] = value
            return sliced
        if isinstance(batch, (tuple, list)):
            total = self._infer_batch_size(batch)
            values: list[Any] = []
            for value in batch:
                if torch.is_tensor(value) and value.ndim > 0 and total is not None and value.shape[0] == total:
                    values.append(value[start:stop])
                else:
                    values.append(value)
            return tuple(values)
        return batch

    def _build_predict_kwargs(
        self,
        inputs: ForecastInput,
        device: str | torch.device,
    ) -> dict[str, Any]:
        """Translate canonical input fields into a model-specific forward() call."""
        batch = inputs.to_batch(include_requests=True)
        batch_dev = {
            key: self._move_predict_value(key, value, device)
            for key, value in batch.items()
        }

        signature = inspect.signature(self.forward)
        params = signature.parameters
        accepts_var_keyword = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        has_var_positional = any(
            param.kind == inspect.Parameter.VAR_POSITIONAL for param in params.values()
        )

        if self._forward_wants_decoder_input(params) and batch_dev.get("y_full") is None:
            dec_inp = self._build_decoder_input(batch_dev)
            if dec_inp is not None:
                batch_dev["y_full"] = dec_inp

        forward_kwargs: dict[str, Any] = {}
        field_aliases = {
            "x": ("x_enc", "input_ids", "x"),
            "x_mark": ("x_mark_enc", "input_marks", "x_mark"),
            "y_full": ("x_dec", "decoder_input_ids", "y_full"),
            "y_mark": ("x_mark_dec", "decoder_input_marks", "y_mark"),
            "static": ("static",),
            "t": ("t",),
            "x_future_covariates": ("x_future_covariates",),
            "group_ids": ("group_ids",),
            "return_quantiles": ("return_quantiles",),
            "return_all_scales": ("return_all_scales",),
        }

        flexible_aliases = {
            "x": "x_enc",
            "x_mark": "x_mark_enc",
            "y_full": "x_dec",
            "y_mark": "x_mark_dec",
            "static": "static",
            "t": "t",
            "x_future_covariates": "x_future_covariates",
            "group_ids": "group_ids",
            "return_quantiles": "return_quantiles",
            "return_all_scales": "return_all_scales",
        }

        for field_name, aliases in field_aliases.items():
            if field_name not in batch_dev:
                continue

            param_name: str | None = None
            for alias in aliases:
                if alias in params:
                    param_name = alias
                    break

            if param_name is None and has_var_positional:
                param_name = flexible_aliases[field_name]
            elif param_name is None and accepts_var_keyword:
                param_name = aliases[0]

            if param_name is not None:
                forward_kwargs[param_name] = batch_dev[field_name]

        self._validate_predict_kwargs(params, forward_kwargs)
        return forward_kwargs

    @staticmethod
    def _move_predict_value(
        key: str,
        value: Any,
        device: str | torch.device,
    ) -> Any:
        """Move predict() inputs to device while preserving integer semantics."""
        if torch.is_tensor(value):
            moved = value.to(device)
            if key == "group_ids":
                return moved.long()
            return moved.float()
        return value

    def _forward_wants_decoder_input(
        self,
        params: Mapping[str, inspect.Parameter],
    ) -> bool:
        """Return whether forward() exposes explicit decoder-input parameters."""
        decoder_param_names = {"x_dec", "decoder_input_ids", "x_mark_dec", "decoder_input_marks"}
        return any(name in params for name in decoder_param_names)

    def _build_decoder_input(self, batch: Mapping[str, Any]) -> torch.Tensor | None:
        """Construct a decoder input from x and config when possible."""
        x = batch.get("x")
        if not torch.is_tensor(x):
            return None
        label_len = self._get_config_value("label_len")
        pred_len = self._get_config_value("pred_len")
        if label_len is None or pred_len is None:
            return None

        dec_zeros = torch.zeros(
            x.size(0),
            pred_len,
            x.size(-1),
            device=x.device,
            dtype=x.dtype,
        )
        return torch.cat([x[:, -label_len:, :], dec_zeros], dim=1)

    def _validate_predict_kwargs(
        self,
        params: Mapping[str, inspect.Parameter],
        forward_kwargs: Mapping[str, Any],
    ) -> None:
        """Raise a clear error when required predict() inputs are missing."""
        canonical_names = {
            "x_enc": "x",
            "input_ids": "x",
            "x": "x",
            "x_mark_enc": "x_mark",
            "input_marks": "x_mark",
            "x_mark": "x_mark",
            "x_dec": "y_full",
            "decoder_input_ids": "y_full",
            "x_mark_dec": "y_mark",
            "decoder_input_marks": "y_mark",
            "static": "static",
            "t": "t",
        }

        for name, param in params.items():
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            if param.default is not inspect.Parameter.empty:
                continue
            if name in forward_kwargs:
                continue
            required_field = canonical_names.get(name, name)
            raise ValueError(
                f"Missing required input '{required_field}' for {self.__class__.__name__}.predict()."
            )

    def _normalize_predict_output(
        self,
        output: Any,
        inputs: ForecastInput,
    ) -> ForecastOutput:
        """Convert model-specific outputs into a canonical ForecastOutput."""
        if isinstance(output, ForecastOutput):
            return output

        if torch.is_tensor(output):
            return ForecastOutput(prediction=output)

        if isinstance(output, list) and output and all(torch.is_tensor(item) for item in output):
            return ForecastOutput(
                prediction=output[-1],
                multi_scale_outputs=list(output),
            )

        if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
            prediction = output[0]
            quantiles: torch.Tensor | None = None
            auxiliary_losses: dict[str, torch.Tensor] = {}
            metadata: dict[str, Any] = {}

            if len(output) >= 2 and torch.is_tensor(output[1]) and inputs.return_quantiles:
                quantiles = output[1]
                extras = output[2:]
            else:
                extras = output[1:]

            for index, extra in enumerate(extras, start=1):
                if torch.is_tensor(extra):
                    auxiliary_losses[f"aux_{index}"] = extra
                else:
                    metadata[f"extra_{index}"] = extra

            return ForecastOutput(
                prediction=prediction,
                quantiles=quantiles,
                auxiliary_losses=auxiliary_losses,
                metadata=metadata,
            )

        raise TypeError(
            f"Unsupported predict() output type for {self.__class__.__name__}: {type(output).__name__}."
        )

    # ------------------------------------------------------------------
    # Representation helpers
    # ------------------------------------------------------------------

    def _count_parameters(self) -> Tuple[int, int]:
        """
        Count total and trainable parameters.
        
        Returns:
            Tuple of (total_params, trainable_params).
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    @staticmethod
    def _format_number(n: int) -> str:
        """Format a large number with K/M/B suffix for readability."""
        if n >= 1_000_000_000:
            return f"{n / 1_000_000_000:.2f}B"
        if n >= 1_000_000:
            return f"{n / 1_000_000:.2f}M"
        if n >= 1_000:
            return f"{n / 1_000:.2f}K"
        return str(n)

    def _get_config_value(self, key: str, default: Any = None) -> Any:
        """
        Retrieve a config value regardless of how the model stores its config.

        Works with both dict-based configs (``self.config`` is a dict) and
        dataclass / object configs (``self.config`` or ``self.config_obj``).
        """
        cfg = self.config
        if isinstance(cfg, dict):
            val = cfg.get(key)
            if val is not None:
                return val
        elif hasattr(cfg, key):
            return getattr(cfg, key)

        config_obj = getattr(self, 'config_obj', None)
        if config_obj is not None and hasattr(config_obj, key):
            return getattr(config_obj, key)

        return default

    def _repr_params(self) -> List[Tuple[str, Any]]:
        """
        Return a list of ``(label, value)`` pairs shown in the
        *Architecture* line of ``__repr__``.

        The base implementation returns an **empty list**.  Each concrete
        model **should** override this method to list only the parameters
        that are meaningful for its architecture.
        """
        return []

    def __repr__(self) -> str:
        """
        Rich string representation with architecture summary.

        Example output::

            Autoformer(
              Task:         96 → 24  (7 channels)
              Architecture: d_model=512, n_heads=8, e_layers=2, d_layers=1,
                            d_ff=2048, moving_avg=25, factor=1, dropout=0.05
              Parameters:   10.54M (all trainable)
            )

        Subclasses only need to override ``_repr_params()`` to customise the
        *Architecture* section.
        """
        name = self.__class__.__name__
        params = self._repr_params()

        # --- Task line ---
        seq_len = self._get_config_value('seq_len')
        pred_len = self._get_config_value('pred_len')
        enc_in = self._get_config_value('enc_in') or self._get_config_value('c_out')

        task_parts: List[str] = []
        if seq_len is not None and pred_len is not None:
            task_parts.append(f"{seq_len} → {pred_len}")
        if enc_in is not None:
            task_parts.append(f"{enc_in} channels")
        task_line = "  Task:         " + "  (".join(task_parts) + (")" if len(task_parts) > 1 else "")

        # --- Architecture line ---
        if params:
            arch_str = ", ".join(f"{l}={v}" for l, v in params)
            arch_line = f"  Architecture: {arch_str}"
        else:
            arch_line = "  Architecture: (default)"

        lines = [f"{name}(", task_line, arch_line, self._repr_parameters_line(), ")"]
        return "\n".join(lines)

    def _repr_parameters_line(self) -> str:
        """The *Parameters* line of :meth:`__repr__` (total, trainable and frozen counts).

        Returns:
            The line, indented as the other ``__repr__`` lines.
        """
        total, trainable = self._count_parameters()
        if total == trainable:
            return f"  Parameters:   {self._format_number(total)} (all trainable)"
        frozen = total - trainable
        return (
            f"  Parameters:   {self._format_number(total)} total, "
            f"{self._format_number(trainable)} trainable, "
            f"{self._format_number(frozen)} frozen"
        )

    def summary(self) -> str:
        """
        Return a detailed multi-line summary of the model.

        Includes everything from ``__repr__`` plus a per-module breakdown
        of parameter counts (similar to ``torchinfo``).
        """
        header = repr(self)

        # Per-module breakdown
        rows: List[str] = []
        rows.append(f"  {'Module':<40s} {'Parameters':>12s}")
        rows.append("  " + "-" * 54)
        for name, param in self.named_parameters():
            rows.append(f"  {name:<40s} {param.numel():>12,}")
        rows.append("  " + "-" * 54)
        total, trainable = self._count_parameters()
        rows.append(f"  {'Total':<40s} {total:>12,}")
        rows.append(f"  {'Trainable':<40s} {trainable:>12,}")

        return header + "\n\n" + "\n".join(rows)

    # ------------------------------------------------------------------

    def save_pretrained(self, save_path: str) -> None:
        """
        Save model weights and configuration.
        
        Args:
            save_path: Path to save the model
        """
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config
        }, save_path)

    def load_pretrained(self, model_path: str, device: str = "cpu") -> None:
        """
        Load model weights saved with :meth:`save_pretrained`.

        The file is read with ``torch.load(weights_only=True)``: besides tensors and
        plain containers, only this model's config class may be unpickled, so a
        tampered file cannot run code when it is loaded.

        Args:
            model_path: Path to the saved model
            device: Device to load the model on
        """
        config_classes = [cls for cls in type(self.config).__mro__ if cls is not object]
        try:
            with torch.serialization.safe_globals(config_classes):
                checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        except pickle.UnpicklingError as exc:
            raise pickle.UnpicklingError(
                f"{model_path} holds objects other than tensors and a "
                f"{type(self.config).__name__}: it was not saved by save_pretrained() of "
                f"this model, or it was modified. It was not loaded, because unpickling "
                f"arbitrary objects can run code. Original error: {exc}"
            ) from exc
        self.load_state_dict(checkpoint['model_state_dict'])
