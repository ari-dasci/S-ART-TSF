"""Base class for all transformer models"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
import torch
import torch.nn as nn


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
            input_ids: Input tensor of shape (batch_size, seq_length)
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

    def predict(
        self,
        batch: Dict[str, torch.Tensor],
        device: str = "cpu",
    ) -> torch.Tensor | Tuple[torch.Tensor, Any]:
        """Unified inference helper for common batch formats.

        Supported patterns:
        - Seq2Seq: ``x``, ``x_mark``, ``y_mark`` (+ optional ``y_full``/``y``)
        - Encoder-only: ``x`` (+ optional ``x_mark``)
        - Irregular (tPatchGNN-style): ``x``, ``x_time``, ``x_mask``, ``pred_time``
        """
        was_training = self.training
        self.eval()
        self.to(device)

        def _move(t: Any) -> Any:
            if torch.is_tensor(t):
                return t.float().to(device)
            return t

        batch_dev = {k: _move(v) for k, v in batch.items()}

        with torch.no_grad():
            # Irregular TS format (tPatchGNN-like)
            if all(k in batch_dev for k in ("x", "x_time", "x_mask", "pred_time")):
                output = self.forward(
                    batch_dev["x"],
                    batch_dev["x_time"],
                    batch_dev["x_mask"],
                    batch_dev["pred_time"],
                )
            # Seq2Seq format
            elif all(k in batch_dev for k in ("x", "x_mark", "y_mark")):
                x = batch_dev["x"]
                x_mark = batch_dev["x_mark"]
                y_mark = batch_dev["y_mark"]

                dec_inp = batch_dev.get("y_full")
                if dec_inp is None:
                    y = batch_dev.get("y")
                    label_len = self._get_config_value("label_len")
                    pred_len = self._get_config_value("pred_len")
                    if y is None or label_len is None or pred_len is None:
                        raise ValueError(
                            "Missing decoder input. Provide 'y_full' or {'y', 'label_len', 'pred_len'}."
                        )
                    dec_zeros = torch.zeros(
                        y.size(0), pred_len, y.size(-1), device=x.device, dtype=x.dtype
                    )
                    dec_inp = torch.cat([x[:, -label_len:, :], dec_zeros], dim=1)

                output = self.forward(x, x_mark, dec_inp, y_mark)
            # Encoder-only with time features
            elif all(k in batch_dev for k in ("x", "x_mark")):
                output = self.forward(batch_dev["x"], batch_dev["x_mark"])
            # Pure encoder-only
            elif "x" in batch_dev:
                output = self.forward(batch_dev["x"])
            else:
                raise ValueError("Unsupported batch format for predict().")

        if was_training:
            self.train()
        return output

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

        # --- Parameters line ---
        total, trainable = self._count_parameters()
        if total == trainable:
            param_line = f"  Parameters:   {self._format_number(total)} (all trainable)"
        else:
            frozen = total - trainable
            param_line = (
                f"  Parameters:   {self._format_number(total)} total, "
                f"{self._format_number(trainable)} trainable, "
                f"{self._format_number(frozen)} frozen"
            )

        lines = [f"{name}(", task_line, arch_line, param_line, ")"]
        return "\n".join(lines)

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
        Load model weights and configuration.
        
        Args:
            model_path: Path to the saved model
            device: Device to load the model on
        """
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        self.load_state_dict(checkpoint['model_state_dict'])
