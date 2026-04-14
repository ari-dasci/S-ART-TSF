"""Sliding-window dataset and DataLoader factory for time-series.

Provides :class:`TimeSeriesDataset` (a :class:`torch.utils.data.Dataset` that
slices long sequences into overlapping windows) and :func:`create_dataloaders`
for convenient temporal train / val / test splits.

Design notes
------------
* The dataset accepts **NumPy arrays**, **PyTorch tensors**, or
  **pandas DataFrames** as input.
* Sliding windows are materialised via ``torch.Tensor.unfold`` (zero-copy
  view when stride allows) or simple index arithmetic.
* The returned items are plain dicts whose keys depend on the ``mode``
  parameter so they match the batch conventions used across the model zoo
  (encoder-decoder, encoder-only, etc.).
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


Arraylike = Union[np.ndarray, torch.Tensor, "pd.DataFrame"]


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #

def _to_float_tensor(data: Arraylike) -> torch.Tensor:
    """Coerce *data* to a float32 :class:`torch.Tensor`."""
    if isinstance(data, torch.Tensor):
        return data.float()
    # pandas DataFrame → values first
    arr = np.asarray(data, dtype=np.float32) if not hasattr(data, "values") else data.values.astype(np.float32)
    return torch.from_numpy(arr)


# --------------------------------------------------------------------------- #
#  TimeSeriesDataset
# --------------------------------------------------------------------------- #

class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for time-series forecasting.

    Parameters
    ----------
    data : array-like
        2-D array of shape ``(total_len, n_features)``.
    seq_len : int
        Encoder / history window length.
    pred_len : int
        Prediction / forecast horizon.
    label_len : int
        Overlap between encoder and decoder (decoder start token).  Only used
        when ``mode="encoder_decoder"``.  Default ``0``.
    stride : int
        Step size between consecutive windows.  Default ``1``.
    time_stamps : array-like, optional
        2-D time-mark array ``(total_len, n_time_features)``.  When provided
        the corresponding slices are included in every sample.
    mode : str
        Batch format convention:

        * ``"encoder_decoder"`` — returns ``(x, x_mark, y, y_mark)`` matching
          the Informer / Autoformer / FEDformer convention.  ``y`` includes
          the ``label_len`` overlap.
        * ``"encoder_only"`` — returns ``(x, y)`` suitable for PatchTST /
          DLinear style models.
    """

    def __init__(
        self,
        data: Arraylike,
        seq_len: int,
        pred_len: int,
        label_len: int = 0,
        stride: int = 1,
        time_stamps: Optional[Arraylike] = None,
        mode: str = "encoder_only",
    ) -> None:
        super().__init__()

        self.data = _to_float_tensor(data)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.stride = stride
        self.mode = mode

        if time_stamps is not None:
            self.time_stamps = _to_float_tensor(time_stamps)
        else:
            self.time_stamps = None

        total = self.data.shape[0]
        window = seq_len + pred_len
        self._indices = list(range(0, total - window + 1, stride))

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start = self._indices[idx]
        s_end = start + self.seq_len
        r_end = s_end + self.pred_len

        x = self.data[start:s_end]           # (seq_len, C)
        y = self.data[s_end:r_end]           # (pred_len, C)

        if self.mode == "encoder_decoder":
            # Decoder input includes label_len overlap
            y_full = self.data[s_end - self.label_len : r_end]  # (label_len + pred_len, C)
            sample: dict[str, torch.Tensor] = {"x": x, "y": y, "y_full": y_full}

            if self.time_stamps is not None:
                sample["x_mark"] = self.time_stamps[start:s_end]
                sample["y_mark"] = self.time_stamps[s_end - self.label_len : r_end]
            return sample

        # encoder_only
        sample = {"x": x, "y": y}
        if self.time_stamps is not None:
            sample["x_mark"] = self.time_stamps[start:s_end]
            sample["y_mark"] = self.time_stamps[s_end:r_end]
        return sample


# --------------------------------------------------------------------------- #
#  DataLoader factory
# --------------------------------------------------------------------------- #

def create_dataloaders(
    data: Arraylike,
    seq_len: int,
    pred_len: int,
    label_len: int = 0,
    stride: int = 1,
    time_stamps: Optional[Arraylike] = None,
    mode: str = "encoder_only",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle_train: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train / val / test ``DataLoader`` with a temporal split.

    The split is done **before** window creation so no sample leaks across
    partitions.

    Parameters
    ----------
    data : array-like
        ``(total_len, n_features)``
    seq_len, pred_len, label_len, stride, time_stamps, mode
        Forwarded to :class:`TimeSeriesDataset`.
    train_ratio : float
        Fraction of time steps for training.
    val_ratio : float
        Fraction for validation.  Test gets ``1 - train_ratio - val_ratio``.
    batch_size : int
    num_workers : int
    shuffle_train : bool
        Shuffle the training DataLoader (others are never shuffled).

    Returns
    -------
    (train_loader, val_loader, test_loader)
    """
    tensor = _to_float_tensor(data)
    total = tensor.shape[0]

    t_stamps = _to_float_tensor(time_stamps) if time_stamps is not None else None

    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)

    splits = {
        "train": (0, n_train),
        "val": (n_train, n_train + n_val),
        "test": (n_train + n_val, total),
    }

    loaders = []
    for name in ("train", "val", "test"):
        lo, hi = splits[name]
        d = tensor[lo:hi]
        ts = t_stamps[lo:hi] if t_stamps is not None else None
        ds = TimeSeriesDataset(
            data=d,
            seq_len=seq_len,
            pred_len=pred_len,
            label_len=label_len,
            stride=stride,
            time_stamps=ts,
            mode=mode,
        )
        loaders.append(
            DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=(shuffle_train and name == "train"),
                num_workers=num_workers,
                drop_last=False,
            )
        )

    return tuple(loaders)  # type: ignore[return-value]
