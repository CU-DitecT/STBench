"""Reference baselines evaluated through the same pipeline as the 14 models.

Neither is trained by gradient descent: copy-last has no parameters, and the
historical average is computed in closed form when it is built, so the runner
evaluates them directly (``stopped_by =
"not_trainable"``). All work in the pipeline's normalized space (the default
``normalize_inputs`` / ``normalize_targets`` / ``output_space: normalized``).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn


class CopyLast(nn.Module):
    """Repeat the last observed value for every forecast step."""

    def __init__(self, num_nodes: int, horizon: int, **_: Any):
        super().__init__()
        self.horizon = horizon

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs[:, -1:, :, :1].expand(-1, self.horizon, -1, -1)


class HistoricalAverage(nn.Module):
    """Each node's mean over the raw training series (zeros included),
    predicted for every forecast step, whatever the input. Without a raw
    training series it falls back to the mean training-window target."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        train_traffic: np.ndarray | None = None,
        scaler: Any = None,
        train_windows: tuple[torch.Tensor, torch.Tensor] | None = None,
        **_: Any,
    ):
        super().__init__()
        self.horizon = horizon
        self.register_buffer("mean", torch.zeros(num_nodes))
        if train_traffic is not None and scaler is not None:
            raw = np.nanmean(np.asarray(train_traffic, dtype=np.float64), axis=0)
            self.mean.copy_(torch.as_tensor(scaler.transform(raw), dtype=torch.float32))
        elif train_windows is not None:
            self.mean.copy_(train_windows[1][..., 0].double().mean(dim=(0, 1)).float())

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.mean.view(1, 1, -1, 1).expand(inputs.shape[0], self.horizon, -1, -1)

