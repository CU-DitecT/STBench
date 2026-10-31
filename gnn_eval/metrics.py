from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def valid_mask(target: torch.Tensor, null_value: float | None) -> torch.Tensor:
    mask = torch.isfinite(target)
    if null_value is not None:
        if math.isnan(null_value):
            return mask
        mask &= target != null_value
    return mask


def masked_mae(
    prediction: torch.Tensor, target: torch.Tensor, null_value: float | None = 0.0
) -> torch.Tensor:
    mask = valid_mask(target, null_value)
    if not torch.any(mask):
        return prediction.sum() * 0.0
    return torch.abs(prediction[mask] - target[mask]).mean()


def compute_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    null_value: float | None = 0.0,
    percentage_null_value: float | None | str = "same",
) -> dict[str, float]:
    mask = valid_mask(target, null_value)
    if not torch.any(mask):
        return {"mae": float("nan"), "rmse": float("nan"), "wmape": float("nan")}
    error = prediction[mask] - target[mask]
    absolute_error = torch.abs(error)
    percentage_mask = (
        mask
        if percentage_null_value == "same"
        else valid_mask(target, percentage_null_value)
    )
    percentage_error = torch.abs(
        prediction[percentage_mask] - target[percentage_mask]
    )
    denominator = torch.abs(target[percentage_mask]).sum()
    return {
        "mae": float(absolute_error.mean()),
        "rmse": float(torch.sqrt(torch.square(error).mean())),
        "wmape": float(100.0 * percentage_error.sum() / denominator)
        if denominator > 0
        else float("nan"),
    }


def metric_report(
    prediction: torch.Tensor,
    target: torch.Tensor,
    null_value: float | None = 0.0,
    percentage_null_value: float | None | str = "same",
) -> dict[str, Any]:
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} does not match "
            f"target shape {tuple(target.shape)}"
        )
    if prediction.ndim != 4:
        raise ValueError("Expected canonical [sample, horizon, node, feature] arrays")
    per_horizon = [
            {
                "horizon": index + 1,
                **compute_metrics(
                    prediction[:, index],
                    target[:, index],
                    null_value,
                    percentage_null_value,
                ),
            }
            for index in range(prediction.shape[1])
        ]
    return {
        "overall": compute_metrics(
            prediction, target, null_value, percentage_null_value
        ),
        # Keep arithmetic horizon means and pooled metrics explicit.
        "horizon_average": {
            metric: float(np.mean([row[metric] for row in per_horizon]))
            for metric in ("mae", "rmse", "wmape")
        },
        "per_horizon": per_horizon,
        "num_samples": prediction.shape[0],
    }


def canonical_prediction_array(values: np.ndarray, horizon: int | None = None) -> np.ndarray:
    """Convert common saved prediction shapes to [S, H, N, F]."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., None]
    if array.ndim != 4:
        raise ValueError(f"Expected a 3D or 4D prediction array, got {array.shape}")
    if horizon is not None and array.shape[1] != horizon:
        candidates = [axis for axis in (1, 2, 3) if array.shape[axis] == horizon]
        if len(candidates) != 1:
            raise ValueError(f"Cannot identify horizon={horizon} in shape {array.shape}")
        array = np.moveaxis(array, candidates[0], 1)
    return array


def segment_normalized_mae(train_y, test_y, pred_y, *, tau, valid_mask=None):
    """Segment-normalized MAE (SNMAE): each segment's test MAE divided by a
    fixed reference scale max(mean training count, tau), averaged equally over
    segments and then over horizons, x 100. Zero targets are kept.

    train_y: raw training series [time, segment] (NaN = missing), before any
    windowing; test_y / pred_y: [origin, horizon, segment] in original units.
    Errors are accumulated over the whole test split before normalizing."""
    train_y = np.asarray(train_y, dtype=np.float64)
    test_y = np.asarray(test_y, dtype=np.float64)
    pred_y = np.asarray(pred_y, dtype=np.float64)

    if train_y.ndim != 2 or test_y.ndim != 3:
        raise ValueError("Expected train [time, segment], test [origin, horizon, segment].")
    if pred_y.shape != test_y.shape or train_y.shape[1] != test_y.shape[2]:
        raise ValueError("Inconsistent target/prediction shapes.")
    if any(size == 0 for size in train_y.shape + test_y.shape):
        raise ValueError("Input dimensions must be nonempty.")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive.")
    if np.isinf(train_y).any():
        raise ValueError("Use NaN, not infinity, for missing training observations.")

    train_valid = np.isfinite(train_y)
    train_n = train_valid.sum(axis=0)
    if (train_n == 0).any():
        raise ValueError("Every evaluated segment needs valid training observations.")
    if (train_y[train_valid] < 0).any():
        raise ValueError("Vehicle-count targets must be nonnegative.")
    mu = np.where(train_valid, train_y, 0.0).sum(axis=0) / train_n
    scale = np.maximum(mu, tau)

    if valid_mask is None:
        valid = np.isfinite(test_y)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != test_y.shape:
            raise ValueError("valid_mask must have the same shape as test_y.")
    if not np.isfinite(test_y[valid]).all():
        raise ValueError("Targets marked valid must be finite.")
    if (test_y[valid] < 0).any():
        raise ValueError("Vehicle-count targets must be nonnegative.")
    if not np.isfinite(pred_y[valid]).all():
        raise ValueError("Predictions must be finite at every valid target.")

    counts = valid.sum(axis=0)  # [horizon, segment]
    if (counts == 0).any():
        raise ValueError("Every segment/horizon needs valid test observations.")

    errors = np.zeros_like(test_y)
    errors[valid] = np.abs(test_y[valid] - pred_y[valid])
    mae_hs = errors.sum(axis=0) / counts
    normalized_hs = mae_hs / scale[None, :]
    per_horizon = 100.0 * normalized_hs.mean(axis=1)

    return {
        "snmae_percent": float(per_horizon.mean()),
        "per_horizon_percent": per_horizon,
        "training_segment_means": mu,
        "segment_scales": scale,
        "fraction_segments_floored": float(np.mean(mu < tau)),
    }
