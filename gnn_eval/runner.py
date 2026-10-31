from __future__ import annotations

import csv
import json
import math
import random
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .data import TrafficData, prepare_dataset
from .metrics import masked_mae, metric_report, valid_mask
from .models import build_model
from .optim import Ranger


def _deep_update(target: dict[str, Any], changes: dict[str, Any]) -> None:
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = deepcopy(value)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def parameter_counts(model: nn.Module) -> dict[str, int]:
    trainable = sum(item.numel() for item in model.parameters() if item.requires_grad)
    total = sum(item.numel() for item in model.parameters())
    return {"trainable": trainable, "total": total}


def _training_loss(
    name: str,
    prediction: torch.Tensor,
    target: torch.Tensor,
    null_value: float | None,
) -> torch.Tensor:
    if name == "masked_mae":
        return masked_mae(prediction, target, null_value)
    mask = valid_mask(target, null_value)
    if not torch.any(mask):
        return prediction.sum() * 0.0
    error = prediction[mask] - target[mask]
    if name == "masked_mse":
        return torch.square(error).mean()
    if name == "masked_huber":
        return nn.functional.smooth_l1_loss(
            prediction[mask], target[mask]
        )
    raise ValueError(
        f"Unknown training loss {name!r}; use masked_mae, masked_mse, "
        "or masked_huber"
    )


def _build_optimizer(
    model: nn.Module, config: dict[str, Any]
) -> torch.optim.Optimizer:
    name = str(config.get("name", "adam")).lower()
    learning_rate = float(config.get("learning_rate", 0.001))
    weight_decay = float(config.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            eps=float(config.get("epsilon", 1e-8)),
        )
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            eps=float(config.get("epsilon", 1e-8)),
        )
    if name == "rmsprop":
        return torch.optim.RMSprop(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=float(config.get("momentum", 0.0)),
        )
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=float(config.get("momentum", 0.9)),
        )
    if name == "ranger":
        return Ranger(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            eps=float(config.get("epsilon", 1e-5)),
            alpha=float(config.get("alpha", 0.5)),
            k=int(config.get("lookahead_steps", 6)),
        )
    raise ValueError(
        f"Unknown optimizer {name!r}; use adam, adamw, rmsprop, sgd, "
        "or ranger"
    )


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    epochs: int,
):
    name = str(config.get("name", "none")).lower()
    if name in {"none", "off"}:
        return None
    if name == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[int(value) for value in config.get("milestones", [])],
            gamma=float(config.get("gamma", 0.1)),
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(config.get("t_max", epochs)),
            eta_min=float(config.get("minimum_learning_rate", 0.0)),
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(config.get("step_size", 1)),
            gamma=float(config.get("gamma", 0.1)),
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(config.get("factor", 0.1)),
            patience=int(config.get("patience", 5)),
            min_lr=float(config.get("minimum_learning_rate", 0.0)),
        )
    if name == "polynomial":
        power = float(config.get("power", 2.0))
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda epoch: max(0.0, 1.0 - epoch / epochs) ** power,
        )
    raise ValueError(
        f"Unknown scheduler {name!r}; use none, multistep, step, cosine, "
        "polynomial, or plateau"
    )


def patience_epochs(training: dict[str, Any], epoch_count: int) -> int:
    """Epochs without validation improvement before early stopping:
    `patience_fraction` of the epoch cap when given, else `patience`."""
    fraction = training.get("patience_fraction")
    if fraction is not None:
        return max(1, round(float(fraction) * epoch_count))
    return int(training.get("patience", 15))


def _run_epoch(
    model: nn.Module,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    null_value: float | None,
    scaler,
    grad_clip: float | None,
    output_space: str,
    loss_name: str,
    targets_normalized: bool,
    pooled_mae: list[float] | None = None,
) -> float:
    """Mean batch loss of one pass. In evaluation, `pooled_mae` (if given)
    receives the MAE in original units pooled over every entry of the pass,
    the same definition as the test metrics."""
    training = optimizer is not None
    model.train(training)
    losses = []
    absolute_error, entries = 0.0, 0
    for features, targets in loader:
        features, targets = features.to(device), targets.to(device)
        with torch.set_grad_enabled(training):
            auxiliary_loss = None
            if training and hasattr(model, "training_forward"):
                prediction, auxiliary_loss = model.training_forward(
                    features, targets
                )
            else:
                prediction = (
                    model(features, labels=targets)
                    if training
                    and getattr(model, "uses_teacher_forcing", False)
                    else model(features)
                )
            # Training in real units keeps the mask semantics identical to evaluation.
            real_prediction = (
                prediction
                if output_space == "real"
                else scaler.inverse_transform(prediction)
            )
            loss = _training_loss(
                loss_name,
                real_prediction,
                (
                    scaler.inverse_transform(targets)
                    if targets_normalized
                    else targets
                ),
                null_value,
            )
            if auxiliary_loss is not None:
                loss = loss + auxiliary_loss
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            elif pooled_mae is not None:
                real_target = scaler.inverse_transform(targets) if targets_normalized else targets
                absolute_error += float(torch.abs(real_prediction - real_target).sum())
                entries += real_target.numel()
        losses.append(float(loss.detach()))
    if pooled_mae is not None and not training:
        pooled_mae.append(absolute_error / entries)
    return float(np.mean(losses))


def _predict(
    model,
    loader,
    device,
    scaler,
    output_space: str,
    targets_normalized: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for features, target in loader:
            prediction = model(features.to(device)).cpu()
            predictions.append(
                prediction
                if output_space == "real"
                else scaler.inverse_transform(prediction)
            )
            targets.append(
                scaler.inverse_transform(target)
                if targets_normalized
                else target
            )
    return torch.cat(predictions), torch.cat(targets)


def benchmark_latency(
    model: nn.Module,
    sample: torch.Tensor,
    device: torch.device,
    warmup: int = 3,
    runs: int = 10,
) -> dict[str, float]:
    model.eval()
    sample = sample[:1].to(device)
    with torch.no_grad():
        for _ in range(warmup):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings = []
        for _ in range(runs):
            start = time.perf_counter()
            model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1000.0)
    return {
        "batch_1_mean_ms": float(np.mean(timings)),
        "batch_1_std_ms": float(np.std(timings)),
    }


def train_and_evaluate(
    dataset_name: str,
    dataset_config: dict[str, Any],
    model_name: str,
    model_config: dict[str, Any],
    training: dict[str, Any],
    output_dir: Path,
    device: torch.device,
    seed: int,
    null_value: float | None,
    percentage_null_value: float | None | str,
) -> dict[str, Any]:
    set_seed(seed)
    effective_dataset_config = deepcopy(dataset_config)
    _deep_update(
        effective_dataset_config,
        model_config.get("data", {}),
    )
    data: TrafficData = prepare_dataset(effective_dataset_config, seed)
    model_context = {
        key: effective_dataset_config[key]
        for key in ("spatial_embedding", "node_coordinates")
        if key in effective_dataset_config
    }
    model_context["data_path"] = effective_dataset_config["data"]
    model_context["train_ratio"] = effective_dataset_config.get(
        "train_ratio", 0.7
    )
    loaders = data.loaders(
        int(training.get("batch_size", 32)),
        int(training.get("num_workers", 0)),
        seed,
        bool(training.get("drop_last_train", False)),
        bool(training.get("drop_last_val", False)),
    )
    # Arrays needed only to build a model (not stored in the checkpoint,
    # which is loaded with weights_only=True; derived buffers are saved).
    build_context = dict(model_context)
    if data.train_series is not None:
        build_context["train_traffic"] = data.train_series
    build_context["train_windows"] = data.train.tensors  # closed-form baselines
    build_context["scaler"] = data.scaler
    model = build_model(
        model_name,
        model_config.get("parameters", {}),
        data.num_nodes,
        data.horizon,
        data.adjacency,
        data.history,
        build_context,
    ).to(device)
    if training.get("initialization") == "xavier_uniform":
        # as in the AGCRN reference code: Xavier-uniform weight matrices,
        # U(0, 1) for every vector parameter
        for parameter in model.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.uniform_(parameter)
    counts = parameter_counts(model)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "best.pt"
    history = []
    started = time.perf_counter()

    trainable = counts["trainable"] > 0
    output_space = str(training.get("output_space", "normalized"))
    loss_name = str(training.get("loss", "masked_mae"))
    if trainable:
        epoch_count = int(training.get("epochs", 100))
        optimizer = _build_optimizer(
            model, training.get("optimizer", {})
        )
        scheduler = _build_scheduler(
            optimizer,
            training.get("scheduler", {}),
            epoch_count,
        )
        best_loss = float("inf")
        best_epoch = 0
        stale = 0
        stopped_by = "epoch_cap"
        patience = patience_epochs(training, epoch_count)
        # Optional: MAE on the training windows at each epoch, in evaluation
        # mode. Its loader has its own generator so the global random state,
        # and therefore training, is the same as without it.
        train_eval_loader = None
        if training.get("log_train_mae", False):
            train_eval_loader = torch.utils.data.DataLoader(
                data.train, batch_size=int(training.get("batch_size", 32)), shuffle=False,
                num_workers=int(training.get("num_workers", 0)),
                generator=torch.Generator().manual_seed(0),
            )
        for epoch in range(1, epoch_count + 1):
            train_loss = _run_epoch(
                model,
                loaders["train"],
                device,
                optimizer,
                null_value,
                data.scaler,
                training.get("grad_clip", 5.0),
                output_space,
                loss_name,
                data.targets_normalized,
            )
            val_mae: list[float] = []
            val_loss = _run_epoch(
                model,
                loaders["val"],
                device,
                None,
                null_value,
                data.scaler,
                None,
                output_space,
                loss_name,
                data.targets_normalized,
                pooled_mae=val_mae,
            )
            record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                      "val_mae": val_mae[0]}
            if train_eval_loader is not None:
                train_mae: list[float] = []
                _run_epoch(model, train_eval_loader, device, None, null_value, data.scaler,
                           None, output_space, loss_name, data.targets_normalized,
                           pooled_mae=train_mae)
                record["train_mae"] = train_mae[0]
            history.append(record)
            print(
                f"[{dataset_name}/{model_name}] epoch={epoch:03d} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}",
                flush=True,
            )
            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "model": model_name,
                        "model_config": model_config,
                        "training_config": training,
                        "dataset": dataset_name,
                        "scaler": data.scaler.as_dict(),
                        "history_steps": data.history,
                        "model_context": model_context,
                        "epoch": epoch,
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    checkpoint,
                )
            else:
                stale += 1
                if stale >= patience:
                    stopped_by = "patience"
                    break
            if isinstance(
                scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step(val_loss)
            elif scheduler is not None:
                scheduler.step()
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(payload["state_dict"])
    else:
        best_loss = _run_epoch(
            model,
            loaders["val"],
            device,
            None,
            null_value,
            data.scaler,
            None,
            output_space,
            loss_name,
            data.targets_normalized,
        )
        best_epoch = 0
        stopped_by = "not_trainable"

    training_seconds = time.perf_counter() - started
    prediction, target = _predict(
        model,
        loaders["test"],
        device,
        data.scaler,
        output_space,
        data.targets_normalized,
    )
    metrics = metric_report(
        prediction, target, null_value, percentage_null_value
    )
    # With unmasked metrics, also report the zero-masked variant used by many
    # reference implementations, for comparison with published numbers.
    metrics_nonzero = (
        metric_report(prediction, target, 0.0, 0.0) if null_value is None else None
    )
    first_batch = next(iter(loaders["test"]))[0]
    latency = benchmark_latency(model, first_batch, device)
    np.savez_compressed(
        output_dir / "predictions.npz",
        prediction=prediction.numpy(),
        target=target.numpy(),
    )
    result = {
        "dataset": dataset_name,
        "model": model_name,
        "backend": "native_pytorch",
        "device": str(device),
        "seed": seed,
        "num_nodes": data.num_nodes,
        "history_steps": data.history,
        "horizon_steps": data.horizon,
        "split_sizes": data.split_sizes,
        "scaler": data.scaler.as_dict(),
        "parameters": counts,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "stopped_by": stopped_by,
        "best_val_mae": best_loss,
        "patience": patience if trainable else None,
        "training_seconds": training_seconds,
        "latency": latency,
        "metrics": metrics,
        "metrics_nonzero_targets": metrics_nonzero,
        "history": history,
        "checkpoint": str(checkpoint) if trainable else None,
        "model_parameters": model_config.get("parameters", {}),
        "training_config": training,
    }
    with (output_dir / "result.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=True)
    return result


def run_benchmark(
    config: dict[str, Any],
    output_root: str | Path,
    requested_device: str | None = None,
    epochs: int | None = None,
) -> tuple[Path, list[dict[str, Any]]]:
    seed = int(config.get("seed", 42))
    device = resolve_device(requested_device or config.get("device", "auto"))
    training = deepcopy(config.get("training", {}))
    if epochs is not None:
        training["epochs"] = epochs
    metrics_config = config.get("metrics", {})
    null_value = metrics_config.get("null_value", 0.0)
    percentage_null_value = metrics_config.get("percentage_null_value", "same")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = Path(output_root).expanduser().resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    serializable_config = {
        key: value for key, value in config.items() if not key.startswith("_")
    }
    with (run_dir / "config.json").open("w", encoding="utf-8") as stream:
        json.dump(serializable_config, stream, indent=2)

    results = []
    for dataset_name, dataset_config in config["datasets"].items():
        for model_name, model_config in config["models"].items():
            effective_model_config = deepcopy(model_config or {})
            dataset_override = effective_model_config.pop(
                "dataset_overrides", {}
            ).get(dataset_name, {})
            _deep_update(effective_model_config, dataset_override)
            model_training = deepcopy(training)
            _deep_update(
                model_training,
                effective_model_config.get("training", {}),
            )
            if epochs is not None:
                model_training["epochs"] = epochs
            results.append(
                train_and_evaluate(
                    dataset_name,
                    dataset_config,
                    model_name,
                    effective_model_config,
                    model_training,
                    run_dir / dataset_name / model_name,
                    device,
                    int(model_training.get("seed", seed)),
                    null_value,
                    percentage_null_value,
                )
            )
    _write_summary(run_dir / "summary.csv", results)
    _write_curves(run_dir / "curves.csv", results)
    return run_dir, results


def _write_curves(path: Path, results: list[dict[str, Any]]) -> None:
    """Training and validation loss of every model at every epoch, plus the
    pooled validation MAE and (with `log_train_mae`) training MAE in original
    units where they were logged."""
    keys = ["train_loss", "val_loss", "val_mae", "train_mae"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "model", "epoch", *keys])
        for result in results:
            for row in result["history"]:
                writer.writerow([result["dataset"], result["model"], row["epoch"],
                                 *(row.get(key, "") for key in keys)])


def _write_summary(path: Path, results: list[dict[str, Any]]) -> None:
    fields = [
        "dataset",
        "model",
        "mae",
        "rmse",
        "percentage_metric",
        "percentage",
        "best_epoch",
        "epochs_run",
        "stopped_by",
        "parameters",
        "latency_ms",
        "training_seconds",
        "mae_nonzero",
        "rmse_nonzero",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in results:
            overall = result["metrics"]["overall"]
            percentage_metric = next(
                (name for name in ("wmape", "mape") if name in overall),
                None,
            )
            writer.writerow(
                {
                    "dataset": result["dataset"],
                    "model": result["model"],
                    "mae": overall["mae"],
                    "rmse": overall["rmse"],
                    "percentage_metric": percentage_metric,
                    "percentage": (
                        overall[percentage_metric]
                        if percentage_metric is not None
                        else math.nan
                    ),
                    "best_epoch": result["best_epoch"],
                    "epochs_run": result["epochs_run"],
                    "stopped_by": result["stopped_by"],
                    "parameters": result["parameters"]["trainable"],
                    "latency_ms": result["latency"]["batch_1_mean_ms"],
                    "training_seconds": result["training_seconds"],
                    "mae_nonzero": (result["metrics_nonzero_targets"] or {}).get("overall", {}).get("mae"),
                    "rmse_nonzero": (result["metrics_nonzero_targets"] or {}).get("overall", {}).get("rmse"),
                }
            )
