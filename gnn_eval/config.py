from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _validate_config(
    config: dict[str, Any], config_path: Path, selected: list[str] | None = None
) -> None:
    from .models import BASELINE_REGISTRY, MODEL_REGISTRY

    datasets = config.get("datasets")
    models = config.get("models")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError(f"{config_path} defines no datasets")
    if not isinstance(models, dict) or not models:
        raise ValueError(f"{config_path} defines no models")

    unknown_models = set(models) - set(MODEL_REGISTRY) - set(BASELINE_REGISTRY)
    if unknown_models:
        raise ValueError(
            f"Unknown configured models: {', '.join(sorted(unknown_models))}"
        )
    for name, dataset in datasets.items():
        if not isinstance(dataset, dict):
            raise ValueError(f"datasets.{name} must be a mapping")
        # input files only need to exist for the datasets that will be used
        check_files = selected is None or name in selected
        for key in ("data", "adjacency"):
            value = dataset.get(key)
            if not value:
                raise ValueError(f"datasets.{name}.{key} is required")
            if check_files and not Path(value).exists():
                raise ValueError(f"datasets.{name}.{key} does not exist: {value}")
        for key in ("spatial_embedding", "node_coordinates"):
            value = dataset.get(key)
            if check_files and value and not Path(value).exists():
                raise ValueError(
                    f"datasets.{name}.{key} does not exist: {value} "
                    "(scripts/prepare_inputs.py writes it)"
                )
        if "gman" in models and not dataset.get("spatial_embedding"):
            raise ValueError(
                f"datasets.{name}.spatial_embedding is required by GMAN; create it "
                "with `gnn-eval spatial-embedding` (GMAN would otherwise use zeros)"
            )
    allowed_model_keys = {
        "parameters",
        "data",
        "training",
        "dataset_overrides",
    }
    for name, model in models.items():
        if not isinstance(model, dict):
            raise ValueError(f"models.{name} must be a mapping")
        unknown_keys = set(model) - allowed_model_keys
        if unknown_keys:
            raise ValueError(
                f"models.{name} has unknown sections: "
                f"{', '.join(sorted(unknown_keys))}"
            )
        for section in model:
            if not isinstance(model[section], dict):
                raise ValueError(f"models.{name}.{section} must be a mapping")
        unknown_datasets = set(model.get("dataset_overrides", {})) - set(
            datasets
        )
        if unknown_datasets:
            raise ValueError(
                f"models.{name}.dataset_overrides contains unknown datasets: "
                f"{', '.join(sorted(unknown_datasets))}"
            )


def load_config(path: str | Path, datasets: list[str] | None = None) -> dict[str, Any]:
    """Load YAML and resolve dataset paths relative to the YAML file. With
    `datasets`, only those datasets' input files must exist."""
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping")
    config["_config_path"] = str(config_path)
    for dataset in config.get("datasets", {}).values():
        for key in (
            "data",
            "adjacency",
            "spatial_embedding",
            "node_coordinates",
        ):
            value = dataset.get(key)
            if value and not Path(value).is_absolute():
                dataset[key] = str((config_path.parent / value).resolve())
    _validate_config(config, config_path, datasets)
    return config


def select_config(
    config: dict[str, Any],
    datasets: list[str] | None = None,
    models: list[str] | None = None,
) -> dict[str, Any]:
    selected = deepcopy(config)
    if datasets:
        unknown = set(datasets) - set(selected.get("datasets", {}))
        if unknown:
            raise ValueError(f"Unknown datasets: {', '.join(sorted(unknown))}")
        selected["datasets"] = {name: selected["datasets"][name] for name in datasets}
    if models:
        configured = selected.get("models", {})
        unknown = set(models) - set(configured)
        if unknown:
            raise ValueError(f"Unknown models: {', '.join(sorted(unknown))}")
        selected["models"] = {name: configured[name] for name in models}
    return selected
