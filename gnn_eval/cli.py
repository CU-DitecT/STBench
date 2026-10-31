from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import load_config, select_config
from .data import prepare_dataset
from .metrics import canonical_prediction_array, metric_report
from .models import BASELINE_REGISTRY, MODEL_REGISTRY
from .runner import run_benchmark


def _nullable_float(value: str) -> float | None:
    if value.lower() in {"none", "null", "nan"}:
        return None
    return float(value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gnn-eval", description="Unified traffic GNN evaluation pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="train and evaluate configured models")
    run.add_argument("--config", required=True)
    run.add_argument("--datasets", nargs="+")
    run.add_argument(
        "--models", nargs="+", choices=sorted([*MODEL_REGISTRY, *BASELINE_REGISTRY])
    )
    run.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    run.add_argument("--epochs", type=int, help="override configured epoch count")
    run.add_argument("--output", default="runs")

    inspect = subparsers.add_parser("inspect", help="validate and summarize datasets")
    inspect.add_argument("--config", required=True)
    inspect.add_argument("--datasets", nargs="+")

    subparsers.add_parser(
        "list-models", help="list the native PyTorch model registry"
    )

    embedding = subparsers.add_parser(
        "spatial-embedding", help="node2vec spatial embedding for GMAN"
    )
    embedding.add_argument("--adjacency", required=True, help="edge list CSV (from, to, distance)")
    embedding.add_argument("--nodes", type=int, required=True, help="number of nodes")
    embedding.add_argument("--output", required=True)
    embedding.add_argument("--seed", type=int, default=0)

    evaluate = subparsers.add_parser(
        "evaluate-predictions", help="score existing .npy/.npz prediction files"
    )
    evaluate.add_argument("--prediction", required=True)
    evaluate.add_argument("--target", required=True)
    evaluate.add_argument("--horizon", type=int)
    evaluate.add_argument("--null-value", type=_nullable_float, default=0.0)
    evaluate.add_argument(
        "--percentage-null-value",
        type=_nullable_float,
        help="optional separate mask for WMAPE (AGCRN uses 0 while MAE uses none)",
    )
    evaluate.add_argument("--output")
    return parser


def _load_array(path: str) -> np.ndarray:
    loaded = np.load(path)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        preferred = ("prediction", "target", "data_target_tensor", "arr_0")
        key = next((item for item in preferred if item in loaded), loaded.files[0])
        array = loaded[key]
        loaded.close()
        return array
    return loaded


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "run":
        config = select_config(
            load_config(args.config, args.datasets),
            datasets=args.datasets,
            models=args.models,
        )
        run_dir, results = run_benchmark(
            config, args.output, args.device, args.epochs
        )
        for result in results:
            metrics = result["metrics"]["overall"]
            percentage_metric = next(
                (name for name in ("wmape", "mape") if name in metrics),
                "percentage",
            )
            percentage = metrics.get(percentage_metric, float("nan"))
            print(
                f"{result['dataset']}/{result['model']}: "
                f"MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} "
                f"{percentage_metric.upper()}={percentage:.2f}%"
            )
        print(f"Results: {run_dir}")
    elif args.command == "inspect":
        config = select_config(
            load_config(args.config, args.datasets), datasets=args.datasets
        )
        for name, dataset_config in config["datasets"].items():
            data = prepare_dataset(dataset_config, int(config.get("seed", 42)))
            print(
                json.dumps(
                    {
                        "dataset": name,
                        "nodes": data.num_nodes,
                        "history": data.history,
                        "horizon": data.horizon,
                        "splits": data.split_sizes,
                        "adjacency_edges_with_self_loops": int(data.adjacency.sum()),
                        "scaler": data.scaler.as_dict(),
                    }
                )
            )
    elif args.command == "list-models":
        for name in MODEL_REGISTRY:
            print(name)
        for name in BASELINE_REGISTRY:
            print(f"{name} (baseline)")
    elif args.command == "spatial-embedding":
        from .node2vec import spatial_embedding

        path = spatial_embedding(args.adjacency, args.nodes, args.output, seed=args.seed)
        print(f"wrote {path}")
    else:
        prediction = canonical_prediction_array(
            _load_array(args.prediction), args.horizon
        )
        target = canonical_prediction_array(_load_array(args.target), args.horizon)
        percentage_null_value = (
            args.percentage_null_value
            if args.percentage_null_value is not None
            else "same"
        )
        report = metric_report(
            torch.from_numpy(prediction),
            torch.from_numpy(target),
            args.null_value,
            percentage_null_value,
        )
        rendered = json.dumps(report, indent=2, allow_nan=True)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)


if __name__ == "__main__":
    main()
