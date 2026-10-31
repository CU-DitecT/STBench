"""Collect gnn_eval runs into results/<dataset>/: results.csv (test metrics,
pooled over the 4 forecast steps and per step), training_curves.csv (every
epoch) and config_used.json.

Usage: python scripts/collect_results.py <output_root> <run_dir> [<run_dir> ...]
A later run directory replaces a model's result from an earlier one (e.g. a
rerun with a higher cap); the curves of every run are kept, labelled by cap.
"""
import csv
import json
import shutil
import sys
from pathlib import Path

output_root = Path(sys.argv[1])
run_dirs = [Path(path) for path in sys.argv[2:]]

results: dict[tuple[str, str], dict] = {}
curves: dict[str, list[dict]] = {}
configs: dict[str, Path] = {}
for run_dir in run_dirs:
    for path in sorted(run_dir.glob("*/*/result.json")):
        r = json.loads(path.read_text())
        results[(r["dataset"], r["model"])] = r
        configs.setdefault(r["dataset"], run_dir / "config.json")
        cap = r["training_config"].get("epochs")
        loss = r["training_config"].get("loss", "masked_mae").replace("masked_", "")
        for h in r["history"]:
            curves.setdefault(r["dataset"], []).append({
                "model": r["model"], "run": f"cap{cap}", "epoch": h["epoch"],
                "train_loss": h["train_loss"], "val_loss": h["val_loss"], "loss": loss,
                "best_epoch": r["best_epoch"], "stopped_by": r["stopped_by"]})

steps = range(1, 5)
columns = (["dataset", "model", "mae", "rmse", "wmape"]
           + [f"mae_step{s}" for s in steps] + [f"rmse_step{s}" for s in steps]
           + ["best_epoch", "epochs_run", "stopped_by", "parameters", "latency_ms",
              "training_seconds", "test_windows", "mae_nonzero", "rmse_nonzero"])
for dataset in sorted({key[0] for key in results}):
    rows = []
    for (name, _), r in results.items():
        if name != dataset:
            continue
        overall, per_step = r["metrics"]["overall"], r["metrics"]["per_horizon"]
        nonzero = (r.get("metrics_nonzero_targets") or {}).get("overall", {})
        rows.append({
            "dataset": dataset, "model": r["model"], "mae": overall["mae"],
            "rmse": overall["rmse"], "wmape": overall.get("wmape"),
            **{f"mae_step{h['horizon']}": h["mae"] for h in per_step},
            **{f"rmse_step{h['horizon']}": h["rmse"] for h in per_step},
            "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
            "stopped_by": r["stopped_by"], "parameters": r["parameters"]["trainable"],
            "latency_ms": r["latency"]["batch_1_mean_ms"],
            "training_seconds": r["training_seconds"],
            "test_windows": r["metrics"]["num_samples"],
            "mae_nonzero": nonzero.get("mae"), "rmse_nonzero": nonzero.get("rmse")})
    rows.sort(key=lambda row: row["mae"])
    target = output_root / dataset
    target.mkdir(parents=True, exist_ok=True)
    with (target / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    if curves.get(dataset):
        with (target / "training_curves.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(curves[dataset][0]))
            writer.writeheader()
            writer.writerows(curves[dataset])
    if configs[dataset].exists():
        shutil.copy(configs[dataset], target / "config_used.json")
    print(target, len(rows), "models")
