"""Segment-normalized MAE (SNMAE) of finished runs.

Usage: python scripts/snmae.py <output_root> <run_dir> [<run_dir> ...]

SNMAE = 100 / Q * sum_q 1 / N * sum_n MAE_{q,n} / d_n over the Q forecast
steps and N segments, with d_n = max(mean training count of segment n, tau)
and tau the 10th percentile of the dataset's segment training means, so the
same share of segments is floored in every dataset. The means come from the
raw training series of the run's dataset configuration (the training pieces
before windowing, zeros included) and are the same for every model. Every
model's saved test predictions (predictions.npz, vehicles) are scored over the
full test split. A later run directory replaces a model's result from an
earlier one, as in collect_results.py. Writes <output_root>/<dataset>/snmae.csv
(one row per model, ranked).
"""
import csv
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gnn_eval.data import prepare_dataset  # noqa: E402
from gnn_eval.metrics import segment_normalized_mae  # noqa: E402

PERCENTILE = 10  # tau = this percentile of the segment training means

output_root = Path(sys.argv[1])
predictions: dict[str, dict[str, Path]] = {}
dataset_configs: dict[str, dict] = {}
for run_dir in map(Path, sys.argv[2:]):
    config = json.loads((run_dir / "config.json").read_text())
    for path in sorted(run_dir.glob("*/*/predictions.npz")):
        dataset, model = path.parent.parent.name, path.parent.name
        predictions.setdefault(dataset, {})[model] = path
        dataset_configs.setdefault(dataset, config["datasets"][dataset])

for dataset, models in sorted(predictions.items()):
    train = prepare_dataset(deepcopy(dataset_configs[dataset]), 0).train_series
    means = np.nanmean(train, axis=0)
    floors = [(f"p{PERCENTILE}", float(np.percentile(means, PERCENTILE)))]
    rows, target = [], None
    for model, path in sorted(models.items()):
        with np.load(path) as archive:
            pred, test = archive["prediction"][..., 0], archive["target"][..., 0]
        # one common target array: models saving raw targets differ from those
        # that undo the scaler by float32 round-off only
        if target is None:
            target = test
        elif not np.allclose(target, test, rtol=0, atol=1e-5):
            raise ValueError(f"{dataset}/{model}: test targets differ from the other models'")
        for floor, tau in floors:
            result = segment_normalized_mae(train, target, pred, tau=tau)
            rows.append({"dataset": dataset, "model": model, "floor": floor, "tau": tau,
                         "snmae": result["snmae_percent"],
                         **{f"snmae_step{h + 1}": v for h, v in enumerate(result["per_horizon_percent"])},
                         "fraction_segments_floored": result["fraction_segments_floored"]})
    for floor, _ in floors:
        at_floor = sorted((r for r in rows if r["floor"] == floor), key=lambda r: r["snmae"])
        for rank, row in enumerate(at_floor, 1):
            row["rank"] = rank
    target_dir = output_root / dataset
    target_dir.mkdir(parents=True, exist_ok=True)
    with (target_dir / "snmae.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: ([f for f, _ in floors].index(r["floor"]), r["rank"])))
    print(f"{dataset}: {len(models)} models; segment training means {means.min():.3f}-{means.max():.3f} "
          f"(median {np.median(means):.3f}); tau (share floored): " +
          ", ".join(f"{floor} = {tau:.3f} ({np.mean(means < tau):.0%})" for floor, tau in floors))
