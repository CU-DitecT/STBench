# Configuration reference

`gnn-eval run --config <file>` reads one YAML file; paths in it are resolved
relative to that file. [`configs/stbench.yaml`](../configs/stbench.yaml) is
the benchmark as reported. Every model's section there holds its architecture,
loss, optimizer and schedule.

## Top level

| Key | Meaning |
|---|---|
| `seed` | Python, NumPy, PyTorch, DataLoader and CUDA seed |
| `device` | `auto`, `cpu`, `cuda` or `cuda:N` (overridden by `--device`) |
| `datasets` | named dataset definitions |
| `models` | named model definitions (`gnn-eval list-models`) |
| `training` | training defaults shared by every model |
| `metrics` | target masks used for evaluation |

## Datasets

| Key | Default | Meaning |
|---|---:|---|
| `data` | required | `traffic.npz` from a preprocessing pipeline (its `metadata.json` must sit next to it) |
| `adjacency` | required | `adjacency.csv` edge list (`from`, `to`, optional `distance`); node ids index the tensor's segments |
| `spatial_embedding` | | node2vec embedding, required by GMAN (`scripts/prepare_inputs.py`) |
| `node_coordinates` | | CSV with `lon` and `lat`, used by PatchSTG's spatial partition |
| `split` | | `recordings` holds out whole recordings; `chronological` cuts the time axis |
| `val_recordings`, `test_recordings` | `[]` | `recordings` only: recordings held out; all others train |
| `train_recordings` | all others | `recordings` only: train on these recordings only |
| `train_ratio`, `val_ratio` | `0.70`, `0.15` | `chronological` only: the first share of all bins trains, the next validates, the rest tests |
| `channel` | `0` | traffic channel used as input and target (0 count, 1 flow, 2 speed) |
| `history`, `horizon` | `5`, `4` | input and forecast steps |
| `first_target` | `history` | index of the first forecast step in every piece, so models with different `history` forecast the same targets |
| `normalize_inputs`, `normalize_targets` | `true` | standardize with the scaler fit on the raw training pieces over all nodes |
| `add_time_features` | `false` | append time-of-day and day-of-week input channels |
| `time_of_day_size` | `288` | steps per day for the time features (seconds per day / bin size) |
| `adjacency_weighting` | `binary` | `binary` or DCRNN-style `gaussian` |
| `adjacency_self_loops` | `true` | add self-loops |
| `adjacency_normalized_k` | `0.1` | Gaussian-edge cutoff |

Windows never cross a piece of `metadata.json["recording_boundaries"]`. With
`chronological`, a piece that straddles a cut is split there, and parts too
short for one window are dropped. Time features come from the recording's
clock time plus the piece offset, not from the row index.

## Models

| Section | Meaning |
|---|---|
| `parameters` | keyword arguments of the model constructor |
| `data` | dataset settings for this model only |
| `training` | training settings for this model only |
| `dataset_overrides` | `<dataset>:` overrides of the three sections above for one dataset |

Settings are deep-merged in this order: top-level dataset and training
defaults, the model's `data` and `training`, `dataset_overrides.<dataset>`,
then the CLI `--epochs` and `--device`.

The baselines `copy_last` and `historical_average` have no trainable
parameters; they are evaluated without training (`stopped_by: not_trainable`).

## Training

| Key | Default | Meaning |
|---|---:|---|
| `epochs` | `100` | epoch cap |
| `patience_fraction` | | stop after this share of the cap without validation improvement (STBench: 0.15) |
| `patience` | `15` | stop after this many epochs without improvement, when `patience_fraction` is unset |
| `seed` | top-level `seed` | model-specific seed |
| `batch_size` | `32` | mini-batch size |
| `num_workers` | `0` | DataLoader workers |
| `loss` | `masked_mae` | `masked_mae`, `masked_mse` or `masked_huber`; also selects the checkpoint (lowest validation loss) |
| `grad_clip` | `5.0` | global gradient-norm limit; `null` disables it |
| `output_space` | `normalized` | model output units: `normalized` or `real` |
| `drop_last_train`, `drop_last_val` | `false` | drop the incomplete last batch |
| `initialization` | | `xavier_uniform`: Xavier-uniform weight matrices and U(0, 1) vectors, as in the AGCRN reference code |
| `log_train_mae` | `false` | also log the MAE on the training windows (evaluation mode) every epoch; training is unchanged |

`optimizer.name` is `adam`, `adamw`, `rmsprop`, `sgd` or `ranger`, with
`learning_rate`, `weight_decay`, `epsilon`, `momentum` and, for Ranger, `alpha`
and `lookahead_steps`. `scheduler.name` is `none`, `multistep` (`milestones`,
`gamma`), `cosine` (`t_max`, `minimum_learning_rate`), `plateau` (`factor`,
`patience`, `minimum_learning_rate`), `step` (`step_size`, `gamma`) or
`polynomial` (`power`, over the epoch cap).

## Metrics

| Key | Meaning |
|---|---|
| `null_value` | target value masked in MAE, RMSE and the training loss; `null` masks only non-finite targets |
| `percentage_null_value` | separate mask for WMAPE: `same`, a number or `null` |

STBench uses `null_value: null`, because a zero count is a real observation
(an empty road). `result.json` then also reports `metrics_nonzero_targets`,
with zero targets masked.

## Outputs

`gnn-eval run --output <dir>` writes `<dir>/<timestamp>/` with `config.json`
(the resolved configuration), `summary.csv`, `curves.csv` (every epoch of
every model) and, per dataset and model, `<dataset>/<model>/`:

| File | Contents |
|---|---|
| `result.json` | test metrics (pooled and per step, in vehicles), best and final epoch, stopping reason, training history, parameter count, batch-1 latency |
| `predictions.npz` | test predictions and targets, `(windows, horizon, segments, 1)` |
| `best.pt` | checkpoint of the selected epoch (`gnn_eval.models.load_trained_model`) |
