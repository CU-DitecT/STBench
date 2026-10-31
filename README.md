# STBench

Code for *STBench: Benchmarking Spatiotemporal Learning Models for
High-Resolution Short-Term Traffic Forecasting*:

- `preprocessing/` turns four public vehicle-trajectory datasets into
  road-segment traffic tensors (average vehicle count, flow and speed per
  segment and time bin);
- `gnn_eval/` trains and evaluates 14 spatio-temporal forecasting models and
  two baselines on them with one data loader, training loop and evaluator.

| Dataset | Area | Segments | Bin | Data |
|---|---|---:|---:|---|
| pNEUMA | Athens, urban arterials (drones) | 263 | 5 s | 18 recordings, 3.7 h |
| inD | Aachen, one intersection (drone) | 8 | 1 s | 12 recordings, 4.0 h |
| NGSIM US-101 | Los Angeles, freeway (cameras) | 23 | 1.5 s | 1 recording, 44 min |
| I-24 MOTION | Nashville, freeway (cameras) | 70 | 5 s | 10 weekdays, 45 h |

Models: AGCRN, ASTGCN, BigST, D2STGNN, DCRNN, GMAN, Graph WaveNet, MegaCRN,
PGCN, PatchSTG, ST-LLM, ST-SSL, STFGNN and TMDCN. Baselines: copy last and
historical average.

No data is included. Each dataset must be obtained from its provider under
the provider's terms.

## 1. Install

The two parts use separate environments. Run every command from the
repository root.

**Preprocessing**: Python 3.10 and the pinned versions under which the
pipelines reproduce the reference outputs byte for byte.

```bash
conda create -n stbench-data python=3.10
conda activate stbench-data
pip install -r preprocessing/requirements.txt
```

**Training**: Python 3.10 or newer. Install the PyTorch build for your CUDA
version first, then:

```bash
conda create -n stbench python=3.12
conda activate stbench
pip install -e .
```

Tested with Python 3.12.11, PyTorch 2.5.1 (CUDA 12.1) and Transformers 5.2.0 on
one NVIDIA RTX 4090. ST-LLM downloads the public GPT-2 weights from Hugging
Face on its first run.

## 2. Get the raw data

Put the files, unmodified, under `data/raw/` (`data/` is git-ignored). The
pipelines check every file against `preprocessing/<dataset>/raw_checksums.sha256`
(NGSIM: `raw_content.json`).

| Dataset | Source | Folder | Files |
|---|---|---|---|
| pNEUMA | <https://open-traffic.epfl.ch/> | `data/raw/pneuma/` | the all-drones (`dX`) CSV of each of the 20 sessions |
| inD | <https://levelxdata.com/ind-dataset/> | `data/raw/ind/` | recordings 18–29 (`*_tracks.csv`, `*_tracksMeta.csv`, `*_recordingMeta.csv`) |
| NGSIM US-101 | <https://data.transportation.gov/d/8ect-6jqj> | `data/raw/ngsim/` | `ngsim.csv`, a CSV export of the US-101 rows of the trajectory table |
| I-24 MOTION | <https://i24motion.org/> | `data/raw/i24/` | the 10 daily trajectory zips of the November 2022 release and its two auxiliary layers |

Each pipeline's README gives the exact file names and layout:
[pNEUMA](preprocessing/pneuma/README.md), [inD](preprocessing/ind/README.md),
[NGSIM](preprocessing/ngsim/README.md), [I-24 MOTION](preprocessing/i24/README.md).

## 3. Preprocess

In the preprocessing environment, for each dataset (`pneuma`, `ind`, `ngsim`,
`i24`):

```bash
python -m preprocessing.pneuma.preprocess   # writes data/processed/pneuma/
python -m preprocessing.pneuma.verify       # "outputs match the reference exactly"
```

A clean run takes about 5 min for pNEUMA, 35 min for I-24 MOTION and under a
minute for inD and NGSIM, on a 32-core machine with 60 GB of RAM. Each output
folder holds `traffic.npz` (time × segment × [count, flow, speed]),
`nodes.csv`, `adjacency.csv` and `metadata.json` (continuous recording pieces
and how the data was cut); the pipeline READMEs describe every step.

Then, in the training environment, derive the graph embedding for GMAN and
the I-24 MOTION segment coordinates for PatchSTG:

```bash
python scripts/prepare_inputs.py
```

## 4. Train and evaluate

```bash
gnn-eval run --config configs/stbench.yaml --datasets pneuma ind ngsim i24 --device cuda --output runs
```

`--datasets` and `--models` select a subset, e.g.
`--datasets ngsim --models graph_wavenet copy_last`; `gnn-eval list-models`
lists the names. Each call writes `runs/<timestamp>/` with the resolved
configuration, a `summary.csv`, and per dataset and model the test metrics
(`result.json`), the test predictions and the best checkpoint.

Collect the test MAE and RMSE and the segment-normalized MAE (SNMAE) of one or
more runs into `results/<dataset>/`:

```bash
python scripts/collect_results.py results runs/<timestamp>
python scripts/snmae.py results runs/<timestamp>
```

The training-data-size experiment trains pNEUMA on one recording:

```bash
gnn-eval run --config configs/stbench_one_recording.yaml --datasets pneuma --device cuda --output runs
```

### Protocol

[`configs/stbench.yaml`](configs/stbench.yaml) defines the benchmark:

- whole recordings are held out (pNEUMA 12/2/4, inD 8/2/2, I-24 MOTION 6/2/2
  days for training/validation/test); NGSIM, a single recording, is cut in
  time 70/15/15; windows never cross a recording piece;
- input and target are the average vehicle count; every model keeps its own
  input length, forecasts 4 steps, and all models forecast the same test
  targets; zero counts are not masked;
- every model keeps its own architecture, loss, optimizer and schedule; the
  epoch cap is 500 (MegaCRN 2000), training stops after 15% of the cap
  without validation improvement, and the checkpoint with the lowest
  validation loss is evaluated; seed 42.

[`docs/configuration.md`](docs/configuration.md) documents every option.

## Tests

```bash
python -m unittest discover -s tests
```

## Third-party code

The model implementations are adapted from the authors' reference
implementations, under their licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Data licenses

The datasets keep their providers' licenses and terms of use. The road
networks under `preprocessing/*/network/` are derived from OpenStreetMap,
© OpenStreetMap contributors, available under the
[Open Database License](https://opendatacommons.org/licenses/odbl/).
